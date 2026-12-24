//! The connections under the sessions: this node calls every other one over every path, takes their
//! calls, and gives what comes over them to the session with that node ([`Session`]), which says
//! what goes where.
//!
//! Both nodes call, so there are up to two connections on each path. macOS cuts the connections a
//! background process has made to its local network about a minute after it was started, and lets
//! it make no new ones; those the other node has made to it stay.
//!
//! One task owns all of it. It never waits for a socket: each connection, and each program a stream
//! runs to, has tasks of its own that read and write, and that talk to it over channels.

use std::collections::{HashMap, HashSet};
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use bytes::Bytes;
use netwatcher::WatchHandle;
use parking_lot::Mutex;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _, BufReader, BufWriter};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::task::JoinSet;
use tokio::time::{MissedTickBehavior, timeout};
use zenoh::config::ZenohId;

use super::frame::{Frame, GREETING_SIZE, Greeting, MAX_DATA, StreamKind};
use super::paths::{Here, LinkConfig, Rank, Way, is_dialable, unmapped};
use super::session::{
    Change, ChannelId, Closed, Do, Numbers, Session, StreamId, TICK, WINDOW, Why,
};
use crate::AbortOnDrop;
use crate::wire::NamespaceHash;

/// How long a call may take to get through: a lost first packet is sent again after a second
const CONNECT_WITHIN: Duration = Duration::from_secs(2);
/// ... and the exo there to say who it is
const GREET_WITHIN: Duration = Duration::from_secs(3);
/// How soon to call again: twice as long each time, up to the longest
const CALL_AGAIN: Duration = Duration::from_secs(1);
const CALL_AGAIN_AT_MOST: Duration = Duration::from_secs(5);
/// While streams wait for a connection, any connection: so that they go on soon after one is
/// possible again. Those there were before are no help then, though they are still open: after a
/// long silence the system tries them again only every so many seconds.
const URGENT_CONNECT_WITHIN: Duration = Duration::from_secs(1);
const URGENT_CALL_AGAIN: Duration = Duration::from_millis(250);
/// How long a node is called that is nowhere to be found. It has a new id when it comes back.
const FORGET_AFTER: Duration = Duration::from_secs(60);
/// Little enough that a ping isn't held up for long behind it on a slow path
const SEND_BUFFER: usize = 256 * 1024;
/// How long a failed write waits for the reader of the same connection to say what became of it: it
/// can tell that the other side hung up, and a write can't
const READER_FIRST: Duration = Duration::from_millis(250);
/// The most addresses a node may tell. A machine has a handful.
const MAX_TOLD: usize = 64;
/// What waits for the task that owns everything; who sends more waits
const EVENTS: usize = 256;
/// How often to say the same about a machine again (that it was turned away, say): each calls
/// every few seconds
const NOTICE_INTERVAL: Duration = Duration::from_secs(10 * 60);

pub struct Settings {
    pub own: ZenohId,
    pub cluster: NamespaceHash,
    pub config: LinkConfig,
    /// Where the other nodes call this one
    pub port: u16,
    /// Where this node's zenoh listens, on its loopback
    pub zenoh: u16,
    /// ... and its API, if it has one
    pub api: Option<u16>,
}

/// zenoh is to connect to this node, at this port of the loopback
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallZenoh {
    pub node: ZenohId,
    pub port: u16,
}

/// How the link to a node is doing
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeLink {
    pub node: ZenohId,
    /// There is a session: what runs over it waits out a drop
    pub up: bool,
    /// The path in use; `None` while no connection works
    pub path: Option<String>,
    /// Since when that is so
    pub since: SystemTime,
    pub paths: Vec<PathLink>,
    /// The port of this node's loopback at which it reaches the other's API over the link
    pub api_port: Option<u16>,
    /// How often it went over to another path
    pub moves: u64,
    /// How often no connection worked
    pub drops: u64,
    /// Why there is no session any more; `None` with one, and before the first
    pub ended: Option<Why>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathLink {
    pub name: String,
    /// A connection over it works
    pub works: bool,
    /// This node has an address on it, and the other one says that it does. Without a cable, or
    /// with the interface off, there is none.
    pub here: bool,
    pub there: bool,
    /// This node's interface, the latest it had
    pub interface: Option<String>,
    /// The other node's addresses, the latest it had
    pub addresses: Vec<IpAddr>,
    pub round_trip: Option<Duration>,
}

/// The link layer of this node. It runs until the last clone is dropped.
#[derive(Clone)]
pub struct Link {
    heard: mpsc::UnboundedSender<(ZenohId, SocketAddrV6)>,
    links: Arc<Mutex<Vec<NodeLink>>>,
    _running: Arc<Running>,
}

struct Running {
    _hub: AbortOnDrop,
    _listener: AbortOnDrop,
    _watch: Mutex<WatchHandle>,
}

impl Link {
    /// `call_zenoh` hears when zenoh is to connect to another node, and again until it has
    pub fn start(
        settings: Settings,
        call_zenoh: mpsc::UnboundedSender<CallZenoh>,
    ) -> io::Result<Self> {
        let listener = listen(settings.port)?;
        let paths = settings.config.paths.clone();
        let interfaces = netwatcher::list_interfaces().map_err(io::Error::other)?;
        let (now_here, here) = watch::channel(Here::new(&paths, &interfaces));
        let watch = netwatcher::watch_interfaces_with_callback(move |update| {
            let now = Here::new(&paths, &update.interfaces);
            now_here.send_if_modified(|here| {
                let changed = *here != now;
                if changed {
                    *here = now;
                }
                changed
            });
        })
        .map_err(io::Error::other)?;

        let (events, incoming) = mpsc::channel(EVENTS);
        let (heard, hears) = mpsc::unbounded_channel();
        let links = Arc::new(Mutex::new(Vec::new()));
        for (path, name) in settings.config.paths.iter().map(|it| &it.name).enumerate() {
            let on = here.borrow().interface(path).map_or_else(
                || "no interface of this node is on it now".to_owned(),
                ToOwned::to_owned,
            );
            log::info!("control link: path {} is {name} ({on})", path + 1);
        }
        let shared = Arc::new(Shared {
            own: settings.own,
            cluster: settings.cluster,
            config: settings.config,
            port: settings.port,
            here: here.clone(),
            noticed: Mutex::default(),
        });
        let taking = tokio::spawn(take_calls(listener, shared.clone(), events.clone()));
        let hub = Hub {
            interfaces: vec![None; shared.config.paths.len()],
            known_calls: shared
                .config
                .peers
                .iter()
                .map(|_| Call::default())
                .collect(),
            zenoh: settings.zenoh,
            api: settings.api,
            shared,
            here,
            events,
            call_zenoh,
            nodes: HashMap::new(),
            next_line: 1,
            numbers: Arc::default(),
            links: links.clone(),
        };
        Ok(Self {
            heard,
            links,
            _running: Arc::new(Running {
                _hub: AbortOnDrop(tokio::spawn(hub.run(incoming, hears))),
                _listener: AbortOnDrop(taking),
                _watch: Mutex::new(watch),
            }),
        })
    }

    /// Discovery has heard this node at this address
    pub fn heard(&self, node: ZenohId, address: SocketAddrV6) {
        _ = self.heard.send((node, address));
    }

    /// How the link to every node is doing now
    pub fn links(&self) -> Vec<NodeLink> {
        self.links.lock().clone()
    }
}

struct Shared {
    own: ZenohId,
    cluster: NamespaceHash,
    config: LinkConfig,
    port: u16,
    here: watch::Receiver<Here>,
    /// About which machine something was said, and when
    noticed: Mutex<HashMap<IpAddr, Instant>>,
}

impl Shared {
    fn greeting(&self, path: Rank) -> Greeting {
        Greeting {
            cluster: self.cluster,
            from: self.own,
            port: self.port,
            path: self.config.name(path).to_owned(),
        }
    }

    /// Whether to say something about this machine again
    fn is_news(&self, about: IpAddr) -> bool {
        let now = Instant::now();
        let mut noticed = self.noticed.lock();
        noticed.retain(|_, at| now.saturating_duration_since(*at) < NOTICE_INTERVAL);
        noticed.len() < 64 && noticed.insert(about, now).is_none()
    }
}

/// An address an exo listens at
type Address = (IpAddr, u16);
type LineKey = (ZenohId, ChannelId);
type StreamKey = (ZenohId, StreamId);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Caller {
    /// To a node, over a path
    Node(ZenohId, Rank),
    /// To one of the addresses given by hand, whoever is there
    Known(usize),
}

enum Event {
    Greeted(Greeted),
    /// Nobody was reached; at these addresses the machine itself said that nothing listens
    Unanswered(Caller, Vec<Address>),
    Frame(LineKey, Frame),
    Wrote(LineKey, usize),
    Broke(LineKey, io::Error),
    /// A program of this node called the other node's
    Program(ZenohId, StreamKind, TcpStream),
    Sent(StreamKey, Bytes),
    Ended(StreamKey),
    Broken(StreamKey, String),
    Took(StreamKey, usize),
    Finished(StreamKey),
}

struct Greeted {
    stream: TcpStream,
    greeting: Greeting,
    path: Rank,
    /// The call this node made, and to where; `None` if the other one called
    call: Option<(Caller, Address)>,
    remote: SocketAddr,
}

/// A connection to another node
struct Line {
    since: Instant,
    path: Rank,
    /// This node made it
    ours: bool,
    local: SocketAddr,
    remote: SocketAddr,
    frames: mpsc::UnboundedSender<Frame>,
    _tasks: [AbortOnDrop; 2],
}

/// The connection to the program of this node that a stream runs to; `None` for its end
struct Program {
    bytes: mpsc::UnboundedSender<Option<Bytes>>,
    /// How much more it may send
    room: Arc<Semaphore>,
    _task: AbortOnDrop,
}

/// Takes the calls of this node's programs to the other node's
struct Relay {
    kind: StreamKind,
    port: u16,
    _task: AbortOnDrop,
}

#[derive(Debug, Default)]
struct Call {
    under_way: bool,
    again: Option<Instant>,
    failures: u32,
}

impl Call {
    fn is_due(&self, now: Instant) -> bool {
        !self.under_way && self.again.is_none_or(|at| now >= at)
    }

    fn failed(&mut self, urgent: bool) {
        self.under_way = false;
        self.failures += 1;
        let wait = if urgent {
            URGENT_CALL_AGAIN
        } else {
            (CALL_AGAIN * 2_u32.saturating_pow((self.failures - 1).min(8))).min(CALL_AGAIN_AT_MOST)
        };
        self.again = Some(Instant::now() + wait);
    }
}

struct Node {
    session: Session,
    leads: bool,
    lines: HashMap<ChannelId, Line>,
    /// For each path, this node's call over it
    calls: Vec<Call>,
    /// Its addresses: as it says itself, as discovery heard them, and as they were given by hand
    told: Vec<(Rank, IpAddr)>,
    heard: Vec<(Rank, Address)>,
    known: Vec<(Rank, Address)>,
    /// For each path, those it told of when it last had any
    latest: Vec<Vec<IpAddr>>,
    /// Where it listens
    port: u16,
    /// Where it was reached, or called from, in this session
    proven: HashSet<Address>,
    /// ... and where this node's own calls got through. Only there does a refusal say that it is no
    /// more: a machine may turn calls away all the time, and make some itself.
    reached: HashSet<Address>,
    programs: HashMap<StreamId, Program>,
    relays: Vec<Relay>,
    zenoh_called: Option<Instant>,
    /// When it last showed itself
    seen: Instant,

    // For `links`
    path: Option<Rank>,
    since: SystemTime,
    moves: u64,
    drops: u64,
    dropped_at: Option<Instant>,
    ended: Option<Why>,
}

impl Node {
    /// Streams wait, and no connection works
    fn is_urgent(&self, now: Instant) -> bool {
        self.session.is_live() && !self.lines.keys().any(|&line| self.session.works(line, now))
    }

    fn addresses(&self, path: Rank) -> Vec<Address> {
        let mut all: Vec<Address> = Vec::new();
        let told = self
            .told
            .iter()
            .filter(|(on, _)| *on == path)
            .map(|(_, ip)| (*ip, self.port));
        let others = self.heard.iter().chain(&self.known);
        for address in others
            .filter(|(on, _)| *on == path)
            .map(|(_, address)| *address)
            .chain(told)
        {
            if !all.contains(&address) {
                all.push(address);
            }
        }
        all
    }

    /// Whether this address was its own, as far as anybody has said
    fn was_at(&self, address: Address) -> bool {
        self.proven.contains(&address)
            || (0..self.calls.len()).any(|path| self.addresses(path).contains(&address))
    }

    /// Another exo is at this address now
    fn lost(&mut self, address: Address, now: Instant) {
        self.heard.retain(|(_, it)| *it != address);
        self.known.retain(|(_, it)| *it != address);
        self.reached.remove(&address);
        if address.1 == self.port {
            self.told.retain(|(_, ip)| *ip != address.0);
        }
        if self.proven.remove(&address) {
            self.session.replaced(now);
        }
    }

    /// The ports at which this node's programs call the other node's, while there is a session
    fn listen_for_programs(&mut self, id: ZenohId, events: &mpsc::Sender<Event>) {
        if !self.session.is_live() {
            return;
        }
        // zenoh connects from one side only
        let zenoh = self.leads.then_some(StreamKind::Zenoh);
        for kind in std::iter::once(StreamKind::Api).chain(zenoh) {
            if self.relays.iter().any(|relay| relay.kind == kind) {
                continue;
            }
            match Relay::start(id, kind, events) {
                Ok(relay) => self.relays.push(relay),
                Err(e) => log::warn!("control link to {id}: no port to listen at: {e}"),
            }
        }
    }
}

struct Hub {
    shared: Arc<Shared>,
    here: watch::Receiver<Here>,
    events: mpsc::Sender<Event>,
    call_zenoh: mpsc::UnboundedSender<CallZenoh>,
    zenoh: u16,
    api: Option<u16>,
    nodes: HashMap<ZenohId, Node>,
    /// For each address given by hand, the call to it
    known_calls: Vec<Call>,
    /// For each path, this node's interface on it, the latest there was
    interfaces: Vec<Option<String>>,
    next_line: ChannelId,
    numbers: Arc<Numbers>,
    links: Arc<Mutex<Vec<NodeLink>>>,
}

impl Hub {
    async fn run(
        mut self,
        mut events: mpsc::Receiver<Event>,
        mut hears: mpsc::UnboundedReceiver<(ZenohId, SocketAddrV6)>,
    ) {
        let mut tick = tokio::time::interval(TICK);
        // After a stall, one late tick rather than a burst of them
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut here = self.here.clone();
        self.here_changed();
        loop {
            tokio::select! {
                // The tick first: after a stall it says so before anything that waited is handled
                biased;
                _ = tick.tick() => self.tick(),
                Ok(()) = here.changed() => self.here_changed(),
                Some((node, address)) = hears.recv() => self.heard(node, address),
                event = events.recv() => {
                    let Some(event) = event else { return };
                    self.on(event);
                }
            }
        }
    }

    // ---- What happens ----------------------------------------------------------------------

    fn on(&mut self, event: Event) {
        let now = Instant::now();
        let node = match event {
            Event::Greeted(greeted) => self.greeted(greeted, now),
            Event::Unanswered(caller, turned_away) => self.unanswered(caller, &turned_away, now),
            Event::Frame((node, line), frame) => {
                self.frame(node, line, frame, now);
                node
            }
            Event::Wrote((node, line), size) => {
                self.with(node, |it| it.session.wrote(line, size));
                node
            }
            Event::Broke((node, line), why) => {
                self.broke(node, line, &why, now);
                node
            }
            Event::Program(node, kind, stream) => {
                self.program_called(node, kind, stream);
                node
            }
            Event::Sent((node, stream), bytes) => {
                self.with(node, |it| it.session.send(stream, bytes));
                node
            }
            Event::Ended((node, stream)) => {
                self.with(node, |it| it.session.end_of(stream));
                node
            }
            Event::Broken((node, stream), why) => {
                log::debug!("stream {stream} with {node}: {why}");
                self.with(node, |it| it.session.abandon(stream));
                node
            }
            Event::Took((node, stream), size) => {
                self.with(node, |it| it.session.delivered(stream, size));
                node
            }
            Event::Finished((node, stream)) => {
                self.with(node, |it| it.session.finished(stream));
                node
            }
        };
        self.act(node);
    }

    fn with(&mut self, node: ZenohId, change: impl FnOnce(&mut Node)) {
        if let Some(node) = self.nodes.get_mut(&node) {
            change(node);
        }
    }

    fn node(&mut self, id: ZenohId, now: Instant) -> &mut Node {
        let paths = self.shared.config.paths.len();
        let grace = self.shared.config.grace;
        // As without the link layer: the node with the greater id connects to the other
        let leads = self.shared.own > id;
        self.nodes.entry(id).or_insert_with(|| Node {
            session: Session::new(leads, paths, grace, self.numbers.clone(), now),
            leads,
            lines: HashMap::new(),
            calls: (0..paths).map(|_| Call::default()).collect(),
            told: Vec::new(),
            heard: Vec::new(),
            known: Vec::new(),
            latest: vec![Vec::new(); paths],
            port: self.shared.port,
            proven: HashSet::new(),
            reached: HashSet::new(),
            programs: HashMap::new(),
            relays: Vec::new(),
            zenoh_called: None,
            seen: now,
            path: None,
            since: SystemTime::now(),
            moves: 0,
            drops: 0,
            dropped_at: None,
            ended: None,
        })
    }

    fn heard(&mut self, id: ZenohId, address: SocketAddrV6) {
        let Some(path) = self.here.borrow().path_to(address) else {
            // Over an interface that is on no path
            log::trace!("{id} heard at {address}, which is on no path");
            return;
        };
        let now = Instant::now();
        let node = self.node(id, now);
        node.seen = now;
        let address = (unmapped(IpAddr::V6(*address.ip())), address.port());
        if !node.heard.contains(&(path, address)) {
            log::debug!("{id} heard at {address:?}");
            node.heard.push((path, address));
        }
    }

    fn here_changed(&mut self) {
        let here = self.here.borrow().clone();
        for (path, latest) in self.interfaces.iter_mut().enumerate() {
            if let Some(name) = here.interface(path) {
                *latest = Some(name.to_owned());
            }
        }
        let now = Instant::now();
        for node in self.nodes.values_mut() {
            // Calls wait no longer: there may be a way now
            for call in &mut node.calls {
                call.again = None;
            }
            // A connection from an address that this node no longer has is of no use, though
            // nothing may ever say so
            let dead: Vec<ChannelId> = node
                .lines
                .iter()
                .filter(|(_, line)| here.path_of(line.local) != Some(line.path))
                .map(|(&id, _)| id)
                .collect();
            for id in dead {
                node.lines.remove(&id);
                node.session.closed(id, Closed::Dropped, now);
            }
            for line in node.lines.values() {
                _ = line.frames.send(self.shared.addresses(&here));
            }
        }
        self.act_all();
    }

    fn tick(&mut self) {
        let now = Instant::now();
        for node in self.nodes.values_mut() {
            node.session.tick(now);
        }
        self.act_all();
        self.nodes.retain(|_, node| {
            !node.lines.is_empty()
                || node.session.is_live()
                || now.saturating_duration_since(node.seen) < FORGET_AFTER
        });
        self.call(now);
        for (&id, node) in &mut self.nodes {
            node.listen_for_programs(id, &self.events);
            // zenoh connects again whenever its connection has ended
            if node.session.path().is_some()
                && !node.session.has_stream(StreamKind::Zenoh)
                && node
                    .zenoh_called
                    .is_none_or(|at| now.saturating_duration_since(at) >= CALL_AGAIN)
                && let Some(relay) = node.relays.iter().find(|it| it.kind == StreamKind::Zenoh)
            {
                node.zenoh_called = Some(now);
                _ = self.call_zenoh.send(CallZenoh {
                    node: id,
                    port: relay.port,
                });
            }
        }
        self.show(now);
    }

    // ---- Connections -----------------------------------------------------------------------

    /// Calls every node over every path on which this node has no working connection of its own
    fn call(&mut self, now: Instant) {
        let here = self.here.borrow().clone();
        for (&id, node) in &mut self.nodes {
            let within = if node.is_urgent(now) {
                URGENT_CONNECT_WITHIN
            } else {
                CONNECT_WITHIN
            };
            for path in 0..node.calls.len() {
                let has_one = node
                    .lines
                    .iter()
                    .any(|(&line, it)| it.ours && it.path == path && node.session.works(line, now));
                if has_one || !node.calls[path].is_due(now) || !here.has(path) {
                    continue;
                }
                let to = node.addresses(path);
                if to.is_empty() {
                    continue;
                }
                node.calls[path].under_way = true;
                self.shared
                    .call(Caller::Node(id, path), path, to, within, &self.events);
            }
        }
        for (index, known) in self.shared.config.peers.iter().enumerate() {
            let address = (known.ip, known.port.unwrap_or(self.shared.port));
            let is_somebodys = self.nodes.values().any(|node| {
                node.known.contains(&(known.path, address)) || node.proven.contains(&address)
            });
            // The same list serves every node, so its own addresses are in it
            let is_own = address.1 == self.shared.port && here.is_own(known.ip);
            let call = &mut self.known_calls[index];
            if !is_somebodys && !is_own && call.is_due(now) && here.has(known.path) {
                call.under_way = true;
                self.shared.call(
                    Caller::Known(index),
                    known.path,
                    vec![address],
                    CONNECT_WITHIN,
                    &self.events,
                );
            }
        }
    }

    fn unanswered(&mut self, caller: Caller, turned_away: &[Address], now: Instant) -> ZenohId {
        match caller {
            Caller::Node(id, path) => {
                if let Some(node) = self.nodes.get_mut(&id) {
                    let urgent = node.is_urgent(now);
                    node.calls[path].failed(urgent);
                    if turned_away.iter().any(|it| node.reached.contains(it)) {
                        node.session.turned_away(now);
                    }
                }
                id
            }
            Caller::Known(index) => {
                if let Some(call) = self.known_calls.get_mut(index) {
                    call.failed(false);
                }
                self.shared.own
            }
        }
    }

    fn greeted(&mut self, greeted: Greeted, now: Instant) -> ZenohId {
        let Greeted {
            stream,
            greeting,
            path,
            call,
            remote,
        } = greeted;
        let id = greeting.from;
        let address = call.map_or_else(
            || (unmapped(remote.ip()), greeting.port),
            |(_, address)| address,
        );
        // An exo gets a new id each time it starts: whoever was at this address is no more. (It
        // would be called for a while yet, and each answer, from the new one, would take the place
        // of the connection there is.)
        let others: Vec<ZenohId> = self
            .nodes
            .iter()
            .filter(|(other, node)| **other != id && node.was_at(address))
            .map(|(other, _)| *other)
            .collect();
        for other in others {
            self.with(other, |node| node.lost(address, now));
            self.act(other);
        }
        if let Some((Caller::Node(called, path), _)) = call {
            self.with(called, |node| node.calls[path] = Call::default());
        }
        if let Some((Caller::Known(index), _)) = call {
            self.known_calls[index] = Call::default();
        }

        let addresses = self.shared.addresses(&self.here.borrow());
        let line_id = self.next_line;
        self.next_line += 1;
        let events = self.events.clone();
        let node = self.node(id, now);
        node.seen = now;
        node.port = greeting.port;
        node.proven.insert(address);
        if call.is_some() {
            node.reached.insert(address);
        }
        if let Some((Caller::Known(_), _)) = call
            && !node.known.contains(&(path, address))
        {
            node.known.push((path, address));
        }
        // It takes the place of the one that was made before in the same direction: whoever calls
        // again has given that up. (Or has called twice, by its id and by an address given by hand;
        // then both sides keep the second one, too.)
        let ours = call.is_some();
        let before: Vec<ChannelId> = node
            .lines
            .iter()
            .filter(|(_, line)| line.ours == ours && line.path == path)
            .map(|(&line, _)| line)
            .collect();
        let Ok(line) = Line::start((id, line_id), path, ours, stream, remote, events) else {
            return id;
        };
        log::debug!(
            "connection {line_id} to {id} over path {path}, {} {remote}",
            if ours { "to" } else { "from" }
        );
        _ = line.frames.send(addresses);
        node.lines.insert(line_id, line);
        node.session.connected(line_id, path, now);
        for old in before {
            node.lines.remove(&old);
            node.session.closed(old, Closed::Dropped, now);
        }
        id
    }

    fn broke(&mut self, id: ZenohId, line: ChannelId, why: &io::Error, now: Instant) {
        let Some(node) = self.nodes.get_mut(&id) else {
            return;
        };
        let Some(it) = node.lines.remove(&line) else {
            return;
        };
        log::debug!(
            "connection {line} to {id} over path {} ({}) broke: {why}",
            it.path,
            it.remote
        );
        let how = match why.kind() {
            io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset => Closed::HungUp,
            _ => Closed::Broke,
        };
        node.seen = now;
        node.session.closed(line, how, now);
        if it.ours {
            // At once, but not over and over if it doesn't last
            let urgent = node.is_urgent(now);
            let call = &mut node.calls[it.path];
            if now.saturating_duration_since(it.since) < CALL_AGAIN {
                call.failed(urgent);
            } else {
                call.again = None;
            }
        }
        self.call(now);
    }

    fn frame(&mut self, id: ZenohId, line: ChannelId, frame: Frame, now: Instant) {
        let Some(node) = self.nodes.get_mut(&id) else {
            return;
        };
        if !node.lines.contains_key(&line) {
            return;
        }
        node.seen = now;
        if let Frame::Addresses(told) = &frame {
            node.told = told
                .iter()
                .filter(|(_, ip)| is_dialable(*ip) && !ip.is_loopback())
                .filter_map(|(name, ip)| Some((self.shared.config.rank(name)?, *ip)))
                .take(MAX_TOLD)
                .collect();
            for (path, latest) in node.latest.iter_mut().enumerate() {
                let now: Vec<IpAddr> = node
                    .told
                    .iter()
                    .filter(|(on, _)| *on == path)
                    .map(|(_, ip)| *ip)
                    .collect();
                if !now.is_empty() {
                    *latest = now;
                }
            }
        }
        node.session.received(line, frame, now);
    }

    // ---- What a session wants done ---------------------------------------------------------

    fn act_all(&mut self) {
        for id in self.nodes.keys().copied().collect::<Vec<_>>() {
            self.act(id);
        }
    }

    fn act(&mut self, id: ZenohId) {
        let Some(node) = self.nodes.get_mut(&id) else {
            return;
        };
        for todo in node.session.take() {
            match todo {
                Do::Send(line, frame) => {
                    if let Some(line) = node.lines.get(&line) {
                        _ = line.frames.send(frame);
                    }
                }
                Do::Close(line) => {
                    node.lines.remove(&line);
                }
                Do::Connect(stream, kind) => {
                    let port = match kind {
                        StreamKind::Zenoh => Some(self.zenoh),
                        StreamKind::Api => self.api,
                    };
                    let program = Program::start((id, stream), End::Call(port), &self.events);
                    node.programs.insert(stream, program);
                }
                Do::Write(stream, bytes) => {
                    if let Some(program) = node.programs.get(&stream) {
                        _ = program.bytes.send(Some(bytes));
                    }
                }
                Do::Finish(stream) => {
                    if let Some(program) = node.programs.get(&stream) {
                        _ = program.bytes.send(None);
                    }
                }
                Do::Allow(stream, size) => {
                    if let Some(program) = node.programs.get(&stream) {
                        program.room.add_permits(size);
                    }
                }
                Do::Drop(stream) => {
                    node.programs.remove(&stream);
                }
                Do::Tell(change) => {
                    node.changed(id, change, &self.shared, &self.events);
                }
            }
        }
    }

    fn program_called(&mut self, id: ZenohId, kind: StreamKind, stream: TcpStream) {
        let Some(node) = self.nodes.get_mut(&id) else {
            return;
        };
        if kind == StreamKind::Zenoh && node.session.has_stream(kind) {
            // Its earlier connection hasn't ended on both sides yet. It calls again.
            return;
        }
        // Without a session it is dropped, and the program sees it closed at once
        if let Some(number) = node.session.open(kind) {
            let program = Program::start((id, number), End::Called(stream), &self.events);
            node.programs.insert(number, program);
        }
    }

    /// Lets the rest of exo see how the links are doing
    fn show(&self, now: Instant) {
        let here = self.here.borrow();
        let links = self
            .nodes
            .iter()
            .map(|(&id, node)| NodeLink {
                node: id,
                up: node.session.is_live(),
                path: node
                    .path
                    .map(|path| self.shared.config.name(path).to_owned()),
                since: node.since,
                paths: node
                    .session
                    .paths(now)
                    .into_iter()
                    .enumerate()
                    .map(|(path, it)| PathLink {
                        name: self.shared.config.name(path).to_owned(),
                        works: it.works,
                        here: here.has(path),
                        there: node.told.iter().any(|(on, _)| *on == path),
                        interface: self.interfaces[path].clone(),
                        addresses: node.latest[path].clone(),
                        round_trip: it.round_trip,
                    })
                    .collect(),
                api_port: node
                    .relays
                    .iter()
                    .find(|relay| relay.kind == StreamKind::Api)
                    .map(|relay| relay.port),
                moves: node.moves,
                drops: node.drops,
                ended: node.ended,
            })
            .collect();
        *self.links.lock() = links;
    }
}

impl Node {
    fn changed(
        &mut self,
        id: ZenohId,
        change: Change,
        shared: &Arc<Shared>,
        events: &mpsc::Sender<Event>,
    ) {
        let name = |path: Rank| shared.config.name(path);
        match change {
            Change::Up => {
                log::info!("control link to {id}: up");
                self.ended = None;
                self.zenoh_called = None;
                self.listen_for_programs(id, events);
            }
            Change::Over(path) => {
                let line = self.lines.values().find(|line| line.path == path);
                let at = line.map_or_else(String::new, |line| format!(" ({})", line.remote));
                let back = self.dropped_at.take().map_or_else(String::new, |at| {
                    format!(" after {:.1?} without", at.elapsed())
                });
                if path == 0 {
                    log::info!("control link to {id}: runs over {}{at}{back}", name(path));
                } else {
                    let why: Vec<String> = (0..path)
                        .map(|better| {
                            let why = if !shared.here.borrow().has(better) {
                                "this node has no address on it"
                            } else if !self.told.iter().any(|(on, _)| *on == better) {
                                "the other node has no address on it"
                            } else {
                                "no connection over it works, or it hasn't for long enough"
                            };
                            format!("{}: {why}", name(better))
                        })
                        .collect();
                    log::warn!(
                        "control link to {id}: runs over {}{at}{back}, which isn't the first \
                         choice ({})",
                        name(path),
                        why.join("; ")
                    );
                }
                self.moves += u64::from(self.path.is_some_and(|before| before != path));
                self.path = Some(path);
                self.since = SystemTime::now();
            }
            Change::Waiting(since) => {
                log::warn!(
                    "control link to {id}: no connection works; what runs over it waits for up to \
                     {:.0?}",
                    shared.config.grace.saturating_sub(since.elapsed())
                );
                self.dropped_at = Some(since);
                self.drops += 1;
                self.path = None;
                self.since = SystemTime::now();
            }
            Change::Down(why) => {
                let grace = shared.config.grace;
                match why {
                    Why::Silent => log::warn!(
                        "control link to {id}: down, nothing came over any path for {grace:.0?}"
                    ),
                    Why::Stopped => {
                        log::info!("control link to {id}: down, exo there has stopped");
                    }
                    Why::Replaced => {
                        log::info!("control link to {id}: down, exo there has started again");
                    }
                    Why::GivenUp => {
                        log::warn!("control link to {id}: down, the other node gave up")
                    }
                }
                self.relays.clear();
                self.proven.clear();
                self.reached.clear();
                for line in self.lines.values() {
                    let address = (unmapped(line.remote.ip()), self.port);
                    self.proven.insert(address);
                    if line.ours {
                        self.reached.insert(address);
                    }
                }
                self.dropped_at = None;
                self.ended = Some(why);
                self.path = None;
                self.since = SystemTime::now();
            }
        }
    }
}

// ---- Connections to other nodes ------------------------------------------------------------

fn listen(port: u16) -> io::Result<TcpListener> {
    let open = |domain, address: SocketAddr| -> io::Result<TcpListener> {
        let socket =
            socket2::Socket::new(domain, socket2::Type::STREAM, Some(socket2::Protocol::TCP))?;
        if domain == socket2::Domain::IPV6 {
            socket.set_only_v6(false)?;
        }
        socket.set_reuse_address(true)?;
        socket.set_nonblocking(true)?;
        socket.bind(&address.into())?;
        socket.listen(128)?;
        TcpListener::from_std(socket.into())
    };
    open(socket2::Domain::IPV6, (Ipv6Addr::UNSPECIFIED, port).into()).or_else(|error| {
        // A machine without IPv6
        if error.kind() == io::ErrorKind::AddrInUse {
            return Err(error);
        }
        open(socket2::Domain::IPV4, (Ipv4Addr::UNSPECIFIED, port).into())
    })
}

fn other(what: impl Into<String>) -> io::Error {
    io::Error::other(what.into())
}

async fn read_greeting(stream: &mut TcpStream) -> io::Result<Greeting> {
    let mut bytes = [0; GREETING_SIZE];
    stream.read_exact(&mut bytes).await?;
    Greeting::decode(&bytes).map_err(|e| other(format!("not an exo with a link layer ({e:?})")))
}

async fn take_calls(listener: TcpListener, shared: Arc<Shared>, events: mpsc::Sender<Event>) {
    loop {
        let (stream, remote) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(e) => {
                // Out of files, say: whoever called calls again
                log::warn!("control link: couldn't take a call: {e}");
                tokio::time::sleep(Duration::from_millis(200)).await;
                continue;
            }
        };
        let (shared, events) = (shared.clone(), events.clone());
        tokio::spawn(async move {
            match timeout(GREET_WITHIN, take_call(&shared, stream, remote)).await {
                Ok(Ok(greeted)) => _ = events.send(Event::Greeted(greeted)).await,
                // Whoever calls several addresses at once hangs up on all but one
                Ok(Err(e)) if e.kind() == io::ErrorKind::UnexpectedEof => {}
                Ok(Err(e)) if shared.is_news(remote.ip()) => {
                    log::info!("control link: turned away {remote}: {e}");
                }
                Ok(Err(e)) => log::debug!("control link: turned away {remote}: {e}"),
                Err(_) => log::debug!("control link: {remote} called and said nothing"),
            }
        });
    }
}

async fn take_call(
    shared: &Shared,
    mut stream: TcpStream,
    remote: SocketAddr,
) -> io::Result<Greeted> {
    let local = stream.local_addr()?;
    let Some(path) = shared.here.borrow().path_of(local) else {
        return Err(other(format!("{} is on no path", unmapped(local.ip()))));
    };
    let greeting = read_greeting(&mut stream).await?;
    if greeting.cluster != shared.cluster {
        return Err(other("another cluster, or another build of exo"));
    }
    if greeting.from != shared.own {
        // It learns who is here even if the call comes to nothing
        stream.write_all(&shared.greeting(path).encode()).await?;
    }
    check_path(shared, &greeting, path)?;
    Ok(Greeted {
        stream,
        greeting,
        path,
        call: None,
        remote,
    })
}

/// Both nodes mean the same path by the name
fn check_path(shared: &Shared, greeting: &Greeting, path: Rank) -> io::Result<()> {
    let here = shared.config.name(path);
    if greeting.from == shared.own {
        return Err(other("this is me"));
    }
    if greeting.path != here {
        return Err(other(format!(
            "the way between the two is {here:?} here and {:?} there: the nodes' lists of paths \
             don't match",
            greeting.path
        )));
    }
    Ok(())
}

impl Shared {
    fn addresses(&self, here: &Here) -> Frame {
        Frame::Addresses(
            here.to_tell()
                .into_iter()
                .map(|(path, ip)| (self.config.name(path).to_owned(), ip))
                .collect(),
        )
    }

    /// Calls these addresses, all at once; who answers first is talked to
    fn call(
        self: &Arc<Self>,
        caller: Caller,
        path: Rank,
        to: Vec<Address>,
        within: Duration,
        events: &mpsc::Sender<Event>,
    ) {
        let (shared, events) = (self.clone(), events.clone());
        tokio::spawn(async move {
            let event = shared.try_call(caller, path, to, within).await;
            _ = events.send(event).await;
        });
    }

    async fn try_call(
        &self,
        caller: Caller,
        path: Rank,
        to: Vec<Address>,
        within: Duration,
    ) -> Event {
        let mut attempts = JoinSet::new();
        for address in to {
            let way = self.here.borrow().way(path, address.0, address.1);
            if let Some(way) = way {
                attempts.spawn(async move {
                    let connected = timeout(within, dial(way)).await;
                    (address, connected.unwrap_or_else(|late| Err(late.into())))
                });
            }
        }
        let mut turned_away = Vec::new();
        while let Some(attempt) = attempts.join_next().await {
            let Ok((address, connected)) = attempt else {
                continue;
            };
            let greeted = match connected {
                Ok(stream) => timeout(GREET_WITHIN, self.greet(stream, path))
                    .await
                    .unwrap_or_else(|late| Err(late.into())),
                Err(e) => {
                    if e.kind() == io::ErrorKind::ConnectionRefused {
                        turned_away.push(address);
                    }
                    Err(e)
                }
            };
            match greeted {
                Ok((stream, greeting, remote)) => {
                    if let Err(e) = check_path(self, &greeting, path) {
                        if self.is_news(remote.ip()) {
                            log::warn!("control link: {remote}: {e}");
                        }
                        continue;
                    }
                    return Event::Greeted(Greeted {
                        stream,
                        greeting,
                        path,
                        call: Some((caller, address)),
                        remote,
                    });
                }
                Err(e) => log::debug!(
                    "control link: no answer over {} at {address:?}: {e}",
                    self.config.name(path)
                ),
            }
        }
        Event::Unanswered(caller, turned_away)
    }

    async fn greet(
        &self,
        mut stream: TcpStream,
        path: Rank,
    ) -> io::Result<(TcpStream, Greeting, SocketAddr)> {
        let local = stream.local_addr()?;
        if self.here.borrow().path_of(local) != Some(path) {
            return Err(other(format!("went out from {local}, another path")));
        }
        stream.write_all(&self.greeting(path).encode()).await?;
        let greeting = read_greeting(&mut stream).await?;
        if greeting.cluster != self.cluster {
            return Err(other("another cluster, or another build of exo"));
        }
        let remote = stream.peer_addr()?;
        Ok((stream, greeting, remote))
    }
}

async fn dial(way: Way) -> io::Result<TcpStream> {
    let socket = if way.to.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    if let Some(from) = way.from {
        socket.bind((from, 0).into())?;
    }
    socket.connect(way.to).await
}

impl Line {
    fn start(
        key: LineKey,
        path: Rank,
        ours: bool,
        stream: TcpStream,
        remote: SocketAddr,
        events: mpsc::Sender<Event>,
    ) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        socket2::SockRef::from(&stream).set_send_buffer_size(SEND_BUFFER)?;
        let local = stream.local_addr()?;
        let (from, to) = stream.into_split();
        let (frames, queue) = mpsc::unbounded_channel();
        Ok(Self {
            since: Instant::now(),
            path,
            ours,
            local,
            remote,
            frames,
            _tasks: [
                AbortOnDrop(tokio::spawn(read_line(key, from, events.clone()))),
                AbortOnDrop(tokio::spawn(write_line(key, to, queue, events))),
            ],
        })
    }
}

async fn read_line(key: LineKey, from: OwnedReadHalf, events: mpsc::Sender<Event>) {
    let mut from = BufReader::with_capacity(2 * MAX_DATA, from);
    loop {
        let event = match Frame::read(&mut from).await {
            Ok(frame) => Event::Frame(key, frame),
            Err(e) => {
                _ = events.send(Event::Broke(key, e)).await;
                return;
            }
        };
        if events.send(event).await.is_err() {
            return;
        }
    }
}

async fn write_line(
    key: LineKey,
    to: OwnedWriteHalf,
    mut queue: mpsc::UnboundedReceiver<Frame>,
    events: mpsc::Sender<Event>,
) {
    let mut to = BufWriter::with_capacity(MAX_DATA, to);
    while let Some(frame) = queue.recv().await {
        let (first, data) = frame.encode();
        let written = async {
            to.write_all(&first).await?;
            if let Some(data) = &data {
                to.write_all(data).await?;
            }
            if queue.is_empty() {
                to.flush().await?;
            }
            Ok(())
        }
        .await;
        let event = match written {
            Err(e) => {
                // Without a word from the reader until then (which would end this task) it is this
                tokio::time::sleep(READER_FIRST).await;
                Event::Broke(key, e)
            }
            Ok(()) if data.is_some() => Event::Wrote(key, frame.size()),
            Ok(()) => continue,
        };
        let is_over = matches!(event, Event::Broke(..));
        if events.send(event).await.is_err() || is_over {
            return;
        }
    }
}

// ---- Connections to this node's programs ---------------------------------------------------

impl Relay {
    fn start(id: ZenohId, kind: StreamKind, events: &mpsc::Sender<Event>) -> io::Result<Self> {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        let listener = TcpListener::from_std(listener)?;
        let events = events.clone();
        let task = tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, _)) => {
                        let event = Event::Program(id, kind, stream);
                        if events.send(event).await.is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        log::warn!("control link to {id}: couldn't take a call: {e}");
                        tokio::time::sleep(Duration::from_millis(200)).await;
                    }
                }
            }
        });
        Ok(Self {
            kind,
            port,
            _task: AbortOnDrop(task),
        })
    }
}

/// How this node's end of a stream comes about
enum End {
    /// The program called
    Called(TcpStream),
    /// The program is to be called, at this port of the loopback; `None` if this node has none such
    Call(Option<u16>),
}

impl Program {
    fn start(key: StreamKey, end: End, events: &mpsc::Sender<Event>) -> Self {
        let (bytes, queue) = mpsc::unbounded_channel();
        let room = Arc::new(Semaphore::new(WINDOW));
        let task = tokio::spawn(run_program(key, end, queue, room.clone(), events.clone()));
        Self {
            bytes,
            room,
            _task: AbortOnDrop(task),
        }
    }
}

async fn run_program(
    key: StreamKey,
    end: End,
    queue: mpsc::UnboundedReceiver<Option<Bytes>>,
    room: Arc<Semaphore>,
    events: mpsc::Sender<Event>,
) {
    let connected = match end {
        End::Called(stream) => Ok(stream),
        End::Call(None) => Err(other("this node has no such program")),
        End::Call(Some(port)) => {
            let call = TcpStream::connect((Ipv4Addr::LOCALHOST, port));
            timeout(CONNECT_WITHIN, call)
                .await
                .unwrap_or_else(|late| Err(late.into()))
        }
    };
    let split = connected.and_then(|stream| {
        stream.set_nodelay(true)?;
        Ok(stream.into_split())
    });
    match split {
        Ok((from, to)) => {
            tokio::join!(
                read_program(key, from, &room, &events),
                write_program(key, to, queue, &events)
            );
        }
        Err(e) => _ = events.send(Event::Broken(key, e.to_string())).await,
    }
}

async fn read_program(
    key: StreamKey,
    mut from: OwnedReadHalf,
    room: &Semaphore,
    events: &mpsc::Sender<Event>,
) {
    let mut buffer = vec![0; MAX_DATA];
    loop {
        // No more than the window has room for
        let Ok(mut permits) = room.acquire().await else {
            return;
        };
        let more = room.available_permits().min(MAX_DATA - 1);
        if let Ok(more) = room.try_acquire_many(u32::try_from(more).unwrap_or(0)) {
            permits.merge(more);
        }
        let event = match from.read(&mut buffer[..permits.num_permits()]).await {
            Ok(0) => Event::Ended(key),
            Ok(size) => {
                if let Some(used) = permits.split(size) {
                    used.forget();
                }
                // Copied, so that a small message that waits doesn't keep a whole buffer
                Event::Sent(key, Bytes::copy_from_slice(&buffer[..size]))
            }
            Err(e) => Event::Broken(key, format!("reading from the program: {e}")),
        };
        let is_over = !matches!(event, Event::Sent(..));
        if events.send(event).await.is_err() || is_over {
            return;
        }
    }
}

async fn write_program(
    key: StreamKey,
    mut to: OwnedWriteHalf,
    mut queue: mpsc::UnboundedReceiver<Option<Bytes>>,
    events: &mpsc::Sender<Event>,
) {
    while let Some(item) = queue.recv().await {
        let written = match &item {
            Some(bytes) => to.write_all(bytes).await,
            None => to.shutdown().await,
        };
        let event = match (written, item) {
            (Ok(()), Some(bytes)) => Event::Took(key, bytes.len()),
            (Ok(()), None) => Event::Finished(key),
            (Err(e), _) => Event::Broken(key, format!("writing to the program: {e}")),
        };
        let is_over = !matches!(event, Event::Took(..));
        if events.send(event).await.is_err() || is_over {
            return;
        }
    }
}

#[cfg(test)]
#[path = "layer_tests.rs"]
mod tests;
