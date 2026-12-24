//! What two nodes keep up between them while the connections under it come and go: byte streams
//! that lose nothing and repeat nothing, and the choice of the connection that carries them.
//!
//! The two are in the same *session*, which has a number. The node with the greater id leads: on
//! every new connection it says which session it is in, and the other one agrees, or says that it
//! has given that session up; then a new one begins, with no streams. Nothing of a stream is taken
//! from a connection before both have agreed on the session over that same connection, so whatever
//! is still under way from an earlier session can't get into a later one.
//!
//! Each side sends all its streams over one connection, the best one that works, and takes what
//! arrives from any. When that connection breaks or goes silent, or a better one has worked for a
//! while, it goes on over another: every stream from the last byte the other side has said its
//! program has. What arrives twice is dropped. So the programs at the ends (zenoh, and the API's
//! clients and servers) notice nothing but a pause.
//!
//! A connection works while both directions do: the other side is heard, and it answers. The
//! session ends when none has worked for the grace, or once it is certain that the other exo is no
//! more: every connection closed, and its machine turns calls away or another exo answers there.
//! When only one side has ended it, it says so over whatever connection comes back.
//!
//! No clock is read here and nothing is sent: every input carries the time, and what has to be done
//! comes out as a list ([`Do`]). So it is tested with made-up times, and connections that break,
//! stall and come back at any moment.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::{Buf as _, Bytes};

use super::frame::{Frame, MAX_DATA, StreamKind};
use super::paths::Rank;

/// How often [`Session::tick`] is to be called
pub const TICK: Duration = Duration::from_millis(250);
/// How often each side says something on every connection
pub const PING_EVERY: Duration = Duration::from_secs(1);
/// A connection on which nothing was heard for this long doesn't work: three pings missed
pub const SILENT: Duration = Duration::from_secs(3);
/// ... nor does one on which the other side is heard and answers nothing for this long: what this
/// side sends doesn't arrive. On a slow path a ping waits behind what was sent before it.
pub const UNANSWERED: Duration = Duration::from_secs(6);
/// How long a better path has to work before the streams go back to it
pub const BACK_AFTER: Duration = Duration::from_secs(5);
/// ... and the longest that gets, for a path that keeps failing: it doubles each time the path
/// fails within `FLAPPING` of having been taken again
const BACK_AFTER_AT_MOST: Duration = Duration::from_secs(300);
const FLAPPING: Duration = Duration::from_secs(120);
/// How long a new session waits for the best path before it takes the best there is
const FIRST_CHOICE: Duration = Duration::from_secs(3);
/// How long the other machine has to go on turning calls away. An exo that is there listens before
/// it does anything else, and all the time.
const TURNED_AWAY_FOR: Duration = Duration::from_millis(500);
/// An exo that has closed every connection itself has stopped, unless there is a new one within
/// this time: a network that fails closes nothing. (It is long enough for one that is there to
/// notice that its own connections don't work, and to call.) This is for a node that can't make
/// calls itself, and so can't be turned away.
const HUNG_UP_FOR: Duration = Duration::from_secs(5);
/// A tick that comes this much too late says that this process didn't run meanwhile
const STALLED: Duration = Duration::from_secs(1);
/// How long no connection has to work before anybody is told: an exo that stops closes them all,
/// and then turns calls away
const WAITING_TOLD_AFTER: Duration = Duration::from_secs(1);
/// How much of a stream may be under way: what the other side's program hasn't taken yet. It
/// bounds the memory of a stream at either end, and has to hold what exo says while a drop is
/// ridden out (at its busiest some 1,000 events a second, of about 1 KB each).
pub const WINDOW: usize = 32 * 1024 * 1024;
/// How much data waits for a connection to take it. What comes later (a ping, say) waits behind it.
const QUEUE: usize = 256 * 1024;

pub type ChannelId = u64;
pub type StreamId = u64;

/// Numbers that never come again while this process lives. The other side may still be in a session,
/// or speak of a stream, that this one has long forgotten: an exo that was frozen for minutes wakes
/// where it was.
#[derive(Debug, Default)]
pub struct Numbers {
    sessions: AtomicU64,
    streams: AtomicU64,
}

/// How a connection ended
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Closed {
    /// The other side closed it
    HungUp,
    /// It broke, here or on the way
    Broke,
    /// This side closed it
    Dropped,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Do {
    Send(ChannelId, Frame),
    /// End the connection (its end needn't be reported back)
    Close(ChannelId),
    /// The other side opened a stream: connect it to this node's program of that kind
    Connect(StreamId, StreamKind),
    /// Give this to the stream's program, and say when it has it ([`Session::delivered`])
    Write(StreamId, Bytes),
    /// Nothing more comes for the program: tell it, then call [`Session::finished`]
    Finish(StreamId),
    /// The program may send this much more
    Allow(StreamId, usize),
    /// The stream is over: end the program's connection
    Drop(StreamId),
    Tell(Change),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// The session has begun: streams can be opened
    Up,
    /// The streams run over this path (again)
    Over(Rank),
    /// No connection works, and nothing has come since then: the streams wait
    Waiting(Instant),
    /// The session has ended, and every stream with it
    Down(Why),
}

/// Why a session ended
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    /// No connection worked for the grace
    Silent,
    /// The other machine is there, and no exo
    Stopped,
    /// Another exo is there now
    Replaced,
    /// The other side gave it up first
    GivenUp,
}

#[derive(Debug)]
struct Channel {
    path: Rank,
    /// Both sides have said, over it, that they are in the current session
    joined: bool,
    /// When anything last came over it
    heard: Instant,
    /// When the other side last showed that something sent over it had arrived
    answered: Instant,
    /// Data handed to it that it hasn't taken yet
    queued: usize,
    pinged: Option<(u64, Instant)>,
    round_trip: Option<Duration>,
}

impl Channel {
    fn works(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.heard) < SILENT
            && now.saturating_duration_since(self.answered) < UNANSWERED
    }

    /// The streams can run over it
    fn is_usable(&self, now: Instant) -> bool {
        self.joined && self.works(now)
    }
}

#[derive(Debug)]
struct History {
    /// Since when the path has worked, without a pause
    works_since: Option<Instant>,
    /// When the streams last came back to it from a lesser one
    taken_again: Option<Instant>,
    back_after: Duration,
}

#[derive(Debug)]
struct Stream {
    kind: StreamKind,
    /// The other side has shown that it knows the stream
    known: bool,
    open_due: bool,
    ack_due: bool,

    // What this node's program sends: `unacked` starts at `acked`; the piece at `at.0` is the next
    // to go, from its byte `at.1`, which is the stream's byte `next`
    unacked: VecDeque<Bytes>,
    acked: u64,
    at: (usize, usize),
    next: u64,
    /// Where it ended, if it has
    end: Option<u64>,
    end_sent: bool,
    end_acked: bool,

    // ... and what comes for it
    received: u64,
    /// How much of it the program has. The end counts as one more byte.
    delivered: u64,
    their_end: Option<u64>,
}

impl Stream {
    const fn new(kind: StreamKind, ours: bool) -> Self {
        Self {
            kind,
            known: !ours,
            open_due: ours,
            ack_due: false,
            unacked: VecDeque::new(),
            acked: 0,
            at: (0, 0),
            next: 0,
            end: None,
            end_sent: false,
            end_acked: false,
            received: 0,
            delivered: 0,
            their_end: None,
        }
    }

    /// Everything the other side may not have goes again
    fn start_over(&mut self) {
        self.open_due = !self.known;
        self.ack_due = true;
        self.at = (0, 0);
        self.next = self.acked;
        self.end_sent = self.end_acked;
    }

    fn next_frame(&mut self, stream: StreamId) -> Option<Frame> {
        let (piece, from) = self.at;
        if let Some(bytes) = self.unacked.get(piece) {
            let to = bytes.len().min(from + MAX_DATA);
            let offset = self.next;
            let bytes_sent = bytes.slice(from..to);
            self.next += bytes_sent.len() as u64;
            self.at = if to == bytes.len() {
                (piece + 1, 0)
            } else {
                (piece, to)
            };
            return Some(Frame::Data {
                stream,
                offset,
                bytes: bytes_sent,
            });
        }
        let end = self.end.filter(|_| !self.end_sent)?;
        self.end_sent = true;
        Some(Frame::End {
            stream,
            offset: end,
        })
    }

    /// The other side's program has everything before `offset`; returns how much of it is news,
    /// if any of it is (the end is, and no bytes)
    fn ack(&mut self, offset: u64) -> Option<usize> {
        self.known = true;
        let ended = !self.end_acked && self.end.is_some_and(|end| offset > end);
        self.end_acked |= ended;
        let mut news = 0;
        while self.acked < offset {
            let Some(front) = self.unacked.front_mut() else {
                break;
            };
            let left = usize::try_from(offset - self.acked).unwrap_or(usize::MAX);
            if front.len() <= left {
                let length = front.len();
                self.unacked.pop_front();
                self.at = match self.at {
                    (0, _) => (0, 0),
                    (piece, from) => (piece - 1, from),
                };
                self.acked += length as u64;
                news += length;
            } else {
                front.advance(left);
                if self.at.0 == 0 {
                    self.at.1 = self.at.1.saturating_sub(left);
                }
                self.acked += left as u64;
                news += left;
            }
        }
        self.next = self.next.max(self.acked);
        (news > 0 || ended).then_some(news)
    }

    /// Both directions have ended, and each side knows that the other one does
    fn is_over(&self) -> bool {
        self.end_acked && self.their_end.is_some_and(|end| self.delivered > end) && !self.ack_due
    }
}

/// How a path between the two nodes is doing
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathNow {
    /// A connection over it works
    pub works: bool,
    pub round_trip: Option<Duration>,
}

#[derive(Debug)]
pub struct Session {
    leads: bool,
    grace: Duration,
    number: u64,
    /// The leading side has begun session `number`, though the other may not have agreed yet
    offered: bool,
    /// Both are in session `number`
    live: bool,
    channels: BTreeMap<ChannelId, Channel>,
    history: Vec<History>,
    /// The connection the streams run over
    carrying: Option<ChannelId>,
    /// ... and its path, which stays when the connection is lost
    over: Option<Rank>,
    /// What was last told about it: the path, or that the streams wait
    told: Option<Rank>,
    told_waiting: bool,
    /// Since when no connection works
    waiting: Option<Instant>,
    /// When both had first agreed on the session
    began: Option<Instant>,
    /// When anything last came over any connection
    heard: Instant,
    /// When a connection last worked, both ways
    alive: Instant,
    /// ... which was only taken for granted, for a new one. That counts once: what is small gets
    /// through some paths on which nothing else does. (If each new one answers a ping before it
    /// carries anything the session does live on over such a path. Then zenoh's lease ends it.)
    is_credit: bool,
    /// Since when the other machine turns calls away, with no connection that works
    turned_away: Option<Instant>,
    /// When the other side last closed a connection that worked
    hung_up: Option<Instant>,
    /// When one that worked last broke
    broke: Option<Instant>,
    /// Another exo has answered where this one was
    replaced: bool,
    streams: BTreeMap<StreamId, Stream>,
    /// Streams this side is done with, until the other one says that it is, too. Without that a
    /// last word lost with its connection (that everything has arrived, say) would leave the
    /// other side with a stream that never ends.
    resets: BTreeSet<StreamId>,
    resets_due: Vec<StreamId>,
    numbers: Arc<Numbers>,
    /// The latest stream the other side has opened
    theirs: StreamId,
    /// The API's stream whose turn it is
    turn: StreamId,
    ticked: Option<Instant>,
    pings: u64,
    next_ping: Option<Instant>,
    todo: Vec<Do>,
}

impl Session {
    pub fn new(
        leads: bool,
        paths: usize,
        grace: Duration,
        numbers: Arc<Numbers>,
        now: Instant,
    ) -> Self {
        Self {
            leads,
            grace,
            number: 0,
            offered: false,
            live: false,
            channels: BTreeMap::new(),
            history: (0..paths)
                .map(|_| History {
                    works_since: None,
                    taken_again: None,
                    back_after: BACK_AFTER,
                })
                .collect(),
            carrying: None,
            over: None,
            told: None,
            told_waiting: false,
            waiting: None,
            began: None,
            heard: now,
            alive: now,
            is_credit: false,
            turned_away: None,
            hung_up: None,
            broke: None,
            replaced: false,
            streams: BTreeMap::new(),
            resets: BTreeSet::new(),
            resets_due: Vec::new(),
            numbers,
            theirs: 0,
            turn: 0,
            ticked: None,
            pings: 0,
            next_ping: None,
            todo: Vec::new(),
        }
    }

    /// What has to be done after the calls since the last time, in this order
    pub fn take(&mut self) -> Vec<Do> {
        std::mem::take(&mut self.todo)
    }

    pub const fn is_live(&self) -> bool {
        self.live
    }

    /// The path the streams run over; `None` while they wait
    pub fn path(&self) -> Option<Rank> {
        self.over.filter(|_| self.live && self.waiting.is_none())
    }

    pub fn has_stream(&self, kind: StreamKind) -> bool {
        self.streams.values().any(|stream| stream.kind == kind)
    }

    /// Whether a connection works
    pub fn works(&self, channel: ChannelId, now: Instant) -> bool {
        self.channels
            .get(&channel)
            .is_some_and(|channel| channel.works(now))
    }

    pub fn paths(&self, now: Instant) -> Vec<PathNow> {
        (0..self.history.len())
            .map(|path| {
                let working = self
                    .channels
                    .values()
                    .filter(|channel| channel.path == path && channel.is_usable(now));
                PathNow {
                    works: working.clone().next().is_some(),
                    round_trip: working.filter_map(|channel| channel.round_trip).min(),
                }
            })
            .collect()
    }

    // ---- Connections -----------------------------------------------------------------------

    /// There is a new connection to the other node, over `path`
    pub fn connected(&mut self, id: ChannelId, path: Rank, now: Instant) {
        self.channels.insert(
            id,
            Channel {
                path,
                joined: false,
                heard: now,
                answered: now,
                queued: 0,
                pinged: None,
                round_trip: None,
            },
        );
        self.heard = now;
        if !std::mem::replace(&mut self.is_credit, true) {
            self.alive = now;
        }
        self.turned_away = None;
        self.hung_up = None;
        self.replaced = false;
        if self.leads {
            if self.offered {
                self.todo.push(Do::Send(id, Frame::Session(self.number)));
            } else {
                self.begin_next();
            }
        }
    }

    /// A connection has ended
    pub fn closed(&mut self, id: ChannelId, how: Closed, now: Instant) {
        let Some(channel) = self.channels.remove(&id) else {
            return;
        };
        // One that had been silent before says nothing about the others
        if channel.works(now) {
            match how {
                Closed::HungUp => self.hung_up = Some(now),
                Closed::Broke => self.broke = Some(now),
                Closed::Dropped => {}
            }
        }
        if self.carrying == Some(id) {
            self.carrying = None;
        }
        self.choose(now);
    }

    /// It has taken this much of what it was given
    pub fn wrote(&mut self, id: ChannelId, size: usize) {
        if let Some(channel) = self.channels.get_mut(&id) {
            channel.queued = channel.queued.saturating_sub(size);
            if self.carrying == Some(id) {
                self.pump();
            }
        }
    }

    pub fn received(&mut self, id: ChannelId, frame: Frame, now: Instant) {
        let Some(channel) = self.channels.get_mut(&id) else {
            return;
        };
        channel.heard = now;
        self.heard = now;
        let joined = channel.joined && self.live;
        match frame {
            Frame::Ping(number) => self.todo.push(Do::Send(id, Frame::Pong(number))),
            Frame::Pong(number) => {
                if let Some((latest, at)) = channel.pinged
                    && latest == number
                {
                    channel.round_trip = Some(now.saturating_duration_since(at));
                }
                self.answered(id, now);
            }
            // Whoever holds the connections keeps the addresses
            Frame::Addresses(_) => {}
            Frame::Session(number) if !self.leads => self.offered_there(id, number, now),
            Frame::Agreed(number) if self.leads => self.agreed(id, number, now),
            Frame::GivenUp(number) if self.leads => {
                if self.offered && number == self.number {
                    self.end(Why::GivenUp);
                    self.begin_next();
                }
            }
            Frame::Session(_) | Frame::Agreed(_) | Frame::GivenUp(_) => {}
            _ if !joined => {}
            Frame::Open { stream, kind } => self.opened_there(id, stream, kind),
            Frame::Data {
                stream,
                offset,
                bytes,
            } => self.data(id, stream, offset, &bytes),
            Frame::End { stream, offset } => self.ended_there(id, stream, offset),
            Frame::Ack { stream, offset } => match self.streams.get_mut(&stream) {
                Some(it) => {
                    if let Some(news) = it.ack(offset) {
                        if news > 0 {
                            self.todo.push(Do::Allow(stream, news));
                        }
                        // It came over any connection, but what it is about went over this one
                        if let Some(carrying) = self.carrying {
                            self.answered(carrying, now);
                        }
                    }
                    self.pump();
                }
                None => self.not_here(id, stream),
            },
            Frame::Reset(stream) => {
                // What opens it may still be under way over another connection
                if self.is_theirs(stream) {
                    self.theirs = self.theirs.max(stream);
                }
                self.drop_stream(stream);
                self.todo.push(Do::Send(id, Frame::Gone(stream)));
            }
            Frame::Gone(stream) => {
                self.resets.remove(&stream);
                self.drop_stream(stream);
            }
        }
    }

    /// Something sent over this connection has arrived
    fn answered(&mut self, id: ChannelId, now: Instant) {
        if let Some(channel) = self.channels.get_mut(&id) {
            channel.answered = now;
            self.alive = now;
            self.is_credit = false;
        }
    }

    /// The other node's machine turned a call away, at an address this session ran over: nothing
    /// listens there
    pub fn turned_away(&mut self, now: Instant) {
        if !self.live || self.any_works(now) {
            self.turned_away = None;
            return;
        }
        let since = *self.turned_away.get_or_insert(now);
        if now.saturating_duration_since(since) >= TURNED_AWAY_FOR {
            self.end(Why::Stopped);
        }
    }

    /// Another exo answered at an address this session ran over
    pub fn replaced(&mut self, now: Instant) {
        self.replaced = true;
        self.end_if_replaced(now);
    }

    fn end_if_replaced(&mut self, now: Instant) {
        if self.live && self.replaced && !self.any_works(now) {
            self.end(Why::Replaced);
        }
    }

    fn any_works(&self, now: Instant) -> bool {
        self.channels.values().any(|channel| channel.works(now))
    }

    /// Whether the other exo has closed everything, as one that stops does: the last thing it did
    /// was to close a connection that worked, and nothing broke around then. Those still open here
    /// had been silent already: their network had failed before.
    fn has_hung_up(&self, now: Instant) -> bool {
        self.hung_up.is_some_and(|at| {
            now.saturating_duration_since(at) >= HUNG_UP_FOR
                && self.heard <= at
                && self.broke.is_none_or(|broke| at >= broke + SILENT)
                && self
                    .channels
                    .values()
                    .all(|channel| at >= channel.heard + PING_EVERY)
        })
    }

    /// To be called every `TICK`
    pub fn tick(&mut self, now: Instant) {
        // Time in which this process itself didn't run says nothing about the other one: what it
        // sent meanwhile is still waiting to be read
        let late = self.ticked.replace(now).map_or(Duration::ZERO, |before| {
            now.saturating_duration_since(before).saturating_sub(TICK)
        });
        if late >= STALLED {
            let shift = |at: &mut Instant| *at = now.min(*at + late);
            shift(&mut self.heard);
            shift(&mut self.alive);
            for channel in self.channels.values_mut() {
                shift(&mut channel.heard);
                shift(&mut channel.answered);
            }
        }

        self.end_if_replaced(now);
        if self.any_works(now) {
            self.turned_away = None;
        } else if self.has_hung_up(now) {
            self.end(Why::Stopped);
        }
        if now.saturating_duration_since(self.alive) >= self.grace {
            self.end(Why::Silent);
        }
        let dead: Vec<ChannelId> = self
            .channels
            .iter()
            .filter(|(_, channel)| now.saturating_duration_since(channel.heard) >= self.grace)
            .map(|(&id, _)| id)
            .collect();
        for id in dead {
            self.channels.remove(&id);
            if self.carrying == Some(id) {
                self.carrying = None;
            }
            self.todo.push(Do::Close(id));
        }
        // Over whichever are left: the other side may not know that the last one is over. (Not if
        // its answer can't come: it would be in a session alone.)
        if self.leads && !self.offered && self.any_works(now) {
            self.begin_next();
        }

        if self.next_ping.is_none_or(|at| now >= at) {
            self.next_ping = Some(now + PING_EVERY);
            self.pings += 1;
            for (&id, channel) in &mut self.channels {
                channel.pinged = Some((self.pings, now));
                self.todo.push(Do::Send(id, Frame::Ping(self.pings)));
            }
        }
        for (path, history) in self.history.iter_mut().enumerate() {
            let works = self
                .channels
                .values()
                .any(|channel| channel.path == path && channel.is_usable(now));
            history.works_since = works.then(|| history.works_since.unwrap_or(now));
        }
        self.choose(now);
        self.tell(now);
    }

    // ---- The session -----------------------------------------------------------------------

    /// The leading side begins a session, on every connection there is
    fn begin_next(&mut self) {
        if self.channels.is_empty() {
            return;
        }
        self.number = 1 + self.numbers.sessions.fetch_add(1, Ordering::Relaxed);
        self.offered = true;
        for (&id, channel) in &mut self.channels {
            channel.joined = false;
            self.todo.push(Do::Send(id, Frame::Session(self.number)));
        }
    }

    fn agreed(&mut self, id: ChannelId, number: u64, now: Instant) {
        if self.offered && number == self.number {
            self.join(id, now);
        }
    }

    fn offered_there(&mut self, id: ChannelId, number: u64, now: Instant) {
        if number < self.number || number == self.number && !self.live {
            self.todo.push(Do::Send(id, Frame::GivenUp(number)));
            return;
        }
        if number > self.number {
            // It has begun another one: it has given up the one this side is still in
            self.end(Why::GivenUp);
            self.number = number;
            for channel in self.channels.values_mut() {
                channel.joined = false;
            }
        }
        self.todo.push(Do::Send(id, Frame::Agreed(number)));
        self.join(id, now);
    }

    fn join(&mut self, id: ChannelId, now: Instant) {
        if let Some(channel) = self.channels.get_mut(&id) {
            channel.joined = true;
        }
        if !self.live {
            self.live = true;
            self.began = Some(now);
            self.alive = now;
            self.todo.push(Do::Tell(Change::Up));
        }
        // Streams that wait go on now, not at the next tick
        self.choose(now);
    }

    fn end(&mut self, why: Why) {
        if !self.live {
            return;
        }
        self.live = false;
        self.offered = false;
        self.carrying = None;
        self.over = None;
        self.told = None;
        self.told_waiting = false;
        self.waiting = None;
        self.began = None;
        self.turned_away = None;
        self.hung_up = None;
        self.replaced = false;
        self.is_credit = false;
        for (&id, channel) in &mut self.channels {
            channel.joined = false;
            // One that comes back would go on carrying what nobody here takes any more. (The
            // leading side begins the next session over it.)
            if !self.leads {
                self.todo.push(Do::Send(id, Frame::GivenUp(self.number)));
            }
        }
        for stream in std::mem::take(&mut self.streams).into_keys() {
            self.todo.push(Do::Drop(stream));
        }
        self.resets.clear();
        self.resets_due.clear();
        self.todo.push(Do::Tell(Change::Down(why)));
    }

    // ---- Which connection carries the streams ----------------------------------------------

    fn choose(&mut self, now: Instant) {
        if !self.live {
            return;
        }
        let best = |wanted: &dyn Fn(&Channel) -> bool| {
            self.channels
                .iter()
                .filter(|(_, channel)| channel.is_usable(now) && wanted(channel))
                .min_by_key(|(id, channel)| (channel.path, **id))
                .map(|(&id, channel)| (id, channel.path))
        };
        let carrying = self.carrying.and_then(|id| self.channels.get(&id));
        let next = match carrying {
            // It works: only a better path that has worked for a while takes over
            Some(current) if current.works(now) => best(&|channel| {
                channel.path < current.path
                    && self.history.get(channel.path).is_some_and(|history| {
                        history.works_since.is_some_and(|since| {
                            now.saturating_duration_since(since) >= history.back_after
                        })
                    })
            }),
            // It is silent and another isn't. When they all fell silent at once it is the other
            // node (or this one's network) that is stuck: the one heard a moment longer is no
            // better, and all come back together.
            Some(current) => best(&|channel| {
                channel.heard >= current.heard + PING_EVERY
                    || channel.answered >= current.answered + PING_EVERY
            }),
            None => best(&|_| true).filter(|&(_, path)| {
                path == 0
                    || self.over.is_some()
                    || self
                        .began
                        .is_some_and(|began| now.saturating_duration_since(began) >= FIRST_CHOICE)
            }),
        };
        if let Some((id, path)) = next {
            self.carry_on(id, path, now);
        }
        let works = self.channels.values().any(|channel| channel.is_usable(now));
        self.waiting = (!works).then(|| self.waiting.unwrap_or(now));
    }

    /// Says what has become of it, on a tick: not each step of a node that stops
    fn tell(&mut self, now: Instant) {
        if !self.live {
            return;
        }
        if let Some(since) = self.waiting {
            if !self.told_waiting && now.saturating_duration_since(since) >= WAITING_TOLD_AFTER {
                self.told = None;
                self.told_waiting = true;
                self.todo.push(Do::Tell(Change::Waiting(self.alive)));
            }
        } else if self.carrying.is_some()
            && let Some(over) = self.over
            && self.told != Some(over)
        {
            self.told = Some(over);
            self.told_waiting = false;
            self.todo.push(Do::Tell(Change::Over(over)));
        }
    }

    fn carry_on(&mut self, id: ChannelId, path: Rank, now: Instant) {
        if let Some(left) = self.over
            && left < path
            && let Some(history) = self.history.get_mut(left)
        {
            // It failed. If it had just been taken again, it has to work for longer next time.
            // (When all had failed, that says nothing about this one.)
            let flapped = history
                .taken_again
                .is_some_and(|taken| now.saturating_duration_since(taken) < FLAPPING);
            if self.waiting.is_none() {
                history.back_after = if flapped {
                    (history.back_after * 2).min(BACK_AFTER_AT_MOST)
                } else {
                    BACK_AFTER
                };
            }
            history.works_since = None;
        }
        if self.over.is_some_and(|left| left > path)
            && let Some(history) = self.history.get_mut(path)
        {
            history.taken_again = Some(now);
        }
        self.carrying = Some(id);
        self.over = Some(path);
        for stream in self.streams.values_mut() {
            stream.start_over();
        }
        self.resets_due = self.resets.iter().copied().collect();
        self.pump();
    }

    /// Gives the connection what is due, and as much data as it has room for
    fn pump(&mut self) {
        let Some(id) = self.carrying else {
            return;
        };
        let Some(channel) = self.channels.get_mut(&id) else {
            return;
        };
        // In the order of their numbers: the other side takes a stream numbered below the latest it
        // knows for one that is over
        for (&stream, it) in &mut self.streams {
            if std::mem::take(&mut it.open_due) {
                let kind = it.kind;
                self.todo.push(Do::Send(id, Frame::Open { stream, kind }));
            }
            if std::mem::take(&mut it.ack_due) {
                let offset = it.delivered;
                self.todo.push(Do::Send(id, Frame::Ack { stream, offset }));
            }
        }
        // All that zenoh has first, then a frame of each of the others in turn
        let mut order: Vec<StreamId> = self.streams.keys().copied().collect();
        order.sort_by_key(|stream| {
            let kind = self.streams.get(stream).map(|it| it.kind);
            (kind, *stream < self.turn, *stream)
        });
        let mut any = true;
        while any && channel.queued < QUEUE {
            any = false;
            for &stream in &order {
                let Some(it) = self.streams.get_mut(&stream) else {
                    continue;
                };
                while channel.queued < QUEUE
                    && let Some(frame) = it.next_frame(stream)
                {
                    // Only data is reported back once it is written
                    if matches!(frame, Frame::Data { .. }) {
                        channel.queued += frame.size();
                    }
                    self.todo.push(Do::Send(id, frame));
                    any = true;
                    if it.kind != StreamKind::Zenoh {
                        break;
                    }
                }
                if channel.queued >= QUEUE {
                    if it.kind != StreamKind::Zenoh {
                        self.turn = stream + 1;
                    }
                    break;
                }
            }
        }
        let over: Vec<StreamId> = self
            .streams
            .iter()
            .filter(|(_, it)| it.is_over())
            .map(|(&stream, _)| stream)
            .collect();
        for stream in over {
            self.retire(stream);
        }
        for stream in self.resets_due.drain(..) {
            self.todo.push(Do::Send(id, Frame::Reset(stream)));
        }
    }

    /// This side is done with the stream; the other one is told until it says that it is, too
    fn retire(&mut self, stream: StreamId) {
        if self.streams.contains_key(&stream) {
            self.drop_stream(stream);
            self.resets.insert(stream);
            self.resets_due.push(stream);
        }
    }

    // ---- Streams: what the other side says about them --------------------------------------

    /// Whether the other side opens the streams with such a number
    const fn is_theirs(&self, stream: StreamId) -> bool {
        (stream % 2 == 0) == self.leads
    }

    fn not_here(&mut self, id: ChannelId, stream: StreamId) {
        self.todo.push(Do::Send(id, Frame::Gone(stream)));
    }

    fn drop_stream(&mut self, stream: StreamId) {
        if self.streams.remove(&stream).is_some() {
            self.todo.push(Do::Drop(stream));
        }
    }

    fn opened_there(&mut self, id: ChannelId, stream: StreamId, kind: StreamKind) {
        if self.streams.contains_key(&stream) {
            // Said again, over another connection
            return;
        }
        if !self.is_theirs(stream) || stream <= self.theirs {
            self.not_here(id, stream);
            return;
        }
        self.theirs = stream;
        self.streams.insert(stream, Stream::new(kind, false));
        self.todo.push(Do::Connect(stream, kind));
    }

    fn data(&mut self, id: ChannelId, stream: StreamId, offset: u64, bytes: &Bytes) {
        let Some(it) = self.streams.get_mut(&stream) else {
            self.not_here(id, stream);
            return;
        };
        it.known = true;
        let end = offset.saturating_add(bytes.len() as u64);
        if end <= it.received {
            return;
        }
        let had = it.received.checked_sub(offset);
        let is_allowed = end - it.delivered.min(end) <= WINDOW as u64 && it.their_end.is_none();
        let Some(had) = had.filter(|_| is_allowed) else {
            self.makes_no_sense(stream);
            return;
        };
        it.received = end;
        let news = bytes.slice(usize::try_from(had).unwrap_or(0)..);
        self.todo.push(Do::Write(stream, news));
    }

    fn ended_there(&mut self, id: ChannelId, stream: StreamId, offset: u64) {
        let Some(it) = self.streams.get_mut(&stream) else {
            self.not_here(id, stream);
            return;
        };
        it.known = true;
        if it.their_end.is_some() {
            // Said again
        } else if offset == it.received {
            it.their_end = Some(offset);
            self.todo.push(Do::Finish(stream));
        } else {
            self.makes_no_sense(stream);
        }
    }

    /// Something is missing before what just came, or there is more than there may be. Each
    /// connection keeps its order and starts at a byte this side has, so that can't be; if it is,
    /// the stream can't go on, and the programs at its ends begin again.
    fn makes_no_sense(&mut self, stream: StreamId) {
        self.abandon(stream);
    }

    // ---- Streams: what this node's programs do ---------------------------------------------

    /// A program of this node wants to talk to the one of that kind on the other; `None` without a
    /// session
    pub fn open(&mut self, kind: StreamKind) -> Option<StreamId> {
        if !self.live {
            return None;
        }
        // The leading side's streams have odd numbers, the other's even ones
        let before = self.numbers.streams.fetch_add(1, Ordering::Relaxed);
        let stream = 2 * before + if self.leads { 1 } else { 2 };
        self.streams.insert(stream, Stream::new(kind, true));
        self.pump();
        Some(stream)
    }

    pub fn send(&mut self, stream: StreamId, bytes: Bytes) {
        if let Some(it) = self.streams.get_mut(&stream)
            && !bytes.is_empty()
            && it.end.is_none()
        {
            it.unacked.push_back(bytes);
            self.pump();
        }
    }

    /// The program sends nothing more
    pub fn end_of(&mut self, stream: StreamId) {
        if let Some(it) = self.streams.get_mut(&stream)
            && it.end.is_none()
        {
            let unacked: usize = it.unacked.iter().map(Bytes::len).sum();
            it.end = Some(it.acked + unacked as u64);
            self.pump();
        }
    }

    /// The program's connection has broken, or it couldn't be reached
    pub fn abandon(&mut self, stream: StreamId) {
        self.retire(stream);
        self.pump();
    }

    /// The program has taken this much more of what came for it
    pub fn delivered(&mut self, stream: StreamId, size: usize) {
        if let Some(it) = self.streams.get_mut(&stream) {
            it.delivered += size as u64;
            it.ack_due = true;
            self.pump();
        }
    }

    /// The program was told that nothing more comes
    pub fn finished(&mut self, stream: StreamId) {
        self.delivered(stream, 1);
    }
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
