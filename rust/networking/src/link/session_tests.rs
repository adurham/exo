//! Two sessions and the connections between them, all in made-up time

use std::collections::{BTreeMap, VecDeque};

use super::*;

const GRACE: Duration = Duration::from_secs(20);
const STEP: Duration = Duration::from_millis(10);
/// What a connection's socket takes though nothing arrives at the other end
const SOCKET: usize = 1024 * 1024;

/// A small random number generator, so that a seed gives the same run everywhere
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    fn one_in(&mut self, times: u64) -> bool {
        self.below(times) == 0
    }
}

/// The byte a program sends at `offset` of a stream; `side` sends it
fn byte(stream: StreamId, side: usize, offset: u64) -> u8 {
    let mixed = (stream ^ (offset / 7) ^ ((side as u64) << 9)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (mixed >> 56) as u8
}

struct Wire {
    path: Rank,
    /// Nothing that a side sends arrives (a pulled cable, a frozen switch), and neither side is told
    stalled: [bool; 2],
    /// Nor what comes after something bigger than a packet
    only_small: bool,
    /// Whether each side still has its end
    open: [bool; 2],
    /// What each side has sent and hasn't arrived: when it can
    under_way: [VecDeque<(Instant, Frame)>; 2],
    /// Data each side's socket has taken, to be told once there is room again
    in_socket: [VecDeque<usize>; 2],
}

/// What a program does on its end of a stream
#[derive(Default)]
struct Program {
    sent: u64,
    to_send: u64,
    ended: bool,
    allowed: usize,
    got: u64,
    /// The other side's program sends no more
    finished: bool,
    /// To be said that it has them: how many bytes, `None` for the end
    takes: VecDeque<Option<usize>>,
}

struct Node {
    session: Session,
    numbers: Arc<Numbers>,
    programs: BTreeMap<StreamId, Program>,
    changes: Vec<Change>,
    /// Streams this side saw end in order, with everything there
    complete: Vec<StreamId>,
    /// The time this node's process doesn't run
    frozen: bool,
}

struct Pair {
    now: Instant,
    nodes: [Node; 2],
    wires: BTreeMap<ChannelId, Wire>,
    next_wire: ChannelId,
    next_tick: [Instant; 2],
    /// For the order in which what has arrived is read, if it isn't always the same
    order: Option<Random>,
    /// The paths on which only small packets get through
    only_small: Vec<Rank>,
}

impl Pair {
    /// Side 0 leads
    fn new() -> Self {
        let now = Instant::now();
        let node = |leads| {
            let numbers = Arc::new(Numbers::default());
            Node {
                session: Session::new(leads, 3, GRACE, numbers.clone(), now),
                numbers,
                programs: BTreeMap::new(),
                changes: Vec::new(),
                complete: Vec::new(),
                frozen: false,
            }
        };
        Self {
            now,
            nodes: [node(true), node(false)],
            wires: BTreeMap::new(),
            next_wire: 1,
            next_tick: [now, now + TICK / 2],
            order: None,
            only_small: Vec::new(),
        }
    }

    /// The side forgets the other node, as it does a minute after it was lost
    fn forget(&mut self, side: usize) {
        let node = &mut self.nodes[side];
        assert!(!node.session.is_live() && node.programs.is_empty());
        node.session = Session::new(side == 0, 3, GRACE, node.numbers.clone(), self.now);
        for id in self.wires.keys().copied().collect::<Vec<_>>() {
            self.close(id, side, Closed::Dropped);
        }
    }

    fn connect(&mut self, path: Rank) -> ChannelId {
        let id = self.next_wire;
        self.next_wire += 1;
        self.wires.insert(
            id,
            Wire {
                path,
                stalled: [false; 2],
                only_small: self.only_small.contains(&path),
                open: [true; 2],
                under_way: Default::default(),
                in_socket: Default::default(),
            },
        );
        for side in 0..2 {
            self.nodes[side].session.connected(id, path, self.now);
        }
        self.settle();
        id
    }

    /// One side's end breaks. The other side isn't told unless the connection can still say so.
    fn cut(&mut self, id: ChannelId, side: usize) {
        self.close(id, side, Closed::Broke);
    }

    fn close(&mut self, id: ChannelId, side: usize, how: Closed) {
        let Some(wire) = self.wires.get_mut(&id) else {
            return;
        };
        if !std::mem::take(&mut wire.open[side]) {
            return;
        }
        let told = !wire.stalled[side] && wire.open[1 - side];
        self.nodes[side].session.closed(id, how, self.now);
        if told {
            let there = match how {
                Closed::Dropped => Closed::HungUp,
                other => other,
            };
            self.close(id, 1 - side, there);
        }
        if self.wires.get(&id).is_some_and(|it| it.open == [false; 2]) {
            self.wires.remove(&id);
        }
    }

    fn cut_all(&mut self) {
        for id in self.wires.keys().copied().collect::<Vec<_>>() {
            self.cut(id, 0);
            self.cut(id, 1);
        }
        self.settle();
    }

    fn stall(&mut self, path: Rank, stalled: bool) {
        for wire in self.wires.values_mut().filter(|wire| wire.path == path) {
            wire.stalled = [stalled; 2];
        }
    }

    /// This side's exo is killed: its machine closes everything
    fn kill(&mut self, side: usize) {
        self.nodes[side].frozen = true;
        for id in self.wires.keys().copied().collect::<Vec<_>>() {
            if let Some(wire) = self.wires.get_mut(&id)
                && !wire.stalled[side]
            {
                self.close(id, 1 - side, Closed::HungUp);
            }
        }
        self.settle();
    }

    /// Does what the sessions ask for, until neither asks for anything more now
    fn settle(&mut self) {
        loop {
            let mut any = false;
            for side in 0..2 {
                for todo in self.nodes[side].session.take() {
                    any = true;
                    self.act(side, todo);
                }
            }
            if !any {
                return;
            }
        }
    }

    fn act(&mut self, side: usize, todo: Do) {
        let node = &mut self.nodes[side];
        match todo {
            Do::Send(id, frame) => {
                if let Some(wire) = self.wires.get_mut(&id)
                    && wire.open[side]
                {
                    if matches!(frame, Frame::Data { .. }) {
                        wire.in_socket[side].push_back(frame.size());
                    }
                    let delay = Duration::from_micros(200 * (wire.path as u64 + 1));
                    wire.under_way[side].push_back((self.now + delay, frame));
                }
            }
            Do::Close(id) => {
                if let Some(wire) = self.wires.get_mut(&id) {
                    wire.open[side] = false;
                    if !wire.stalled[side] {
                        self.close(id, 1 - side, Closed::HungUp);
                    }
                }
                if self.wires.get(&id).is_some_and(|it| it.open == [false; 2]) {
                    self.wires.remove(&id);
                }
            }
            Do::Connect(stream, _) => {
                let before = node.programs.insert(
                    stream,
                    Program {
                        allowed: WINDOW,
                        // As much back as a small answer
                        to_send: 5_000 + stream * 13 % 1_000,
                        ..Program::default()
                    },
                );
                assert!(before.is_none(), "stream {stream} opened twice");
            }
            Do::Write(stream, bytes) => {
                let program = node.programs.get_mut(&stream).expect("a program");
                assert!(!program.finished, "data after the end");
                for &got in &bytes {
                    assert_eq!(
                        got,
                        byte(stream, 1 - side, program.got),
                        "stream {stream} at {}",
                        program.got
                    );
                    program.got += 1;
                }
                program.takes.push_back(Some(bytes.len()));
            }
            Do::Finish(stream) => {
                let program = node.programs.get_mut(&stream).expect("a program");
                assert!(!std::mem::replace(&mut program.finished, true));
                program.takes.push_back(None);
            }
            Do::Allow(stream, size) => {
                node.programs.get_mut(&stream).expect("a program").allowed += size;
            }
            Do::Drop(stream) => {
                let program = node.programs.remove(&stream).expect("a program");
                if program.finished && program.ended && program.takes.is_empty() {
                    node.complete.push(stream);
                }
            }
            Do::Tell(change) => node.changes.push(change),
        }
    }

    /// Lets the time pass, a step at a time
    fn run(&mut self, time: Duration) {
        let until = self.now + time;
        while self.now < until {
            self.step();
        }
    }

    fn step(&mut self) {
        self.now += STEP;
        for side in 0..2 {
            if !self.nodes[side].frozen && self.now >= self.next_tick[side] {
                self.nodes[side].session.tick(self.now);
                self.next_tick[side] = self.now + TICK;
            }
        }
        self.settle();
        let mut reads: Vec<(ChannelId, usize)> = self
            .wires
            .keys()
            .flat_map(|&id| [(id, 0), (id, 1)])
            .collect();
        if let Some(random) = &mut self.order {
            reads.sort_by_cached_key(|_| random.next());
        }
        for (id, side) in reads {
            self.carry(id, side);
        }
        for side in 0..2 {
            if !self.nodes[side].frozen {
                self.run_programs(side);
            }
        }
        self.settle();
    }

    /// Takes over what `side` has sent on this connection as far as the other side reads
    fn carry(&mut self, id: ChannelId, side: usize) {
        while let Some(wire) = self.wires.get_mut(&id) {
            let stuck = wire.only_small
                && matches!(wire.under_way[side].front(), Some((_, frame)) if frame.size() > 1_400);
            let reads = !wire.stalled[side]
                && !stuck
                && wire.open[1 - side]
                && !self.nodes[1 - side].frozen;
            // A socket takes some data even when nothing arrives
            let waiting: usize = wire.in_socket[side].iter().sum();
            let kept = if reads { 0 } else { SOCKET };
            if waiting > kept
                && !self.nodes[side].frozen
                && let Some(size) = wire.in_socket[side].pop_front()
            {
                self.nodes[side].session.wrote(id, size);
                self.settle();
                continue;
            }
            let arrives = wire.under_way[side]
                .front()
                .is_some_and(|(at, _)| *at <= self.now);
            if !reads || !arrives {
                return;
            }
            let Some((_, frame)) = wire.under_way[side].pop_front() else {
                return;
            };
            self.nodes[1 - side].session.received(id, frame, self.now);
            self.settle();
        }
    }

    fn run_programs(&mut self, side: usize) {
        for stream in self.nodes[side]
            .programs
            .keys()
            .copied()
            .collect::<Vec<_>>()
        {
            let node = &mut self.nodes[side];
            let Some(program) = node.programs.get_mut(&stream) else {
                continue;
            };
            for take in program.takes.drain(..) {
                match take {
                    Some(size) => node.session.delivered(stream, size),
                    None => node.session.finished(stream),
                }
            }
            let left = program.to_send - program.sent;
            let size = left.min(200_000).min(program.allowed as u64);
            if size > 0 {
                let bytes: Vec<u8> = (program.sent..program.sent + size)
                    .map(|offset| byte(stream, side, offset))
                    .collect();
                program.sent += size;
                program.allowed -= bytes.len();
                node.session.send(stream, Bytes::from(bytes));
            } else if left == 0 && !program.ended {
                program.ended = true;
                node.session.end_of(stream);
            }
        }
    }

    /// A program of `side` opens a stream and sends this much on it
    fn open(&mut self, side: usize, to_send: u64) -> StreamId {
        let node = &mut self.nodes[side];
        let stream = node.session.open(StreamKind::Api).expect("a session");
        node.programs.insert(
            stream,
            Program {
                allowed: WINDOW,
                to_send,
                ..Program::default()
            },
        );
        self.settle();
        stream
    }

    fn changes(&mut self, side: usize) -> Vec<Change> {
        std::mem::take(&mut self.nodes[side].changes)
    }

    /// Whether all it said is that the streams wait
    fn only_waits(&mut self, side: usize) -> bool {
        matches!(self.changes(side)[..], [Change::Waiting(_)])
    }

    fn paths(&self) -> [Option<Rank>; 2] {
        [0, 1].map(|side: usize| self.nodes[side].session.path())
    }

    fn numbers(&self) -> [u64; 2] {
        [0, 1].map(|side: usize| self.nodes[side].session.number)
    }

    fn left(&self) -> Vec<String> {
        let mut left = Vec::new();
        for (side, node) in self.nodes.iter().enumerate() {
            for (stream, it) in &node.session.streams {
                let unacked: usize = it.unacked.iter().map(Bytes::len).sum();
                left.push(format!(
                    "side {side} stream {stream}: known {} acked {} next {} unacked {unacked} end \
                     {:?} sent {} acked {}, received {} delivered {} their end {:?}",
                    it.known,
                    it.acked,
                    it.next,
                    it.end,
                    it.end_sent,
                    it.end_acked,
                    it.received,
                    it.delivered,
                    it.their_end
                ));
            }
            for stream in &node.session.resets {
                left.push(format!("side {side} reset {stream}"));
            }
            for (id, channel) in &node.session.channels {
                if channel.queued > 0 && self.wires[id].stalled == [false; 2] {
                    left.push(format!("side {side} {} queued on {id}", channel.queued));
                }
            }
            for stream in node.programs.keys() {
                left.push(format!("side {side} program {stream}"));
            }
        }
        left
    }

    fn nothing_left(&self) {
        assert_eq!(self.left(), Vec::<String>::new());
    }
}

const fn seconds(seconds: u64) -> Duration {
    Duration::from_secs(seconds)
}

const fn millis(millis: u64) -> Duration {
    Duration::from_millis(millis)
}

#[test]
fn both_agree_on_a_session_and_a_stream_runs_through() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(millis(300));
    assert_eq!(pair.numbers(), [1, 1]);
    for side in 0..2 {
        assert_eq!(pair.changes(side), [Change::Up, Change::Over(0)]);
        let stream = pair.open(side, 1_000_000);
        pair.run(seconds(1));
        for node in &mut pair.nodes {
            assert_eq!(std::mem::take(&mut node.complete), [stream]);
        }
    }
    pair.nothing_left();
}

#[test]
fn the_best_path_is_taken_whichever_comes_first() {
    for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1]] {
        let mut pair = Pair::new();
        for path in order {
            pair.connect(path);
            pair.run(millis(700));
        }
        pair.run(millis(300));
        for side in 0..2 {
            assert_eq!(
                pair.changes(side),
                [Change::Up, Change::Over(0)],
                "{order:?}"
            );
        }
    }
}

#[test]
fn without_the_best_path_the_next_one_is_taken_after_a_moment() {
    let mut pair = Pair::new();
    pair.connect(2);
    pair.connect(1);
    pair.run(FIRST_CHOICE - millis(300));
    assert_eq!(pair.paths(), [None, None]);
    pair.run(millis(600));
    assert_eq!(pair.paths(), [Some(1), Some(1)]);
    // ... and the best one once it has worked for a while
    pair.connect(0);
    pair.run(BACK_AFTER - millis(300));
    assert_eq!(pair.paths(), [Some(1), Some(1)]);
    pair.run(millis(800));
    assert_eq!(pair.paths(), [Some(0), Some(0)]);
}

#[test]
fn a_broken_connection_moves_the_streams_at_once_and_loses_nothing() {
    let mut pair = Pair::new();
    let first = pair.connect(0);
    pair.connect(1);
    pair.run(seconds(1));
    let streams = [pair.open(0, 30_000_000), pair.open(1, 30_000_000)];
    pair.run(millis(50));
    pair.cut(first, 0);
    pair.settle();
    assert_eq!(pair.paths(), [Some(1), Some(1)]);
    pair.run(seconds(5));
    for side in 0..2 {
        assert_eq!(
            pair.changes(side),
            [Change::Up, Change::Over(0), Change::Over(1)]
        );
        assert_eq!(pair.nodes[side].complete.len(), streams.len());
    }
    pair.nothing_left();
}

#[test]
fn a_twin_connection_on_the_same_path_takes_over_without_a_change() {
    // What macOS does to the connections a background process dialled itself
    let mut pair = Pair::new();
    let dialled_here = pair.connect(0);
    pair.connect(0);
    pair.connect(2);
    pair.run(seconds(1));
    let stream = pair.open(0, 10_000_000);
    pair.run(millis(20));
    pair.cut(dialled_here, 0);
    pair.run(seconds(3));
    assert_eq!(pair.changes(0), [Change::Up, Change::Over(0)]);
    assert_eq!(pair.nodes[1].complete, [stream]);
}

#[test]
fn a_silent_path_is_left_after_three_seconds_and_taken_again_when_it_works() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.connect(1);
    pair.run(seconds(2));
    let stream = pair.open(0, 50_000_000);
    pair.stall(0, true);
    pair.run(seconds(2) - millis(100));
    assert_eq!(pair.paths(), [Some(0), Some(0)]);
    pair.run(millis(1_500));
    assert_eq!(pair.paths(), [Some(1), Some(1)]);
    pair.run(seconds(1));
    assert_eq!(pair.nodes[1].complete, [stream]);
    pair.stall(0, false);
    pair.run(BACK_AFTER - millis(300));
    assert_eq!(pair.paths(), [Some(1), Some(1)]);
    pair.run(millis(800));
    assert_eq!(pair.paths(), [Some(0), Some(0)]);
    assert_eq!(
        pair.changes(0),
        [
            Change::Up,
            Change::Over(0),
            Change::Over(1),
            Change::Over(0)
        ]
    );
}

#[test]
fn a_path_that_keeps_failing_is_trusted_later_and_later() {
    let mut pair = Pair::new();
    pair.connect(1);
    let mut on_it = pair.connect(0);
    pair.run(seconds(4));
    let mut waits = Vec::new();
    for _ in 0..5 {
        pair.cut(on_it, 0);
        pair.settle();
        on_it = pair.connect(0);
        let since = pair.now;
        while pair.paths()[0] != Some(0) {
            pair.step();
        }
        waits.push((pair.now - since).as_secs_f64().round() as u64);
        pair.run(seconds(1));
    }
    assert_eq!(waits, [5, 10, 20, 40, 80]);
    // After a steady while it is trusted as before
    pair.run(FLAPPING);
    pair.cut(on_it, 0);
    pair.settle();
    pair.connect(0);
    pair.run(BACK_AFTER + millis(600));
    assert_eq!(pair.paths(), [Some(0), Some(0)]);
}

#[test]
fn a_drop_of_every_path_isnt_held_against_the_best_one() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    for _ in 0..4 {
        pair.cut_all();
        pair.run(seconds(5));
        pair.connect(1);
        pair.run(millis(100));
        assert_eq!(pair.paths(), [Some(1), Some(1)]);
        pair.connect(0);
        pair.run(BACK_AFTER + millis(600));
        assert_eq!(pair.paths(), [Some(0), Some(0)]);
    }
}

#[test]
fn when_everything_falls_silent_at_once_the_path_stays() {
    let mut pair = Pair::new();
    for path in 0..3 {
        pair.connect(path);
    }
    pair.run(seconds(2));
    pair.changes(0);
    pair.nodes[1].frozen = true;
    pair.run(seconds(9));
    assert!(pair.only_waits(0));
    pair.nodes[1].frozen = false;
    pair.run(seconds(1));
    assert_eq!(pair.changes(0), [Change::Over(0)]);
}

#[test]
fn a_drop_shorter_than_the_grace_is_only_a_pause() {
    for (cut, longest) in [(true, 19_000), (false, 18_500)] {
        for outage in [500, 4_000, 11_000, longest] {
            let mut pair = Pair::new();
            pair.connect(0);
            pair.connect(1);
            pair.run(seconds(1));
            let streams = [pair.open(0, 40_000_000), pair.open(1, 100)];
            pair.run(millis(30));
            if cut {
                pair.cut_all();
            } else {
                pair.stall(0, true);
                pair.stall(1, true);
            }
            pair.run(millis(outage));
            // A new connection comes first over the lesser path
            pair.connect(1);
            pair.run(seconds(6));
            for node in &pair.nodes {
                assert_eq!(
                    node.complete.len(),
                    streams.len(),
                    "{outage} ms, cut: {cut}"
                );
                assert!(
                    !node
                        .changes
                        .iter()
                        .any(|change| matches!(change, Change::Down(_))),
                    "{:?}",
                    node.changes
                );
            }
            assert_eq!(pair.numbers(), [1, 1]);
            pair.nothing_left();
        }
    }
}

#[test]
fn after_the_grace_both_give_up_and_begin_again() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    pair.open(0, 1_000);
    pair.nodes[0]
        .programs
        .values_mut()
        .for_each(|it| it.to_send = u64::MAX);
    pair.run(millis(100));
    for side in 0..2 {
        pair.changes(side);
    }
    pair.stall(0, true);
    pair.run(GRACE - seconds(2));
    for side in 0..2 {
        assert!(pair.only_waits(side));
    }
    pair.run(seconds(3));
    for side in 0..2 {
        assert_eq!(pair.changes(side), [Change::Down(Why::Silent)]);
        assert!(pair.nodes[side].programs.is_empty());
    }
    assert!(pair.wires.is_empty(), "nobody keeps a dead connection");
    pair.connect(0);
    pair.run(seconds(1));
    assert_eq!(pair.numbers(), [2, 2]);
    let stream = pair.open(1, 5_000);
    pair.run(seconds(1));
    assert_eq!(pair.nodes[0].complete, [stream]);
}

/// One side gives up, the other doesn't yet, and they meet again just then
#[test]
fn a_session_only_one_side_gave_up_ends_on_the_other_too() {
    for gives_up in 0..2 {
        let mut pair = Pair::new();
        pair.connect(0);
        pair.run(seconds(1));
        pair.open(0, 1_000);
        pair.nodes[0]
            .programs
            .values_mut()
            .for_each(|it| it.to_send = u64::MAX);
        pair.run(millis(100));
        pair.cut_all();
        // The other one heard something a little later
        pair.nodes[1 - gives_up].session.alive += millis(1_500);
        while pair.nodes[gives_up].session.is_live() {
            pair.step();
        }
        assert!(pair.nodes[1 - gives_up].session.is_live());
        pair.connect(1);
        pair.connect(0);
        pair.run(seconds(1));
        assert_eq!(pair.numbers(), [2, 2], "side {gives_up} gave up");
        assert!(
            pair.changes(1 - gives_up)
                .contains(&Change::Down(Why::GivenUp))
        );
        for node in &pair.nodes {
            assert!(node.session.is_live());
            assert!(node.programs.is_empty(), "no stream outlives its session");
        }
        let stream = pair.open(gives_up, 5_000);
        pair.run(seconds(1));
        assert_eq!(pair.nodes[1 - gives_up].complete, [stream]);
    }
}

#[test]
fn what_is_under_way_from_an_earlier_session_is_ignored() {
    let mut pair = Pair::new();
    let slow = pair.connect(1);
    pair.connect(0);
    pair.run(seconds(1));
    let old = pair.open(0, 10);
    pair.run(seconds(1));
    // A new session begins over one connection; over the other the old one still speaks
    let node = &mut pair.nodes[1].session;
    node.received(slow, Frame::Session(2), pair.now);
    assert_eq!(node.number, 2);
    let before = node.take().len();
    assert!(before > 0);
    let other = 2;
    for frame in [
        Frame::Open {
            stream: old + 2,
            kind: StreamKind::Zenoh,
        },
        Frame::Data {
            stream: old + 2,
            offset: 0,
            bytes: Bytes::from_static(b"old"),
        },
        Frame::Reset(old),
    ] {
        node.received(other, frame, pair.now);
    }
    assert_eq!(node.take(), []);
    // An offer older than the session it is in changes nothing
    node.received(slow, Frame::Session(1), pair.now);
    assert_eq!(node.take(), [Do::Send(slow, Frame::GivenUp(1))]);
    assert!(node.is_live());
}

#[test]
fn a_stopped_exo_isnt_waited_for() {
    let mut pair = Pair::new();
    let id = pair.connect(0);
    pair.run(seconds(1));
    let now = pair.now;
    let session = &mut pair.nodes[0].session;
    session.take();
    // Turned away while a connection is open: not a stopped exo
    session.turned_away(now);
    session.turned_away(now + seconds(5));
    assert!(session.is_live());
    session.closed(id, Closed::HungUp, now + seconds(5));
    session.turned_away(now + seconds(5));
    session.turned_away(now + seconds(5) + millis(100));
    assert!(session.is_live(), "several addresses at the same moment");
    session.turned_away(now + seconds(6));
    assert!(!session.is_live());
    assert_eq!(
        session.take().last(),
        Some(&Do::Tell(Change::Down(Why::Stopped)))
    );
}

#[test]
fn only_what_has_settled_is_told() {
    // An exo that stops closes one connection after the other
    let mut pair = Pair::new();
    for path in 0..3 {
        pair.connect(path);
    }
    pair.run(seconds(1));
    assert_eq!(pair.changes(1), [Change::Up, Change::Over(0)]);
    pair.kill(0);
    let now = pair.now;
    pair.nodes[1].session.turned_away(now);
    pair.run(millis(900));
    let now = pair.now;
    pair.nodes[1].session.turned_away(now);
    pair.settle();
    assert_eq!(pair.changes(1), [Change::Down(Why::Stopped)]);
}

#[test]
fn an_exo_that_is_back_before_it_is_missed_is_another_one() {
    let mut pair = Pair::new();
    let id = pair.connect(0);
    pair.run(seconds(1));
    let now = pair.now;
    let session = &mut pair.nodes[1].session;
    session.replaced(now);
    assert!(session.is_live(), "the one it is connected to is there");
    session.closed(id, Closed::Broke, now);
    session.take();
    session.tick(now);
    assert_eq!(session.take(), [Do::Tell(Change::Down(Why::Replaced))]);
    // Its machine was reset: its connections are still open here
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    pair.stall(0, true);
    pair.nodes[0].frozen = true;
    let now = pair.now;
    pair.nodes[1].session.replaced(now);
    while pair.nodes[1].session.is_live() {
        pair.step();
    }
    assert!(pair.now - now < seconds(4), "{:?}", pair.now - now);
}

/// A process that is killed closes all its connections. Where this node can't make calls (macOS
/// lets a background process make none to its local network) nobody turns it away.
#[test]
fn an_exo_that_hung_up_on_everything_has_stopped() {
    let hang_up = |others_first: bool| {
        let mut pair = Pair::new();
        let lines = [pair.connect(0), pair.connect(1), pair.connect(1)];
        pair.run(seconds(1));
        let since = pair.now;
        if others_first {
            // This node lost one just before: that is a network failing
            pair.cut(lines[0], 1);
            pair.run(seconds(1));
        }
        pair.kill(0);
        while pair.nodes[1].session.is_live() {
            pair.step();
        }
        (pair.now - since).as_secs()
    };
    assert_eq!(hang_up(false), HUNG_UP_FOR.as_secs());
    assert!(hang_up(true) >= GRACE.as_secs());
    // A path that had failed before doesn't matter: its connection is still open here, and may
    // not even count as silent yet
    for silent_for in [millis(1_300), SILENT + seconds(1)] {
        for turned_away in [false, true] {
            let mut pair = Pair::new();
            pair.connect(0);
            pair.connect(2);
            pair.run(seconds(1));
            pair.stall(2, true);
            pair.run(silent_for);
            pair.kill(0);
            let since = pair.now;
            while pair.nodes[1].session.is_live() {
                pair.run(millis(100));
                if turned_away {
                    let now = pair.now;
                    pair.nodes[1].session.turned_away(now);
                    pair.settle();
                }
            }
            let took = pair.now - since;
            let most = if turned_away { seconds(3) } else { seconds(6) };
            assert!(took < most, "{silent_for:?} {turned_away}: {took:?}");
        }
    }
    // Every network fails just as a connection is replaced by a new one: nobody has stopped
    let mut pair = Pair::new();
    let old = pair.connect(1);
    pair.run(seconds(1));
    pair.connect(1);
    pair.connect(0);
    pair.run(millis(700));
    pair.close(old, 0, Closed::Dropped);
    pair.stall(0, true);
    pair.stall(1, true);
    pair.run(seconds(15));
    assert!(pair.nodes[1].session.is_live());
    // One that is there calls again before that
    let mut pair = Pair::new();
    let line = pair.connect(0);
    pair.run(seconds(1));
    pair.close(line, 1, Closed::HungUp);
    pair.settle();
    pair.run(HUNG_UP_FOR - millis(500));
    pair.connect(0);
    pair.run(HUNG_UP_FOR);
    assert_eq!(pair.numbers(), [1, 1]);
}

/// What this side sends doesn't arrive, and it goes on hearing the other one
#[test]
fn a_path_that_works_one_way_only_is_left_too() {
    let mut pair = Pair::new();
    let one_way = pair.connect(0);
    pair.connect(1);
    pair.run(seconds(2));
    let streams = [pair.open(0, 40_000_000), pair.open(1, 1_000)];
    pair.wires.get_mut(&one_way).expect("it").stalled = [true, false];
    let since = pair.now;
    while pair.paths()[1] != Some(1) {
        pair.step();
    }
    assert!(pair.now - since < seconds(4), "it hears nothing");
    while pair.paths()[0] != Some(1) {
        pair.step();
    }
    let took = pair.now - since;
    assert!(took < UNANSWERED + millis(600), "{took:?}");
    pair.run(seconds(2));
    for node in &mut pair.nodes {
        node.complete.sort_unstable();
        assert_eq!(node.complete, streams);
        let downs = |change: &Change| matches!(change, Change::Down(_) | Change::Waiting(_));
        assert!(!node.changes.iter().any(downs), "{:?}", node.changes);
    }
}

/// New connections come about, and nothing bigger than a packet gets through on them (a VPN that
/// loses what doesn't fit, say). With another path that is no harm; without one the link must not
/// go on looking as if it worked.
#[test]
fn a_path_for_small_packets_only_is_none() {
    let mut pair = Pair::new();
    pair.only_small = vec![0];
    pair.connect(0);
    pair.connect(1);
    pair.run(seconds(2));
    let stream = pair.open(0, 10_000_000);
    pair.run(UNANSWERED + seconds(2));
    assert_eq!(pair.nodes[1].complete, [stream]);

    let mut pair = Pair::new();
    pair.only_small = vec![0];
    pair.connect(0);
    pair.run(seconds(2));
    let stream = pair.open(0, 10_000_000);
    let since = pair.now;
    while pair.nodes[0].programs.contains_key(&stream) {
        pair.step();
        let session = &pair.nodes[0].session;
        if !pair.wires.keys().any(|&id| session.works(id, pair.now)) {
            pair.connect(0);
        }
        assert!(pair.now - since < GRACE * 2 + seconds(8), "it goes on");
    }
}

/// The two can't talk any more, though what the leading side says still arrives: both give up, and
/// the other one isn't told of a new session that its answer would never reach
#[test]
fn nobody_is_in_a_session_alone() {
    let mut pair = Pair::new();
    let one_way = pair.connect(0);
    pair.run(millis(2_600));
    // The last that arrives is no answer to anything
    pair.open(1, 1_000);
    pair.step();
    pair.wires.get_mut(&one_way).expect("it").stalled = [false, true];
    pair.run(GRACE + seconds(10));
    for side in 0..2 {
        assert!(!pair.nodes[side].session.is_live(), "side {side}");
        let ups = |change: &&Change| matches!(change, Change::Up);
        assert_eq!(pair.changes(side).iter().filter(ups).count(), 1);
    }
}

/// One side is certain that the other has stopped, and is wrong: the connections had only been
/// silent for a moment, and carry again
#[test]
fn a_session_that_one_side_ended_ends_on_the_other_over_what_is_left() {
    for wrong in 0..2 {
        let mut pair = Pair::new();
        pair.connect(0);
        pair.connect(1);
        pair.run(seconds(2));
        pair.open(0, 1_000);
        pair.stall(0, true);
        pair.stall(1, true);
        pair.run(seconds(4));
        let now = pair.now;
        let session = &mut pair.nodes[wrong].session;
        session.turned_away(now);
        session.turned_away(now + TURNED_AWAY_FOR);
        assert!(!session.is_live());
        pair.settle();
        pair.run(seconds(1));
        assert!(pair.nodes[1 - wrong].session.is_live());
        pair.stall(0, false);
        pair.stall(1, false);
        pair.run(seconds(1));
        assert_eq!(pair.numbers(), [2, 2], "side {wrong} was wrong");
        for side in 0..2 {
            assert!(pair.nodes[side].session.is_live());
            let stream = pair.open(side, 5_000);
            pair.run(seconds(1));
            assert_eq!(pair.nodes[1 - side].complete.last(), Some(&stream));
        }
        pair.nothing_left();
    }
}

#[test]
fn a_refusal_long_ago_doesnt_count() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    for _ in 0..3 {
        pair.stall(0, true);
        pair.run(seconds(5));
        let now = pair.now;
        pair.nodes[0].session.turned_away(now);
        pair.settle();
        pair.stall(0, false);
        pair.run(seconds(5));
    }
    assert_eq!(pair.numbers(), [1, 1]);
}

/// One exo is frozen for so long that the other forgets it, and wakes where it was: in a session,
/// with streams, whose numbers mustn't come again
#[test]
fn an_exo_that_wakes_long_after_it_was_forgotten_begins_anew() {
    for frozen in 0..2 {
        let mut pair = Pair::new();
        pair.connect(0);
        pair.run(seconds(2));
        for side in 0..2 {
            let stream = pair.open(side, 1_000);
            pair.nodes[side]
                .programs
                .get_mut(&stream)
                .expect("it")
                .to_send = u64::MAX;
        }
        pair.run(millis(100));
        pair.nodes[frozen].frozen = true;
        pair.run(seconds(80));
        pair.forget(1 - frozen);
        pair.nodes[frozen].frozen = false;
        pair.run(millis(30));
        pair.connect(0);
        pair.run(seconds(2));
        assert_eq!(pair.numbers()[0], pair.numbers()[1], "side {frozen} woke");
        for side in 0..2 {
            assert!(pair.nodes[side].session.is_live());
            let stream = pair.open(side, 50_000);
            pair.run(seconds(1));
            assert_eq!(pair.nodes[1 - side].complete.last(), Some(&stream));
        }
        pair.nothing_left();
    }
}

#[test]
fn a_stream_that_was_dropped_isnt_opened_by_what_was_under_way() {
    let mut pair = Pair::new();
    let slow = pair.connect(1);
    let fast = pair.connect(0);
    pair.run(seconds(1));
    let session = &mut pair.nodes[1].session;
    session.take();
    session.received(fast, Frame::Reset(41), pair.now);
    let kind = StreamKind::Api;
    session.received(slow, Frame::Open { stream: 41, kind }, pair.now);
    let gone = |id| Do::Send(id, Frame::Gone(41));
    assert_eq!(session.take(), [gone(fast), gone(slow)]);
}

#[test]
fn what_zenoh_has_to_say_goes_first() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    let session = &mut pair.nodes[0].session;
    let big = session.open(StreamKind::Api).expect("a session");
    let zenoh = session.open(StreamKind::Zenoh).expect("a session");
    let piece = Bytes::from(vec![0; MAX_DATA]);
    for _ in 0..20 {
        session.send(big, piece.clone());
    }
    session.take();
    for _ in 0..100 {
        session.send(zenoh, Bytes::from_static(b"event"));
    }
    session.wrote(1, QUEUE);
    let streams: Vec<StreamId> = session
        .take()
        .into_iter()
        .filter_map(|todo| match todo {
            Do::Send(_, Frame::Data { stream, .. }) => Some(stream),
            _ => None,
        })
        .collect();
    assert!(streams.len() > 100, "{}", streams.len());
    assert!(streams[..100].iter().all(|&stream| stream == zenoh));
}

/// The ticks come late because the machine is busy, and nobody is there any more
#[test]
fn a_slow_process_counts_the_silence_all_the_same() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    let since = pair.now;
    let session = &mut pair.nodes[0].session;
    let mut now = since;
    while session.is_live() {
        now += millis(1_200);
        session.tick(now);
    }
    assert!(now - since < GRACE + seconds(3), "{:?}", now - since);
}

#[test]
fn time_this_process_didnt_run_isnt_the_others_silence() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.connect(1);
    pair.run(seconds(2));
    let stream = pair.open(1, 1_000_000);
    pair.nodes[1].frozen = true;
    pair.run(seconds(15));
    // It wakes: its own clock says that nothing was heard for 15 s
    pair.changes(1);
    pair.nodes[1].frozen = false;
    pair.run(seconds(2));
    assert_eq!(pair.changes(1), []);
    assert_eq!(pair.nodes[0].complete, [stream]);
    assert_eq!(pair.numbers(), [1, 1]);
}

#[test]
fn an_exo_frozen_for_longer_than_the_grace_starts_again() {
    for frozen in 0..2 {
        let mut pair = Pair::new();
        pair.connect(0);
        pair.run(seconds(2));
        pair.open(0, 10);
        pair.nodes[frozen].frozen = true;
        pair.run(GRACE + seconds(5));
        assert_eq!(
            pair.nodes[1 - frozen].changes.last(),
            Some(&Change::Down(Why::Silent))
        );
        pair.nodes[frozen].frozen = false;
        pair.run(millis(500));
        pair.connect(0);
        pair.run(seconds(1));
        assert_eq!(pair.numbers(), [2, 2]);
        assert!(pair.nodes.iter().all(|node| node.session.is_live()));
    }
}

#[test]
fn a_dropped_stream_is_dropped_on_the_other_side_though_the_word_is_lost() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.connect(1);
    pair.run(seconds(1));
    let stream = pair.open(0, 100);
    pair.nodes[0].programs.get_mut(&stream).expect("it").to_send = u64::MAX;
    pair.run(millis(100));
    pair.stall(0, true);
    pair.nodes[0].session.abandon(stream);
    pair.settle();
    assert!(pair.nodes[1].programs.contains_key(&stream));
    pair.run(seconds(4));
    pair.nothing_left();
}

#[test]
fn a_stream_ends_on_both_sides_though_the_last_word_is_lost() {
    // Each side sends over a connection of its own, and one of them breaks as a stream ends
    let mut pair = Pair::new();
    pair.connect(0);
    let second = pair.connect(0);
    pair.run(seconds(1));
    pair.nodes[1].session.carry_on(second, 0, pair.now);
    let stream = pair.open(0, 100);
    pair.nodes[0].programs.get_mut(&stream).expect("it").to_send = u64::MAX;
    pair.run(millis(100));
    // Side 1 has sent all it had. Now side 0 ends, too, and nothing side 1 says arrives.
    pair.wires.get_mut(&second).expect("it").stalled = [true; 2];
    let program = pair.nodes[0].programs.get_mut(&stream).expect("it");
    program.to_send = program.sent;
    while pair.nodes[1].programs.contains_key(&stream) {
        pair.step();
    }
    assert!(pair.nodes[0].programs.contains_key(&stream));
    pair.cut(second, 0);
    pair.cut(second, 1);
    pair.run(seconds(1));
    pair.nothing_left();
}

/// Nothing that keeps to the rules says such things. The stream is dropped on both sides, and only
/// that.
#[test]
fn a_stream_with_a_gap_or_too_much_is_given_up() {
    let mut pair = Pair::new();
    let id = pair.connect(0);
    pair.run(seconds(1));
    let last = pair.open(0, 10);
    pair.run(millis(100));
    let session = &mut pair.nodes[1].session;
    session.take();
    let data = |stream, offset| Frame::Data {
        stream,
        offset,
        bytes: Bytes::from_static(b"hello"),
    };
    let mut stream = last;
    for wrong in [
        |stream| [(stream, 5)].to_vec(),
        |stream| [(stream, u64::MAX - 2)].to_vec(),
        |stream| [(stream, 0), (stream, WINDOW as u64)].to_vec(),
    ] {
        stream += 2;
        let kind = StreamKind::Api;
        session.received(id, Frame::Open { stream, kind }, pair.now);
        for (stream, offset) in wrong(stream) {
            session.received(id, data(stream, offset), pair.now);
        }
        let todo = session.take();
        assert!(todo.contains(&Do::Drop(stream)), "{todo:?}");
        assert!(todo.contains(&Do::Send(id, Frame::Reset(stream))));
        assert!(!todo.contains(&Do::Close(id)));
    }
    assert!(session.is_live() && session.streams.is_empty());
}

#[test]
fn a_stream_never_has_more_under_way_than_the_window() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    let stream = pair.open(0, 3 * WINDOW as u64);
    pair.stall(0, true);
    pair.run(seconds(10));
    let node = &pair.nodes[0];
    let unacked: usize = node.session.streams[&stream]
        .unacked
        .iter()
        .map(Bytes::len)
        .sum();
    assert_eq!(unacked, WINDOW);
    let queued = node.session.channels.values().next().expect("one").queued;
    assert!(queued < QUEUE + MAX_DATA + 64, "{queued}");
    pair.stall(0, false);
    pair.run(seconds(20));
    assert_eq!(pair.nodes[1].complete, [stream]);
}

#[test]
fn no_stream_waits_for_a_big_one_to_end() {
    let mut pair = Pair::new();
    pair.connect(0);
    pair.run(seconds(1));
    let big = pair.open(0, 30_000_000);
    pair.step();
    let small = pair.open(0, 100);
    while pair.nodes[1].complete.is_empty() {
        pair.step();
    }
    assert_eq!(pair.nodes[1].complete, [small], "before {big}");
}

/// Connections break, stall, and come back in any order, on both sides or on one, while streams
/// of every size run in both directions
#[test]
fn whatever_happens_to_the_connections_nothing_is_lost_or_repeated() {
    let seeds = std::env::var("EXO_LINK_SEEDS")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(150);
    for seed in 1..=seeds {
        storm(seed, false);
        storm(seed, true);
    }
}

/// `long`: drops may last longer than the grace
fn storm(seed: u64, long: bool) {
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut pair = Pair::new();
    pair.order = Some(Random(random.next() | 1));
    let mut opened = 0;
    let mut outage_ends = pair.now;
    let end = pair.now + seconds(120);
    // While there is an outage no connection works or can be made
    let mut quiet_from = pair.now;
    while pair.now < end {
        pair.step();
        let outage = pair.now < outage_ends;
        if !outage && pair.wires.len() < 5 && random.one_in(60) {
            pair.connect(random.below(3) as usize);
        }
        if random.one_in(150) {
            let ids: Vec<_> = pair.wires.keys().copied().collect();
            if !ids.is_empty() {
                let id = ids[random.below(ids.len() as u64) as usize];
                let side = random.below(2) as usize;
                let wire = pair.wires.get_mut(&id).expect("it");
                match random.below(4) {
                    0 => pair.cut(id, side),
                    1 => wire.stalled = [true; 2],
                    2 => wire.stalled[side] = true,
                    _ => {
                        if !outage {
                            wire.stalled = [false; 2];
                        }
                    }
                }
                pair.settle();
            }
        }
        if long {
            // One side alone is certain that the other has stopped, and is wrong
            if random.one_in(300) {
                let now = pair.now;
                let session = &mut pair.nodes[random.below(2) as usize].session;
                session.turned_away(now);
                session.turned_away(now + TURNED_AWAY_FOR);
                pair.settle();
            }
            // One is frozen for 10 s or so
            let side = random.below(2) as usize;
            if random.one_in(if pair.nodes[side].frozen { 500 } else { 4_000 }) {
                pair.nodes[side].frozen = !pair.nodes[side].frozen;
            }
            for side in 0..2 {
                let node = &pair.nodes[side];
                if !node.session.is_live() && !node.frozen && random.one_in(2_000) {
                    pair.forget(side);
                    pair.settle();
                }
            }
        }
        // An outage, and never two so close that they are one longer than the grace
        if !outage && pair.now > quiet_from && random.one_in(1_500) {
            let most = if long { 45_000 } else { 15_000 };
            outage_ends = pair.now + millis(random.below(most));
            quiet_from = outage_ends + seconds(6);
            if random.one_in(2) {
                for wire in pair.wires.values_mut() {
                    wire.stalled = [true; 2];
                }
            } else {
                pair.cut_all();
            }
        }
        if !outage && pair.now < quiet_from {
            // After one there is a connection again
            if !pair.wires.values().any(|wire| wire.stalled == [false; 2]) {
                pair.connect(random.below(3) as usize);
            }
        }
        if !long && !outage && !pair.wires.values().any(|wire| wire.stalled == [false; 2]) {
            pair.connect(random.below(3) as usize);
        }
        let side = random.below(2) as usize;
        if pair.nodes[side].session.is_live() && random.one_in(40) {
            let size = 1 << random.below(22);
            pair.open(side, random.below(size));
            opened += 1;
        }
        if random.one_in(400)
            && let Some(&stream) = pair.nodes[side].programs.keys().next()
        {
            pair.nodes[side].session.abandon(stream);
            pair.settle();
        }
    }
    // (Nobody opens one while the two aren't linked)
    assert!(long || opened > 50, "seed {seed}: {opened}");
    // Calm again: everything under way comes to its end
    for id in pair.wires.keys().copied().collect::<Vec<_>>() {
        if pair.wires[&id].stalled != [false; 2] {
            pair.cut(id, 0);
            pair.cut(id, 1);
        }
    }
    for node in &mut pair.nodes {
        node.frozen = false;
    }
    pair.settle();
    pair.connect(0);
    pair.run(seconds(30));
    assert_eq!(pair.left(), Vec::<String>::new(), "seed {seed} {long}");
    assert_eq!(pair.numbers()[0], pair.numbers()[1], "seed {seed}");
    // However often it failed before
    while pair.paths() != [Some(0), Some(0)] {
        pair.step();
        assert!(
            pair.now < end + seconds(31) + BACK_AFTER_AT_MOST,
            "seed {seed}"
        );
    }
    if !long {
        for node in &pair.nodes {
            let downs = node
                .changes
                .iter()
                .filter(|change| matches!(change, Change::Down(_)))
                .count();
            assert_eq!(downs, 0, "seed {seed}: {:?}", node.changes);
        }
    }
}
