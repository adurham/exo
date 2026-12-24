"""Loads and unloads the two models of a cluster as requests ask for them (adurham fork).

The rules are in `_judge` (may this request run now, wait, or go elsewhere?) and `_wanted` (what
should be loaded next?). Both only look: at the requests there are, at what the cluster runs, and
at the clock. So they are asked again after every change, and whatever was interrupted, by a
restart too, ends up where the rules say it should.

One transition runs at a time. Which one, and that its model takes no more requests, is decided
in one go with the change that led to it, with nothing awaited in between; so no request is sent
to an instance that is about to go. A request in flight is never cut off: a model is unloaded once
the last one has ended.

The home model can have two forms: split over several nodes, which is its state of rest, and whole
on one, for as long as the others aren't there (a game has one, or a cable is out). It is loaded
split whenever that is possible at that moment. Once it runs whole it is made split again only
when nobody uses it, because that loses its cached prompts. A game doesn't ask first: a request
it takes the instance from starts again if its client has nothing of the answer yet (`again`).
"""

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, final

import anyio
from anyio.abc import TaskGroup
from loguru import logger

from exo.api.residency.cluster import (
    CannotPlaceError,
    Cluster,
    Launch,
    LaunchError,
    LinkNow,
)
from exo.api.residency.journal import Journal
from exo.api.residency.requests import (
    POLICY,
    Conversations,
    Lease,
    Refusal,
    RefusalReason,
    RefusedError,
)
from exo.metrics.metrics import ResidencyNumbers
from exo.shared.residency_config import ManagedModel, ResidencyConfig, Role
from exo.shared.types.common import DeploymentId, NodeId
from exo.shared.types.worker.instances import InstanceId

_POLL: Final = 0.25
_TICK: Final = 1.0
# How often, within how many seconds, a device may go out of reach before it isn't waited for any
# more, and a link leave its first path before that is worth an alert
_AWAY_OFTEN: Final = (3, 600.0)
_LINK_LEAVES_OFTEN: Final = (6, 3600.0)
# Free memory has to stay above what a model needs for this long: a report can be a moment old
_MEMORY_STEADY: Final = 1.0
# A client that gives up waiting and asks again within this time goes on waiting
_ASKS_AGAIN_WITHIN: Final = 10.0
# How long what an operator asks for may take to begin: exo may have just started, or something
# broken off
_BY_HAND_WITHIN: Final = 30.0
# The nodes check their links to each other every 10 s: after a start or a cut the wanted one is
# known within this time
_LINK_WAIT: Final = 45.0
_REST: Final = 5.0
# How often it is checked that a guest somebody waits for could still be placed
_LOOK_AGAIN: Final = 5.0
_APPEARS_WITHIN: Final = 5.0
# A request is held through a wait for the next try that is this short; a longer one is better
# spent elsewhere
_WORTH_HOLDING: Final = 15.0
# A request that waited as long as one may is tried again by its client at once, maybe in a form
# that shows no sign of life while it waits (Hermes: without a stream, for its error's sake). For
# this long new ones are told at once
_SPENT: Final = 60.0
# An instance that served and is gone, with all its devices still there, has crashed. (Its
# devices' departure can reach the state a moment after its own)
_CRASH_KNOWN_AFTER: Final = 3.0
# From this many crashes within the window on, the next load waits, longer each time
_CRASH_LOOP: Final = 3
_CRASH_WINDOW: Final = 1800.0

Kind = Literal["load", "replica", "clean"]
Phase = Literal["draining", "unloading", "loading", "cleaning"]
Form = Literal["split", "whole"]


class LoadFailedError(Exception):
    """The model didn't come up. Clients are shown the message: what went wrong, without the
    runner's traceback."""

    def __init__(self, why: str, *, worth_another: bool = True) -> None:
        super().__init__(" ".join(why.split("\nTraceback", 1)[0].split())[:300])
        # Whether the same load could go better at once
        self.worth_another = worth_another


class _GivenUpError(Exception):
    """Nobody wants this transition any more"""


def _often(times: list[float], now: float, limit: tuple[int, float]) -> bool:
    """Whether something has happened so many times within so many seconds. Forgets what was
    before that."""
    count, within = limit
    times[:] = [at for at in times if now - at <= within]
    return len(times) >= count


@final
@dataclass(eq=False)
class Transition:
    kind: Kind
    to: Role
    reason: str
    since: float
    # What an operator asked for: goes ahead with nobody waiting, and isn't counted as a swap
    by_hand: bool = False
    phase: Phase = "draining"
    load_started: float | None = None
    # Its first attempt is what the cluster has already: an instance that isn't ready
    mend: bool = False
    # The home model, which serves, is loaded again in its other form
    reform: bool = False
    outcome: str = ""
    done: anyio.Event = field(default_factory=anyio.Event)


@final
@dataclass(eq=False)
class _Served:
    """An instance that has served requests, to notice when it goes down by itself"""

    role: Role
    nodes: frozenset[NodeId]
    since: float
    gone_from: float | None = None
    why: str = "its process ended"


@final
class ResidencyController:
    def __init__(
        self,
        config: ResidencyConfig,
        cluster: Cluster,
        journal: Journal,
        *,
        clock: Callable[[], float] = anyio.current_time,
        # Requests in flight per instance as the API's client sees them
        in_flight: Callable[[], Mapping[InstanceId, int]] = dict,
    ) -> None:
        self.config = config
        self.journal = journal
        self._cluster = cluster
        self._now = clock
        self._in_flight = in_flight
        self._leases: set[Lease] = set()
        self._conversations = Conversations()
        self._change = anyio.Event()
        self._work = anyio.Event()
        self.started = False
        self.paused = False
        # exo is about to stop on this node
        self.leaving = False
        self._tasks: TaskGroup | None = None
        self.transition: Transition | None = None
        # Models that take no new requests: one is about to be unloaded
        self._closed: set[Role] = set()
        # Instances that go while others of their model stay
        self._going: set[InstanceId] = set()
        self._asked_by_hand: Role | None = None
        # When a primary request of the model last ended
        self._last_use: dict[Role, float] = {}
        # The run of refusals of the home model
        self._refused_from: float | None = None
        self._refused_last: float = 0.0
        # The run of requests that wait for the guest
        self._guest_wanted_from: float | None = None
        self._guest_wanted_last: float = 0.0
        # When the home model last came up
        self._home_up_from = 0.0
        self._swaps: deque[float] = deque()
        self._frozen_until = 0.0
        self._failures: dict[Role, int] = {"home": 0, "guest": 0}
        self._retry_at: dict[Role, float] = {"home": 0.0, "guest": 0.0}
        self._last_failure: dict[Role, str] = {}
        # Until when no new request is held: one just waited in vain
        self._spent_until: dict[Role, float] = {"home": 0.0, "guest": 0.0}
        self._served: dict[DeploymentId, _Served] = {}
        # Those told to stop
        self._stopped: set[DeploymentId] = set()
        self._crashes: dict[Role, deque[float]] = {"home": deque(), "guest": deque()}
        # Since when a load lacks a device it needs
        self._short_from: float | None = None
        # A node with a runner that can't be stopped can't hold another model
        self._stuck: dict[NodeId, frozenset[str]] = {}
        # Since when a node with no model of ours hasn't had this much memory free
        self._crowded: dict[float, dict[NodeId, float]] = {}
        self._full_from: float | None = None
        self._replica_retry_at = 0.0
        # Since when a device of an instance can't be reached, and when that began before
        self._away_from: dict[DeploymentId, float] = {}
        self._away_before: dict[DeploymentId, list[float]] = {}
        # The devices this one is linked to, and those it was, whose exo has stopped; since when
        # each link hasn't run over its first path, and when that began before; and those an
        # alert has said that of
        self._linked: set[NodeId] = set()
        self._exo_stopped: set[NodeId] = set()
        self._off_first_from: dict[NodeId, float] = {}
        self._off_first_before: dict[NodeId, list[float]] = {}
        self._off_first_told: set[NodeId] = set()
        # Nothing new before this: a transition just broke off for a reason nobody foresaw
        self._rest_until = 0.0
        # Why the guest can't be placed at all now, as last looked up
        self._guest_problem: str | None = None
        self._looked_at = 0.0
        # The same for the home model split over several nodes, and since when it has been so
        self._split_problem: str | None = "not looked at yet"
        self._split_looked_at = 0.0
        self._split_ok_from: float | None = None
        self._split_bad_from: float | None = None
        # Two can look at the same time. The last one that began and has an answer counts
        self._looks = 0
        self._last_look: dict[Role, int] = {"home": 0, "guest": 0}
        # Those that didn't come up or didn't last, in a row, and when the next one may be tried
        self._split_failures = 0
        self._split_retry_at = 0.0
        # The last one tried didn't come up, and nothing was in its way
        self._split_is_broken = False
        self._form_by_hand: Form | None = None
        # Since when the home model has been whole though the nodes for more are there
        self._whole_from: float | None = None
        # When a word of an answer last came from the home model
        self._home_heard_at = 0.0
        # When each deployment's runners last reported anything
        self._heard: dict[DeploymentId, float] = {}
        self.beat_at = self._now()
        self.refusals: dict[tuple[Role, RefusalReason], int] = {}
        # Requests that started again on another instance
        self.started_again = 0

    # --- requests --------------------------------------------------------------------------

    def enter(
        self,
        role: Role,
        *,
        primary: bool,
        conversation: str | None,
        can_wait: bool = True,
    ) -> Lease:
        lease = Lease(role, primary, self._now(), conversation, self._left, can_wait)
        self._leases.add(lease)
        return lease

    def _left(self, lease: Lease) -> None:
        self._leases.discard(lease)
        if lease.primary and (lease.admitted_at is not None or lease.held):
            self._last_use[lease.role] = self._now()
        self.changed()

    def hears(self, lease: Lease) -> None:
        """A word of the request's answer has come. All nodes of its model had to work for it,
        and the links between them."""
        if lease.role == "home":
            self._home_heard_at = self._now()

    async def ask(self, lease: Lease) -> bool:
        """Whether the request can go to its model now; False if it has to wait (`wait`). Raises
        RefusedError if it should go elsewhere."""
        if lease.role == "guest" and lease.primary and not self._usable("guest"):
            await self._look_at_guest()
        return self._ask(lease)

    def _ask(self, lease: Lease) -> bool:
        """With nothing awaited between the answer and the count of requests it is part of"""
        verdict = self._judge(lease)
        if verdict is False and not lease.can_wait:
            # Not a reason to load anything either: it would be gone before that is done
            verdict = Refusal(
                "not_loaded", "it isn't loaded, and this kind of request can't wait."
            )
        if isinstance(verdict, Refusal):
            count = self.refusals.get((lease.role, verdict.reason), 0)
            self.refusals[lease.role, verdict.reason] = count + 1
            raise RefusedError(verdict)
        if verdict:
            lease.admitted_at = self._now()
            if lease.role == "home" and lease.primary:
                self._refused_from = None
            self._note_load()
        elif not lease.held:
            lease.held = True
            self._consider()
        return verdict

    async def wait(self, lease: Lease) -> None:
        """Until the request can go to its model. Raises RefusedError if it no longer will."""
        while not self._ask(lease):
            now = self._now()
            until = self._held_until(lease)
            if now >= until:
                self._spent_until[lease.role] = now + _SPENT
                raise RefusedError(
                    Refusal(
                        "hold_timeout",
                        f"it didn't get its turn within {now - lease.since:.0f} s.",
                    )
                )
            with anyio.move_on_after(min(until - now, _TICK)):
                await self._change.wait()

    async def again(self, lease: Lease) -> None:
        """The request's instance went away under it, and its client has nothing of the answer
        yet: from here on it waits for its model once more (`wait`). That its instance is gone
        can take a moment to show; until then it would be sent there again."""
        lost, lease.instance_id = lease.instance_id, None
        lease.admitted_at, lease.held = None, True
        self.started_again += 1
        self.changed()
        since = self._now()
        while self._now() - since < _CRASH_KNOWN_AFTER and any(
            it.instance is not None and it.instance.instance_id == lost
            for it in self._usable(lease.role)
        ):
            await anyio.sleep(_POLL)

    def _held_until(self, lease: Lease) -> float:
        timers = self.config.timers
        until = lease.since + timers.hold_total_s
        moving = self.transition
        if moving is not None and moving.to == lease.role and moving.load_started:
            until = min(
                until, max(moving.load_started, lease.since) + timers.hold_load_s
            )
        return until

    def _judge(self, lease: Lease) -> bool | Refusal:
        role, now = lease.role, self._now()
        if self.leaving:
            return Refusal("device_away", "exo is stopping on this device.")
        if role not in self._closed and self._usable(role):
            return True
        if not lease.primary:
            return Refusal(
                "not_loaded", "it isn't loaded, and this request doesn't load it."
            )
        if self.paused:
            return Refusal("paused", "loading models is paused.")
        if self.started and not self._cluster.in_charge():
            return Refusal(
                "not_loaded", "it isn't loaded, and another device decides that."
            )
        if now < self._spent_until[role] and not lease.held:
            return Refusal(
                "hold_timeout", "another request just waited for it in vain."
            )
        return self._judge_guest(now) if role == "guest" else self._judge_home(now)

    def _judge_guest(self, now: float) -> bool | Refusal:
        moving = self.transition
        if moving is not None and moving.kind == "load" and moving.to == "guest":
            return False
        if self._guest_problem is not None:
            return Refusal("device_away", f"{self._guest_problem}.")
        if now < self._retry_at["guest"]:
            return Refusal(
                "load_failed",
                f"it isn't loaded ({self._last_failure.get('guest', 'unknown')}). Next "
                f"try in {self._minutes(self._retry_at['guest'] - now)}.",
            )
        if now < self._frozen_until:
            return Refusal(
                "swap_limit",
                "the models were swapped too often. No swap for another "
                f"{self._minutes(self._frozen_until - now)}.",
            )
        return False

    def _judge_home(self, now: float) -> bool | Refusal:
        moving = self.transition
        if moving is not None and moving.kind == "load" and moving.to == "guest":
            self._home_was_wanted(now)
            return Refusal("making_room", "another model is taking its place.")
        guest_works = bool(self._usable("guest"))
        if moving is not None or not guest_works:
            next_try = self._retry_at["home"] - now
            if moving is None and next_try > _WORTH_HOLDING:
                return Refusal(
                    "load_failed",
                    f"it isn't loaded ({self._last_failure.get('home', 'unknown')}). Next "
                    f"try in {self._minutes(next_try)}.",
                )
            return False
        self._home_was_wanted(now)
        quiet = self._quiet_for("guest", now)
        if quiet >= self.config.timers.guest_quiet_s or self._home_is_starved(now):
            return False
        return Refusal(
            "other_model_in_use",
            "another model is in use on these devices. It makes room once it has been unused "
            f"for {self._minutes(self.config.timers.guest_quiet_s)}.",
        )

    @staticmethod
    def _minutes(seconds: float) -> str:
        return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"

    def _home_was_wanted(self, now: float) -> None:
        gap = self.config.timers.home_refusal_gap_s
        if self._refused_from is None or now - self._refused_last > gap:
            self._refused_from = now
        self._refused_last = now

    def _home_is_starved(self, now: float) -> bool:
        return (
            self._refused_from is not None
            and now - self._refused_from >= self.config.timers.home_starved_s
        )

    def order(
        self,
        lease: Lease,
        candidates: Sequence[InstanceId],
        in_flight: Mapping[InstanceId, int],
    ) -> list[InstanceId]:
        staying = [it for it in candidates if it not in self._going]
        return self._conversations.order(
            lease.conversation,
            staying or candidates,
            in_flight,
            self.config.home_full_at,
        )

    def sent_to(self, lease: Lease, instance_id: InstanceId) -> None:
        lease.instance_id = instance_id
        if lease.conversation is not None:
            self._conversations.served(lease.conversation, instance_id)
        self._note_load()

    # --- what there is ---------------------------------------------------------------------

    def _launches(self, role: Role) -> list[Launch]:
        model_id = self.config.model(role).model_id
        return [it for it in self._cluster.launches() if it.model_id == model_id]

    def _usable(self, role: Role) -> list[Launch]:
        return [it for it in self._launches(role) if self._cluster.usable(it)]

    def _is_away(self, launch: Launch, now: float) -> bool | None:
        """Whether a device of it has been out of reach for long enough to give it up, or too
        often: a cable with a bad contact ends every request, and is back each time. None while
        it is out of reach but may be back in a moment."""
        deployment = launch.deployment_id
        if launch.instance is None or self._cluster.reachable(launch):
            self._away_from.pop(deployment, None)
            return False
        if deployment not in self._away_from:
            self._away_from[deployment] = now
            self._away_before.setdefault(deployment, []).append(now)
        often = _often(self._away_before[deployment], now, _AWAY_OFTEN)
        since = self._away_from[deployment]
        return True if often or now - since >= self.config.timers.node_away_s else None

    def _note_away(self, now: float) -> None:
        """Of every instance, those that serve too: the time a device was out of reach is over
        once it is back, and doesn't count the next time"""
        launches = {it.deployment_id: it for it in self._cluster.launches()}
        for deployment_id in self._away_before.keys() - launches.keys():
            self._away_from.pop(deployment_id, None)
            del self._away_before[deployment_id]
        for launch in launches.values():
            self._is_away(launch, now)

    def _active(self, role: Role) -> int:
        """Requests in flight, of every kind"""
        instances = {
            it.instance.instance_id
            for it in self._launches(role)
            if it.instance is not None
        }
        sent = sum(
            count for key, count in self._in_flight().items() if key in instances
        )
        return max(sent, sum(it.active and it.role == role for it in self._leases))

    def _in_use(self, role: Role) -> bool:
        return any(
            it.role == role and it.primary and (it.active or it.waiting)
            for it in self._leases
        )

    def _waiting(self, role: Role) -> list[Lease]:
        return [
            it for it in self._leases if it.role == role and it.primary and it.waiting
        ]

    def _quiet_for(self, role: Role, now: float) -> float:
        if self._in_use(role):
            return 0.0
        return now - self._last_use.setdefault(role, now)

    def _note_load(self) -> None:
        """Whether every instance of the home model has as many requests as it can run"""
        counts = dict.fromkeys(
            (it.instance.instance_id for it in self._usable("home") if it.instance), 0
        )
        for lease in self._leases:
            sent_to = lease.instance_id
            if lease.primary and lease.active and sent_to in counts:
                assert sent_to is not None
                counts[sent_to] += 1
        full = bool(counts) and min(counts.values()) >= self.config.home_full_at
        if not full:
            self._full_from = None
        elif self._full_from is None:
            self._full_from = self._now()

    async def _problem_with(self, model: ManagedModel) -> str | None:
        """Why a model for several nodes couldn't be placed at all, with nothing else loaded:
        asked before anything is unloaded for it"""
        if stuck := [self._cluster.name_of(node) for node in self._stuck]:
            return f"a model's process on {', '.join(stuck)} can't be stopped"
        if crowded := [
            self._cluster.name_of(node)
            for node, since in self._crowded.get(model.min_free_gib, {}).items()
            if self._now() - since >= self.config.timers.memory_return_s
        ]:
            return (
                f"something else on {', '.join(crowded)} has the memory it needs "
                f"({model.min_free_gib:.0f} GiB)"
            )
        try:
            await self._cluster.plan(model, None, as_if_empty=True)
        except CannotPlaceError as error:
            return str(error).rstrip(".")
        except Exception as error:
            logger.opt(exception=error).error(f"Residency: no plan for {model}")
            return f"it can't be placed ({type(error).__name__})"
        return None

    def _begin_look(self) -> int:
        self._looks += 1
        return self._looks

    def _still_counts(self, look: int, role: Role) -> bool:
        """Whether nobody who began to look later has had an answer already"""
        if look < self._last_look[role]:
            return False
        self._last_look[role] = look
        return True

    async def _look_at_guest(self) -> None:
        look = self._begin_look()
        problem = await self._problem_with(self.config.guest)
        if self._still_counts(look, "guest"):
            self._guest_problem, self._looked_at = problem, self._now()

    async def _look_at_split(self) -> None:
        if (split := self.config.home_split) is None:
            return
        look = self._begin_look()
        problem, now = await self._problem_with(split), self._now()
        if not self._still_counts(look, "home"):
            return
        if problem is None:
            self._split_bad_from = None
            self._split_ok_from = self._split_ok_from or now
        else:
            self._split_ok_from = None
            self._split_bad_from = self._split_bad_from or now
        self._split_problem, self._split_looked_at = problem, now

    def _split_is_possible(self, now: float) -> bool:
        return (
            self.config.home_split is not None
            and self._split_problem is None
            and now >= self._split_retry_at
            and self._form_by_hand != "whole"
        )

    @staticmethod
    def _is_split(launches: Sequence[Launch]) -> bool:
        return any(len(it.nodes) > 1 for it in launches)

    def _note_memory(self) -> None:
        """How long a node has been short of memory for a model, with none of ours on it"""
        ours = {node for launch in self._cluster.launches() for node in launch.nodes}
        there, now = self._cluster.nodes(), self._now()
        for model in (self.config.guest, self.config.home_split):
            if model is None:
                continue
            short = self._crowded.setdefault(model.min_free_gib, {})
            for node in {*short, *there}:
                free = self._cluster.free_gib(node) if node in there else None
                if node in ours or free is None or free >= model.min_free_gib:
                    short.pop(node, None)
                else:
                    short.setdefault(node, now)

    def _note_links(self, now: float) -> None:
        """Alerts, once for each time it happens: a device that is gone though its exo didn't
        stop (for a game, say, it does), and a link that doesn't run where it should, or keeps
        leaving it"""
        links = self._cluster.links()
        for node, link in links.items():
            if link.up:
                self._linked.add(node)
                if node in self._exo_stopped:
                    # An exo that starts again is another node
                    self._exo_stopped.discard(node)
                    self._note_lost(link, "it was taken for stopped, and it wasn't")
            elif node in self._linked:
                self._linked.discard(node)
                if link.lost:
                    self._note_lost(link, "nothing has come from it over any network")
                else:
                    self._exo_stopped.add(node)
                    self.journal.note("a device's exo has stopped", device=link.name)
            if not link.up or link.path == link.first:
                self._off_first_from.pop(node, None)
                if link.up and node in self._off_first_told:
                    self._off_first_told.discard(node)
                    self.journal.note("link back", to=link.name, over=link.path)
                continue
            before = self._off_first_before.setdefault(node, [])
            if node not in self._off_first_from:
                self._off_first_from[node] = now
                before.append(now)
            lasts = now - self._off_first_from[node]
            is_long = lasts >= self.config.timers.link_off_first_s
            if node in self._off_first_told or not (
                is_long or _often(before, now, _LINK_LEAVES_OFTEN)
            ):
                continue
            self._off_first_told.add(node)
            before.clear()
            self.journal.note(
                f"the link doesn't run over {link.first}"
                if is_long
                else f"the link keeps leaving {link.first}",
                alert=True,
                to=link.name,
                over=link.path or "nothing",
                why=link.why_not_first,
            )
        for gone in (
            self._linked | self._exo_stopped | self._off_first_before.keys()
        ) - (links.keys()):
            self._linked.discard(gone)
            self._exo_stopped.discard(gone)
            self._off_first_told.discard(gone)
            self._off_first_from.pop(gone, None)
            self._off_first_before.pop(gone, None)

    def _note_lost(self, link: LinkNow, why: str) -> None:
        self.journal.note("lost a device", alert=True, device=link.name, why=why)

    def _note_form(self, now: float) -> None:
        """How the home model runs, for how long"""
        lasts = self.config.timers.split_lasts_s
        if any(
            it.role == "home" and len(it.nodes) > 1 and now - it.since >= lasts
            for it in self._served.values()
        ):
            self._split_failures = 0
        split, homes = self.config.home_split, self._usable("home")
        if (
            split is None
            or not homes
            or self._is_split(homes)
            or len(self._cluster.nodes()) < split.nodes
        ):
            self._whole_from = None
        elif self._whole_from is None:
            self._whole_from = now

    # --- deciding --------------------------------------------------------------------------

    def heard_from(self, runner_id: str) -> None:
        """A runner reported its status: a sign of progress while it loads"""
        for launch in self._cluster.launches():
            if runner_id in launch.runners.values():
                self._heard[launch.deployment_id] = self._now()

    def changed(self) -> None:
        """Something the rules look at has changed"""
        self._note_load()
        self._consider()
        self._change.set()
        self._change = anyio.Event()

    def _consider(self) -> None:
        """Start what is wanted now. The model that has to go takes no request from here on.

        This runs wherever something changed, in the API's own loops too: a mistake in the rules
        must not take exo down with it."""
        if self._now() < self._rest_until:
            return
        try:
            self._decide(self._now())
        except Exception as error:
            self._rest_until = self._now() + _REST
            logger.opt(exception=error).error("Residency: the rules failed")
            self.journal.note(
                "the rules failed", alert=True, why=f"{type(error).__name__}: {error}"
            )

    def _decide(self, now: float) -> None:
        self._note_losses(now)
        self._note_away(now)
        self._note_demand(now)
        if (
            self.transition is not None
            or self.paused
            or self.leaving
            or not self.started
            or not self._cluster.in_charge()
        ):
            return
        wanted = self._wanted(now)
        if wanted is None:
            return
        closed: set[Role] = set()
        going: set[InstanceId] = set()
        if wanted.kind == "clean":
            gone = self._to_clean(now)
            closed = self._left_with_nothing(gone)
            going = {it.instance.instance_id for it in gone if it.instance}
        elif wanted.kind == "load" and not wanted.mend:
            closed = {"home" if wanted.to == "guest" or wanted.reform else "guest"}
        self.transition, self._closed, self._going = wanted, closed, going
        self._work.set()

    def _note_demand(self, now: float) -> None:
        if waiting := self._waiting("guest"):
            gap = now - self._guest_wanted_last
            if self._guest_wanted_from is None or gap > _ASKS_AGAIN_WITHIN:
                self._guest_wanted_from = min(lease.since for lease in waiting)
            self._guest_wanted_last = now

    def _guest_waited(self, now: float) -> float:
        """How long the guest has been waited for with the home model there. Time before that
        doesn't count: the home model was just loaded for someone, who has to be served first."""
        since = now if self._guest_wanted_from is None else self._guest_wanted_from
        return now - max(since, self._home_up_from)

    def _wanted(self, now: float) -> Transition | None:
        if any(it.gone_from is not None for it in self._served.values()):
            # Known in a moment: whether it crashed, and the next load may have to wait
            return None
        if self._strays():
            return Transition("clean", "home", "not what the controller launched", now)
        guests, homes = self._launches("guest"), self._launches("home")
        waiting = self._waiting("guest")
        by_hand = self._asked_by_hand
        if by_hand is not None and self._usable(by_hand):
            by_hand = self._asked_by_hand = None

        if guests:
            return self._wanted_beside_guest(now, guests[0], by_hand)
        guest_possible = (
            self._guest_problem is None
            and now >= self._retry_at["guest"]
            and not self._stuck
        )
        if by_hand == "guest" and guest_possible:
            return Transition("load", "guest", "asked for by hand", now, by_hand=True)
        if self._has_wrong_form(homes, now) and not (waiting and guest_possible):
            return Transition(
                "load", "home", "asked for by hand", now, by_hand=True, reform=True
            )
        if waiting and guest_possible and not self._may_be_back(homes, now):
            patience = self.config.timers.guest_patience_s
            waited = self._guest_waited(now)
            if not self._usable("home") and (
                not self._waiting("home") or waited >= patience
            ):
                return Transition("load", "guest", "nothing else is loaded", now)
            if now >= self._frozen_until:
                quiet = self._quiet_for("home", now)
                reason = (
                    "the home model is unused"
                    if quiet >= self.config.timers.home_quiet_s
                    else f"a request has waited {waited:.0f} s"
                    if waited >= patience
                    else None
                )
                if reason is not None and self._swap_allowed(now):
                    return Transition("load", "guest", reason, now)
        if broken := self._broken_homes(now):
            if (
                len(broken) == len(homes) == 1
                and self._cluster.reachable(broken[0])
                and self._cluster.failure(broken[0]) is None
            ):
                return Transition("load", "home", "it isn't ready", now, mend=True)
            return Transition("clean", "home", "an instance stopped working", now)
        if not homes:
            if now < self._retry_at["home"]:
                return None
            return Transition("load", "home", "nothing is loaded", now)
        if waiting:
            return None
        if (why := self._why_other_form(now, homes)) is not None:
            return Transition("load", "home", why, now, reform=True)
        why = self._why_another(now, homes)
        return None if why is None else Transition("replica", "home", why, now)

    def _may_be_back(self, launches: Sequence[Launch], now: float) -> bool:
        """Whether one of them only has a device that is out of reach at the moment. It is
        loaded, and nothing can take its place without that device: a request for the other
        model would be let through, and fail, instead of waiting for its turn."""
        return any(self._is_away(it, now) is None for it in launches)

    def _has_wrong_form(self, homes: Sequence[Launch], now: float) -> bool:
        """Whether an operator wants the home model, which serves, in its other form"""
        if self._form_by_hand is None or not homes or not self._all_serve(homes):
            return False
        if self._form_by_hand == "whole":
            return self._is_split(homes)
        return not self._is_split(homes) and self._split_is_possible(now)

    def _all_serve(self, launches: Sequence[Launch]) -> bool:
        return all(self._cluster.usable(it) for it in launches)

    def _why_other_form(self, now: float, homes: Sequence[Launch]) -> str | None:
        """Why the home model, which serves, should be loaded again in its other form. Never
        with a request in flight on it: this waits for a moment without, and doesn't make one."""
        timers = self.config.timers
        if (
            self.config.home_split is None
            or self._form_by_hand is not None
            or self._active("home")
            or not self._all_serve(homes)
        ):
            return None
        if self._is_split(homes):
            # An answer proves that the link works, whatever the nodes report
            gone_from = max(self._split_bad_from or now, self._home_heard_at)
            if now - gone_from >= timers.link_lost_s:
                return f"it can't stay split: {self._split_problem}"
            return None
        if (
            self._split_is_possible(now)
            and self._split_ok_from is not None
            and now - self._split_ok_from >= timers.split_steady_s
            and self._quiet_for("home", now) >= self._quiet_for_split(now)
        ):
            return "it can run split"
        return None

    def _quiet_for_split(self, now: float) -> float:
        """How long the home model has to have been unused before it is made split again. What
        it gains by that isn't urgent, and a chat that goes on afterwards is read again: so it
        waits for a long pause at first, and takes a shorter one the longer it has waited."""
        timers = self.config.timers
        if self._split_is_broken:
            # The next try may cost the cached prompts for nothing: only when nobody would notice
            return timers.split_quiet_s
        waited = now - max(self._split_ok_from or now, self._split_retry_at)
        left = 1 - max(0.0, waited) / timers.split_force_s
        return max(timers.split_quiet_least_s, timers.split_quiet_s * left)

    def _broken_homes(self, now: float) -> list[Launch]:
        """Those that don't serve, except one whose device may be back in a moment"""
        return [
            it
            for it in self._launches("home")
            if not self._cluster.usable(it) and self._is_away(it, now) is not None
        ]

    def _wanted_beside_guest(
        self, now: float, guest: Launch, by_hand: Role | None
    ) -> Transition | None:
        timers = self.config.timers
        away = self._is_away(guest, now)
        if away is None:
            return None
        if away:
            return Transition("load", "home", "the guest lost a device", now)
        if self._cluster.failure(guest) is not None:
            return Transition("clean", "guest", "it stopped working", now)
        if not self._cluster.usable(guest):
            if self._in_use("guest") or by_hand == "guest":
                return Transition("load", "guest", "it isn't ready", now, mend=True)
            return Transition("load", "home", "a guest nobody waits for", now)
        if by_hand == "home":
            return Transition("load", "home", "asked for by hand", now, by_hand=True)
        if self._in_use("guest"):
            return None
        quiet = self._quiet_for("guest", now)
        if self._waiting("home") and quiet >= timers.guest_quiet_s:
            reason = "the guest is unused and the home model is wanted"
        elif self._waiting("home") and self._home_is_starved(now):
            reason = "the home model was refused for too long"
        elif quiet >= timers.guest_idle_home_s:
            reason = "the guest is unused"
        else:
            return None
        return Transition("load", "home", reason, now)

    def _swap_allowed(self, now: float) -> bool:
        """Whether the guest may be loaded in the home model's place once more. The way back is
        always open: a cluster that stopped swapping has to rest with the home model."""
        while self._swaps and now - self._swaps[0] > self.config.swap_window_s:
            self._swaps.popleft()
        if len(self._swaps) < self.config.max_swaps:
            return True
        self._frozen_until = now + self.config.freeze_s
        self.journal.note(
            "swaps stopped",
            alert=True,
            swaps=len(self._swaps),
            within_s=self.config.swap_window_s,
            until_s=self.config.freeze_s,
        )
        # The count starts again after the pause
        self._swaps.clear()
        return False

    def _why_another(self, now: float, homes: Sequence[Launch]) -> str | None:
        """Why the home model should have one more instance, if it should and can. Where it can
        run split, that is what the other devices are for."""
        node = self._free_node(homes)
        if (
            node is None
            or self._split_is_possible(now)
            or len(homes) >= self.config.home.max_replicas
            or now < max(self._replica_retry_at, self._retry_at["home"])
        ):
            return None
        full_for = 0.0 if self._full_from is None else now - self._full_from
        if self._full_from is not None and full_for >= (
            self.config.timers.scale_out_after_s
        ):
            return "the home model is full"
        # Its place is on the API's own node, which no game takes. It can be on another one alone
        # after a restart of this node's exo, or after failed loads here
        if node == self._cluster.node_id:
            return "it isn't on the API's own device"
        return None

    def _free_node(self, homes: Sequence[Launch]) -> NodeId | None:
        taken = {node for launch in homes for node in launch.nodes} | set(self._stuck)
        return next((it for it in self._cluster.nodes() if it not in taken), None)

    def _strays(self) -> list[Launch]:
        """What the cluster runs that the controller wouldn't have launched: another model, a
        deployment without an instance, an instance with other settings (one without the limit on
        cached prompts, say), and one too many. With both models there, as after a restart in the
        middle of a swap, the guest goes."""
        strays: list[Launch] = []
        kept: dict[Role, list[Launch]] = {"home": [], "guest": []}
        # Of two in each other's way the one that serves stays, and of two that serve the split one
        for launch in sorted(
            self._cluster.launches(),
            key=lambda it: (not self._cluster.usable(it), -len(it.nodes)),
        ):
            role = self.config.role_of(str(launch.model_id))
            form = (
                None if role is None else self.config.form(role[0], len(launch.nodes))
            )
            if (
                role is None
                or form is None
                or launch.settings != form.settings
                or len(kept[role[0]]) >= form.max_replicas
                or any(launch.nodes & other.nodes for other in kept[role[0]])
            ):
                strays.append(launch)
            else:
                kept[role[0]].append(launch)
        return [*strays, *(kept["guest"] if kept["home"] else [])]

    # --- doing -----------------------------------------------------------------------------

    def leave(self) -> None:
        """exo is about to stop on this node: from here on nothing is loaded or unloaded (the
        node's departure removes its instances), and whoever waits is told"""
        self.leaving = True
        self.journal.note("leaving")
        if self._tasks is not None:
            self._tasks.cancel_scope.cancel()
        self.changed()

    async def run(self) -> None:
        async with anyio.create_task_group() as tg:
            self._tasks = tg
            tg.start_soon(self._tick)
            await self._settle()
            self.started = True
            self.journal.note(
                "started",
                found=[str(it.model_id) for it in self._cluster.launches()],
            )
            self.changed()
            while True:
                await self._work.wait()
                self._work = anyio.Event()
                if self.transition is not None:
                    await self._carry_out(self.transition)

    async def _tick(self) -> None:
        while True:
            await anyio.sleep(_TICK)
            self.beat_at = self._now()
            try:
                self._note_links(self._now())
                self._note_memory()
                self._note_form(self._now())
                moving = self.transition
                if (
                    self._waiting("guest")
                    and (moving is None or moving.phase == "draining")
                    and self._now() - self._looked_at >= _LOOK_AGAIN
                ):
                    await self._look_at_guest()
                if self._now() - self._split_looked_at >= _LOOK_AGAIN:
                    await self._look_at_split()
                await self._look_at_stuck()
                self.changed()
            except Exception as error:
                logger.opt(exception=error).error("Residency: the round failed")

    async def _settle(self) -> None:
        timers = self.config.timers
        with anyio.move_on_after(timers.settle_s):
            while not (self._cluster.reports() and self._cluster.in_charge()):
                await anyio.sleep(_POLL)
        # The other nodes, and the links to them, take a moment more to show up
        began = self._now()
        while self.config.home_split is not None and not self._cluster.launches():
            await self._look_at_split()
            wanted = self._waiting("home") or self._waiting("guest")
            longest = timers.split_settle_wanted_s if wanted else timers.split_settle_s
            if self._split_problem is None or self._now() - began >= longest:
                return
            await anyio.sleep(_POLL)

    async def _carry_out(self, moving: Transition) -> None:
        started = self._now()
        before = self._memory()
        self.journal.note(
            "begin", kind=moving.kind, to=moving.to, why=moving.reason, free_gib=before
        )
        try:
            match moving.kind:
                case "clean":
                    await self._clean(moving)
                case "replica":
                    await self._add_replica(moving)
                case "load" if moving.to == "guest":
                    await self._bring_guest(moving)
                case "load":
                    await self._bring_home(moving)
        except _GivenUpError as error:
            moving.outcome = f"called off: {error}"
        except Exception as error:
            # Whatever it was, the rules are asked again
            logger.opt(exception=error).error("Residency: a transition broke off")
            moving.outcome = f"broke off: {type(error).__name__}: {error}"
            self._rest_until = self._now() + _REST
            self.journal.note("broke off", alert=True, why=moving.outcome)
        finally:
            if moving.kind == "load" and self._asked_by_hand == moving.to:
                self._asked_by_hand = None
            self.transition, self._closed, self._going = None, set(), set()
            moving.done.set()
        self.journal.note(
            "end",
            kind=moving.kind,
            to=moving.to,
            outcome=moving.outcome,
            seconds=round(self._now() - started, 1),
            free_gib=self._memory(),
        )
        self.changed()

    async def _drain(self, role: Role, called_off: Callable[[], str | None]) -> None:
        """Until the last request to the model has ended. While nothing is unloaded yet, the whole
        thing is off as soon as there is a reason (`called_off`)."""
        while True:
            if (why := self._not_ours() or called_off()) is not None:
                raise _GivenUpError(why)
            if self._active(role) == 0:
                return
            with anyio.move_on_after(_TICK):
                await self._change.wait()

    def _not_ours(self) -> str | None:
        if not self._cluster.in_charge():
            return "another device decides now"
        return "loading models is paused" if self.paused else None

    async def _bring_guest(self, moving: Transition) -> None:
        homes = self._launches("home")

        def called_off() -> str | None:
            if self._guest_problem is not None:
                return self._guest_problem
            wanted = moving.by_hand or self._waiting("guest")
            return None if wanted else "nobody waits for it any more"

        if not moving.mend and homes:
            await self._drain("home", called_off)
            # Once more with nothing in the way: a game may have started during the wait
            await self._look_at_guest()
            await self._drain("home", called_off)
            moving.phase = "unloading"
            await self._unload(homes)
            if not moving.by_hand:
                self._swaps.append(self._now())
        for attempt in (1, 2):
            moving.phase, moving.load_started = "loading", self._now()
            self.changed()
            try:
                if attempt == 1 and moving.mend:
                    launch = self._launches("guest")[0]
                    await self._until_ready(launch, self.config.guest, None)
                else:
                    await self._load(self.config.guest, None, None)
            except LoadFailedError as error:
                why = self._last_failure["guest"] = str(error)
                self.journal.note("load failed", to="guest", attempt=attempt, why=why)
                # Both halves of it: one alone would hold its device's memory for nothing
                await self._unload(self._launches("guest"))
                await self._look_at_guest()
                if (
                    self._guest_problem is not None
                    or self.paused
                    or not error.worth_another
                    or not (moving.by_hand or self._waiting("guest"))
                ):
                    break
            else:
                moving.outcome = "ready"
                self._came_up("guest", by_hand=moving.by_hand)
                return
        if self._guest_problem is None:
            self._failed("guest", self._last_failure["guest"])
        else:
            # A game took the device, say: no fault, but if it comes and goes the home model
            # isn't sent away for it each time
            self._retry_at["guest"] = self._now() + self.config.timers.guest_backoff_s
        moving.outcome = f"failed: {self._last_failure['guest']}"

    async def _bring_home(self, moving: Transition) -> None:
        guests = self._launches("guest")
        if guests:
            waited_for = bool(self._waiting("home"))
            lost = not self._cluster.usable(guests[0])

            def called_off() -> str | None:
                if moving.by_hand:
                    return None
                if waited_for:
                    waits = self._waiting("home")
                    return None if waits else "nobody waits for it any more"
                return "the guest is wanted again" if self._waiting("guest") else None

            # What it was working on when it lost a device can't be finished any more
            if not lost:
                await self._drain("guest", called_off)
            moving.phase = "unloading"
            await self._unload(guests)
            if not (moving.by_hand or lost):
                self._swaps.append(self._now())
        elif moving.reform:
            await self._make_room_for_other_form(moving)
        moving.phase, moving.load_started = "loading", self._now()
        self.changed()
        if not moving.mend and await self._bring_split(moving):
            return
        node = self._node_for_home()
        try:
            if moving.mend:
                launch = self._launches("home")[0]
                form = self.config.form("home", len(launch.nodes)) or self.config.home
                await self._until_ready(launch, form, None)
            else:
                await self._load(self.config.home, node, None)
        except LoadFailedError as error:
            await self._unload(self._launches("home"))
            self._failed("home", str(error))
            moving.outcome = f"failed: {error}"
        else:
            split = self.config.home_split is not None and not moving.mend
            moving.outcome = "ready, whole" if split else "ready"
            self._came_up("home", unasked=moving.reform)
            if node != self._cluster.node_id and not moving.mend:
                # It just failed on this one: not again at once
                self._replica_retry_at = (
                    self._now() + self.config.timers.guest_backoff_s
                )

    async def _make_room_for_other_form(self, moving: Transition) -> None:
        """Unload the home model to load it again in its other form, if that is still wanted"""
        homes = self._launches("home")
        to_split = not self._is_split(homes)
        running = [
            self._served[it.deployment_id]
            for it in homes
            if it.deployment_id in self._served
        ]

        def called_off() -> str | None:
            if to_split and self._split_problem is not None:
                return self._split_problem
            if moving.by_hand:
                return None
            if not to_split and self._split_problem is None:
                return "its link is back"
            return "the guest is wanted" if self._waiting("guest") else None

        await self._drain("home", called_off)
        # Once more with nothing in the way: a game may have started a moment ago
        await self._look_at_split()
        await self._drain("home", called_off)
        moving.phase = "unloading"
        await self._unload(homes)
        for it in running if not (to_split or moving.by_hand) else []:
            it.gone_from = self._now()
            self._note_lost_split(it, "its link was gone")
        if self._waiting("guest") and not (moving.by_hand or self._waiting("home")):
            raise _GivenUpError("the guest is wanted, and nothing is in its way now")

    async def _bring_split(self, moving: Transition) -> bool:
        """The home model split over several nodes, if that is possible now. If it fails, the
        same transition goes on and loads it whole: somebody may be waiting for it."""
        await self._look_at_split()
        split = self.config.home_split
        if split is None or not self._split_is_possible(self._now()):
            return False
        try:
            await self._load(split, None, None)
        except LoadFailedError as error:
            self.journal.note("load failed", to="home", split=True, why=str(error))
            failed_at = self._now()
            await self._unload(self._launches("home"))
            await self._look_at_split()
            # A node that is gone, to a game, say, can take a moment to show
            while (
                self._split_problem is None
                and self._now() - failed_at < _CRASH_KNOWN_AFTER
            ):
                await anyio.sleep(_POLL)
                await self._look_at_split()
            if self._split_problem is None:
                self._split_is_broken = True
                self._split_ended(str(error), alert=True)
            # Whoever is held, is held for the next one from here on
            moving.load_started = self._now()
            self.changed()
            return False
        moving.outcome = "ready, split"
        self._split_is_broken = False
        self._came_up("home", unasked=moving.reform)
        return True

    def _split_ended(self, why: str, *, alert: bool) -> None:
        """A split home model that didn't come up, or didn't last: the next one has to wait"""
        timers = self.config.timers
        self._split_failures += 1
        pause = min(
            timers.guest_backoff_s * 2.0 ** (self._split_failures - 1),
            timers.guest_backoff_max_s,
        )
        self._split_retry_at = self._now() + pause
        self.journal.note(
            "stays whole for now", alert=alert, why=why, next_try_in_s=pause
        )

    def _node_for_home(self) -> NodeId | None:
        """The API's own node, twice; then the others get a try as well"""
        nodes = [it for it in self._cluster.nodes() if it not in self._stuck]
        if not nodes:
            return None
        return nodes[max(0, self._failures["home"] - 1) % len(nodes)]

    async def _add_replica(self, moving: Transition) -> None:
        def wanted() -> bool:
            return not self._waiting("guest") and not self.paused

        node = self._free_node(self._launches("home"))
        if node is None:
            raise _GivenUpError("no device is free")
        moving.phase, moving.load_started = "loading", self._now()
        first = {it.deployment_id for it in self._launches("home")}
        try:
            await self._load(self.config.home, node, wanted)
        except (LoadFailedError, _GivenUpError) as error:
            second = [
                it for it in self._launches("home") if it.deployment_id not in first
            ]
            await self._until_unused(second)
            await self._unload(second)
            if isinstance(error, _GivenUpError):
                raise
            self._replica_retry_at = self._now() + self.config.timers.guest_backoff_s
            moving.outcome = f"failed: {error}"
        else:
            self._full_from = None
            moving.outcome = f"ready on {self._cluster.name_of(node)}"

    def _to_clean(self, now: float) -> list[Launch]:
        failed = [
            it
            for it in self._launches("guest")
            if self._cluster.failure(it) is not None
        ]
        return self._strays() or failed or self._broken_homes(now)

    def _left_with_nothing(self, gone: Sequence[Launch]) -> set[Role]:
        """The models none of whose instances stay"""
        ids = {it.deployment_id for it in gone}
        roles: tuple[Role, ...] = ("home", "guest")
        return {
            role
            for role in roles
            if (launches := self._launches(role))
            and all(it.deployment_id in ids for it in launches)
        }

    async def _clean(self, moving: Transition) -> None:
        gone = self._to_clean(self._now())
        await self._until_unused(gone)
        moving.phase = "cleaning"
        await self._unload(gone)
        moving.outcome = f"stopped {len(gone)}"

    async def _until_unused(self, launches: Sequence[Launch]) -> None:
        """Until the requests on these instances have ended. A model of nobody's takes new ones
        meanwhile, so there is an end to that."""
        going = {it.instance.instance_id for it in launches if it.instance is not None}
        give_up_at = self._now() + self.config.timers.hold_total_s
        while self._now() < give_up_at and (
            any(self._in_flight().get(it, 0) for it in going)
            or any(it.active and it.instance_id in going for it in self._leases)
            # On their way there: they were let through before this began
            or any(
                it.active and it.instance_id is None and it.role in self._closed
                for it in self._leases
            )
        ):
            with anyio.move_on_after(_TICK):
                await self._change.wait()

    async def _load(
        self,
        model: ManagedModel,
        node: NodeId | None,
        wanted: Callable[[], bool] | None,
    ) -> None:
        self._short_from = None
        await self._memory_is_back(model, node, wanted)
        give_up_at = self._now() + _LINK_WAIT
        while True:
            self._devices_for(model, node)
            try:
                instance = await self._cluster.plan(model, node, as_if_empty=False)
                break
            except CannotPlaceError as error:
                if self._now() >= give_up_at:
                    raise LoadFailedError(str(error)) from error
            self._check_wanted(wanted)
            await anyio.sleep(_TICK)
        try:
            deployment_id = await self._cluster.launch(instance)
        except LaunchError as error:
            raise LoadFailedError(str(error)) from error
        for launch in self._cluster.launches():
            if launch.deployment_id == deployment_id:
                await self._until_ready(launch, model, wanted)
                return
        raise LoadFailedError("it was stopped, or lost a device, as it started")

    def _devices_for(self, model: ManagedModel, node: NodeId | None) -> list[NodeId]:
        """The devices the model goes on, or none while one of them is out of reach. Raises once
        that has lasted longer than a short cut does: a game has it, or it is off."""
        there = self._cluster.nodes()
        if node is not None:
            there = [it for it in there if it == node]
        now = self._now()
        if len(there) >= model.nodes:
            self._short_from = None
            return there
        if self._short_from is None:
            self._short_from = now
        if now - self._short_from >= self.config.timers.node_away_s:
            raise LoadFailedError(f"{len(there)} of {model.nodes} devices are there")
        return []

    @staticmethod
    def _check_wanted(wanted: Callable[[], bool] | None) -> None:
        if wanted is not None and not wanted():
            raise _GivenUpError("the devices are wanted for something else")

    async def _until_ready(
        self,
        launch: Launch,
        model: ManagedModel,
        wanted: Callable[[], bool] | None,
    ) -> None:
        started = self._now()
        self._heard[launch.deployment_id] = started
        while True:
            now = self._now()
            current = next(
                (
                    it
                    for it in self._cluster.launches()
                    if it.deployment_id == launch.deployment_id
                ),
                None,
            )
            if current is not None and self._cluster.usable(current):
                return
            # Asked after that: one that is ready may be in use already
            self._check_wanted(wanted)
            if current is None or (
                current.instance is None and now - started >= _APPEARS_WITHIN
            ):
                raise LoadFailedError("it was stopped, or lost a device, as it loaded")
            if current.instance is None:
                # The state has a new deployment a moment before its instance
                await anyio.sleep(_POLL)
                continue
            if wanted is not None:
                # Requests go to the one that is there until this one is here to stay
                self._going.add(current.instance.instance_id)
            if self._is_away(current, now):
                raise LoadFailedError("one of its devices can't be reached")
            if (failure := self._cluster.failure(current)) is not None:
                raise LoadFailedError(failure)
            silent = now - self._heard.get(launch.deployment_id, started)
            if silent >= model.no_progress_s:
                raise LoadFailedError(f"no progress for {silent:.0f} s")
            if now - started >= model.load_max_s:
                # It got somewhere all the time, too slowly: it would again
                raise LoadFailedError(
                    f"not ready after {now - started:.0f} s", worth_another=False
                )
            await anyio.sleep(_POLL)

    async def _memory_is_back(
        self,
        model: ManagedModel,
        node: NodeId | None,
        wanted: Callable[[], bool] | None,
    ) -> None:
        needed = model.min_free_gib
        deadline = self._now() + self.config.timers.memory_return_s
        enough_from: float | None = None
        while True:
            self._check_wanted(wanted)
            now = self._now()
            free = {
                it: self._cluster.free_gib(it) for it in self._devices_for(model, node)
            }
            if free and all(gib is not None and gib >= needed for gib in free.values()):
                enough_from = now if enough_from is None else enough_from
                if now - enough_from >= _MEMORY_STEADY:
                    return
            else:
                enough_from = None
                if now >= deadline:
                    said = ", ".join(
                        f"{self._cluster.name_of(it)} "
                        + ("says nothing" if gib is None else f"has {gib:.0f}")
                        for it, gib in free.items()
                    )
                    raise LoadFailedError(
                        f"it needs {needed:.0f} GiB free on each device: {said}",
                        worth_another=False,
                    )
            await anyio.sleep(_POLL)

    async def _unload(self, launches: Sequence[Launch]) -> None:
        """Stop them, and wait until their processes have exited: the state drops an instance's
        runners with it, before they have parked their conversations and freed their memory. A
        process that is still there at the end (its node has sent it SIGKILL by then) keeps its
        device from being used again until it is gone."""
        for launch in launches:
            self._stopped.add(launch.deployment_id)
            self._served.pop(launch.deployment_id, None)
            await self._cluster.stop(launch)
        longest = max(
            (
                self.config.model(role[0]).unload_max_s
                for it in launches
                if (role := self.config.role_of(str(it.model_id))) is not None
            ),
            default=self.config.home.unload_max_s,
        )
        ids = {it.deployment_id for it in launches}
        told_at = self._now()
        while still := [
            it for it in self._cluster.launches() if it.deployment_id in ids
        ]:
            if self._now() - told_at >= _APPEARS_WITHIN:
                # Stopping it again at once wouldn't help
                raise LaunchError(f"{still[0].model_id} was stopped and is still there")
            await anyio.sleep(_POLL)
        deadline = told_at + longest
        left: dict[NodeId, set[str]] = {}
        for launch in launches:
            self._heard.pop(launch.deployment_id, None)
            for node, runner in launch.runners.items():
                left.setdefault(node, set()).add(runner)
        while left:
            for node in list(left):
                if node not in self._cluster.nodes():
                    # It is off, or a game has it: its exo is gone, and its runners with it
                    del left[node]
                    continue
                present = await self._cluster.processes_on(node)
                if present is None:
                    # It is there and doesn't answer now: that says nothing about its runners
                    continue
                left[node] &= present
                if not left[node]:
                    del left[node]
            if left and self._now() >= deadline:
                for node, runners in left.items():
                    self._stuck[node] = frozenset(runners)
                self.journal.note(
                    "a runner can't be stopped",
                    alert=True,
                    on=[self._cluster.name_of(node) for node in left],
                )
                return
            if left:
                await anyio.sleep(_POLL)

    async def _look_at_stuck(self) -> None:
        for node, runners in list(self._stuck.items()):
            present = await self._cluster.processes_on(node)
            if present is not None and not (runners & present):
                del self._stuck[node]
                self.journal.note("gone after all", on=self._cluster.name_of(node))

    def _came_up(
        self, role: Role, *, by_hand: bool = False, unasked: bool = False
    ) -> None:
        """`unasked`: it was there before, in its other form"""
        now = self._now()
        self._failures[role] = 0
        self._retry_at[role] = 0.0
        self._full_from = None
        if unasked and not self._waiting(role):
            # Nobody has asked for it, which goes on counting
            return
        # Unused from now on, unless someone waits for it
        self._last_use[role] = now
        if role == "home":
            self._refused_from = None
            self._home_up_from = now
        else:
            self._guest_wanted_from = None
            if not (by_hand or self._waiting("guest")):
                # Everyone who waited for it has given up: the home model may have the devices
                # as soon as someone asks for it
                self._last_use[role] = now - self.config.timers.guest_quiet_s

    def _note_losses(self, now: float) -> None:
        """Instances that served and went down without having been told to. One that lost a
        device (to a game, say) didn't crash, though its other half fails first."""
        if self.paused or self.leaving:
            self._served.clear()
            return
        launches = {it.deployment_id: it for it in self._cluster.launches()}
        self._stopped.intersection_update(launches)
        there = set(self._cluster.nodes())
        for deployment_id, served in list(self._served.items()):
            launch = launches.get(deployment_id)
            failure = None if launch is None else self._cluster.failure(launch)
            if failure is not None:
                served.why = str(LoadFailedError(failure))
            if launch is None or failure is not None:
                served.gone_from = served.gone_from or now
            if served.gone_from is None:
                continue
            # From here on it doesn't help that exo starts a runner again by itself, in the same
            # instance: it went down. (It is followed again once it serves)
            if not served.nodes <= there:
                del self._served[deployment_id]
                self._note_lost_split(served, "it lost a device")
            elif now - served.gone_from >= _CRASH_KNOWN_AFTER:
                del self._served[deployment_id]
                self._crashed(served.role, served.why, now)
                self._note_lost_split(served, served.why)
        for role in ("home", "guest"):
            for launch in self._usable(role):
                if launch.deployment_id not in self._stopped:
                    self._served.setdefault(
                        launch.deployment_id, _Served(role, launch.nodes, now)
                    )

    def _note_lost_split(self, served: _Served, why: str) -> None:
        """A split home model is gone, by itself or because its link was. One that hadn't lasted
        isn't tried again at once, whatever it was: each time costs its cached prompts, and half
        a minute without."""
        if served.role != "home" or len(served.nodes) < 2:
            return
        assert served.gone_from is not None
        lasted = served.gone_from - served.since
        if lasted < self.config.timers.split_lasts_s:
            self._split_ended(f"after {self._minutes(lasted)}: {why}", alert=False)

    def _crashed(self, role: Role, why: str, now: float) -> None:
        crashes = self._crashes[role]
        crashes.append(now)
        while now - crashes[0] > _CRASH_WINDOW:
            crashes.popleft()
        self.journal.note("went down", model=role, why=why, times=len(crashes))
        if len(crashes) >= _CRASH_LOOP:
            self._back_off(
                role,
                f"it went down {len(crashes)} times within "
                f"{self._minutes(_CRASH_WINDOW)}, the last time: {why}",
                len(crashes) - _CRASH_LOOP + 1,
            )

    def _failed(self, role: Role, why: str) -> None:
        self._failures[role] += 1
        self._back_off(role, why, self._failures[role])

    def _back_off(self, role: Role, why: str, times: int) -> None:
        timers = self.config.timers
        self._last_failure[role] = why
        first, most = (
            (timers.guest_backoff_s, timers.guest_backoff_max_s)
            if role == "guest"
            else (timers.home_backoff_s, timers.home_backoff_max_s)
        )
        backoff = min(first * 2.0 ** (times - 1), most)
        self._retry_at[role] = self._now() + backoff
        self.journal.note(
            "gave up for now", alert=True, model=role, why=why, next_try_in_s=backoff
        )

    # --- by hand ---------------------------------------------------------------------------

    async def go(self, role: Role) -> Transition | None:
        """What an operator asks for: this model now, once the requests in flight have ended.
        Returns the transition once it is over, or None if it is loaded already. Raises
        RefusedError if it can't be begun, and then doesn't do it later either."""
        await self._idle()
        if self._usable(role):
            return None
        if self.paused:
            raise RefusedError(Refusal("paused", "loading models is paused."))
        if role == "guest":
            await self._look_at_guest()
            if self._guest_problem is not None:
                raise RefusedError(Refusal("device_away", f"{self._guest_problem}."))
        self._asked_by_hand = role
        self._retry_at[role] = 0.0
        give_up_at = self._now() + _BY_HAND_WITHIN
        while True:
            self._consider()
            moving = self.transition
            if moving is None:
                if self._usable(role):
                    return None
                if self.leaving or self.paused or self._now() >= give_up_at:
                    self._asked_by_hand = None
                    raise RefusedError(
                        Refusal(
                            "hold_timeout",
                            "loading it couldn't be begun. GET /residency says more.",
                        )
                    )
                await anyio.sleep(_POLL)
                continue
            await moving.done.wait()
            # Something else may have had to be done first
            if moving.kind == "load" and moving.to == role:
                return moving

    async def use_form(self, form: Form | None) -> Transition | None:
        """How an operator wants the home model to run, from now on until exo restarts; None:
        by the rules again. Returns the transition once it is over, or None if there is nothing
        to do now. A form that isn't possible now is taken once it is."""
        await self._idle()
        if form is None and self._form_by_hand is not None:
            # The time it was kept in one form by hand is no time it has waited for the other
            self._split_ok_from = None
        self._form_by_hand = form
        if form == "split":
            self._split_failures, self._split_retry_at = 0, 0.0
        self.journal.note("form by hand", form=form or "by the rules")
        await self._look_at_split()
        self._consider()
        if (moving := self.transition) is not None:
            await moving.done.wait()
        return moving

    async def pause(self) -> None:
        """Load and unload nothing until `resume`; what runs goes on serving. For work on the
        cluster by hand. Returns once a transition under way is over."""
        self.paused = True
        self.journal.note("paused")
        await self._idle()
        self.changed()

    async def _idle(self) -> None:
        """Until no transition is under way"""
        while (moving := self.transition) is not None:
            await moving.done.wait()

    def resume(self) -> None:
        self.paused = False
        self.journal.note("resumed")
        self.changed()

    # --- telling ---------------------------------------------------------------------------

    def _memory(self) -> dict[str, float]:
        return {
            self._cluster.name_of(node): round(gib, 1)
            for node in self._cluster.nodes()
            if (gib := self._cluster.free_gib(node)) is not None
        }

    def resident(self) -> Role | None:
        """Which model serves now"""
        return next(
            (role for role in ("home", "guest") if self._usable(role)),
            None,
        )

    @property
    def state(self) -> str:
        if self.leaving:
            return "leaving"
        if self.paused:
            return "paused"
        if not self.started:
            return "starting"
        if not self._cluster.in_charge():
            return "standby"
        return "steady" if self.transition is None else "moving"

    def _form(self) -> Form | None:
        """How the home model runs now, None if it doesn't"""
        homes = self._usable("home")
        if not homes:
            return None
        return "split" if self._is_split(homes) else "whole"

    def _whole_for(self) -> float:
        """How long it has been whole, though there are devices for more"""
        return 0.0 if self._whole_from is None else self._now() - self._whole_from

    def _recent_crashes(self, role: Role) -> int:
        since = self._now() - _CRASH_WINDOW
        return sum(at >= since for at in self._crashes[role])

    def numbers(self) -> ResidencyNumbers:
        now, resident = self._now(), self.resident()
        roles: tuple[Role, ...] = ("home", "guest")
        return ResidencyNumbers(
            state=self.state,
            models={
                role: (
                    str(self.config.model(role).model_id),
                    role == resident,
                    len(self._waiting(role)),
                )
                for role in roles
            },
            refusals={
                (role, reason, reason in POLICY): count
                for (role, reason), count in self.refusals.items()
            },
            crashes={role: self._recent_crashes(role) for role in roles},
            home_split=None
            if self.config.home_split is None
            else self._form() == "split",
            home_whole_s=self._whole_for(),
            started_again=self.started_again,
            alerts=self.journal.alerts,
            frozen_s=max(0.0, self._frozen_until - now),
            beat_age_s=now - self.beat_at,
        )

    def status(self) -> dict[str, object]:
        now, moving = self._now(), self.transition

        def model(role: Role) -> dict[str, object]:
            leases = [it for it in self._leases if it.role == role]
            return {
                "modelId": str(self.config.model(role).model_id),
                "instances": [
                    {
                        "instanceId": str(it.instance.instance_id),
                        "nodes": [self._cluster.name_of(node) for node in it.nodes],
                        "ready": self._cluster.usable(it),
                        "maxPrefixSessions": it.settings.max_prefix_sessions,
                    }
                    for it in self._launches(role)
                    if it.instance is not None
                ],
                "takesRequests": role not in self._closed and bool(self._usable(role)),
                "inFlight": self._active(role),
                "waiting": len(self._waiting(role)),
                "ifLoadedOnly": sum(not it.primary for it in leases),
                "unusedForSeconds": round(self._quiet_for(role, now)),
                "failures": self._failures[role],
                "crashes": self._recent_crashes(role),
                "lastFailure": self._last_failure.get(role),
                "nextTryInSeconds": max(0, round(self._retry_at[role] - now)),
            }

        return {
            "state": self.state,
            "resident": self.resident(),
            "models": {"home": model("home"), "guest": model("guest")},
            "homeForm": None
            if self.config.home_split is None
            else {
                "now": self._form(),
                "splitProblem": self._split_problem,
                "splitPossibleForSeconds": 0
                if self._split_ok_from is None
                else round(now - self._split_ok_from),
                "splitFailures": self._split_failures,
                "nextSplitInSeconds": max(0, round(self._split_retry_at - now)),
                "wholeForSeconds": round(self._whole_for()),
                "byHand": self._form_by_hand,
            },
            "transition": None
            if moving is None
            else {
                "kind": moving.kind,
                "to": moving.to,
                "why": moving.reason,
                "phase": moving.phase,
                "forSeconds": round(now - moving.since, 1),
            },
            "guestProblem": self._guest_problem,
            "links": [
                {
                    "to": link.name,
                    "up": link.up,
                    "over": link.path,
                    "first": link.first,
                    "whyNotFirst": None
                    if link.path == link.first
                    else link.why_not_first,
                }
                for link in self._cluster.links().values()
            ],
            "frozenForSeconds": max(0, round(self._frozen_until - now)),
            "swapsInWindow": len(self._swaps),
            "stuckOn": [self._cluster.name_of(node) for node in self._stuck],
            "beatSecondsAgo": round(now - self.beat_at, 1),
            "freeGib": self._memory(),
            "refusals": {
                f"{role}:{reason}": count
                for (role, reason), count in sorted(self.refusals.items())
            },
            "startedAgain": self.started_again,
            "alerts": self.journal.alerts,
            "log": self.journal.last(20),
        }
