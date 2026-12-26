"""How many machines there should be, and nothing else.

It counts what it wanted and counts what it has, and writes down the difference.
It does not buy machines, log into them, or place work on them — it writes rows,
and the rows are what somebody else reacts to. That is the entire job, and it is
why it fits on a page.

Two properties fall out of it being written this way, and both are the reason it
exists. It can be run at any moment, from any state, twice: it reads the world
rather than remembering it, so a pass that died halfway is just a pass that will be
run again. And a machine already on its way up counts as a machine — the row exists
before the provider is called — so the pass that runs while a node is booting does
not buy a second one.

The tick is also the safety net under the events. An event is a wakeup, not a unit
of work: if one is lost — a crash between the write and the emit, a listener that
died, a restart — the intent is still in the store, and the next pass re-offers it
to whoever was supposed to act on it. That is what buys the right to skip an outbox.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from math import ceil
from time import monotonic

from skyward.server.application.machines import Machines
from skyward.server.persistence.computes import ComputeStore, GenerationStore
from skyward.server.persistence.events import EventStore
from skyward.server.persistence.nodes import LIVE, NodeStore
from skyward.server.persistence.store import now
from skyward.server.persistence.tasks import TaskStore
from skyward.shared import lifecycle
from skyward.shared.errors import NotFoundError, SkywardError
from skyward.shared.events import (
    ComputeAbandoned,
    ComputeDegraded,
    ComputeDeleted,
    ComputeDeleting,
    ComputeDeletionFailed,
    ComputeProvisioning,
    ComputeReady,
    NodeEvent,
)
from skyward.shared.observability import logger
from skyward.shared.schemas import Compute, ComputeSpec, Error, ErrorCode, Node, NodeState
from skyward.worker import plugins

logger = logger.bind(component="reconciler")

type Wake = Callable[..., None]

ABANDON_SECONDS = 60.0
"""How old a compute must be before nothing holding it means nobody is coming.

A compute is held moments after it is created — leased, or given a task that holds
it — but by a different request than the one that created it, and the tick can land
in between. Younger than this and unheld is a newborn; older, it is a script that was
killed — and reconciling it forward would buy machines for a process that no longer
exists, once per tick, forever. That is precisely the bug this exists to stop.
"""

STRIKES = 3
"""How many passes in a row must break before the compute is told.

A pass breaks when the provider does not answer, and a provider that did not
answer once usually answers at the next tick: a listing cut short by the gateway
in front of it says nothing about the pool. Told at the first, a compute on its
way up would read ``degraded`` until the next pass held, which is long enough for
the client waiting on ``ready`` to give up on it. Told at the third, a credential
or a quota that will never answer still reaches the client within a few ticks.
"""


class Wakeup:
    """The emitter, before there is an app to emit into.

    The services are built to construct the app, and the app owns the emitter, so
    one of the two has to be handed to the other late. This is the seam, and it is
    a no-op until it is bound — which is also what makes a reconciler testable
    without a web framework around it.
    """

    def __init__(self) -> None:
        self._emit: Wake = lambda *_, **__: None

    def bind(self, emit: Wake) -> None:
        self._emit = emit

    def __call__(self, event: str, **payload: str | None) -> None:
        self._emit(event, **payload)


class Reconciler:
    def __init__(
        self,
        computes: ComputeStore,
        generations: GenerationStore,
        nodes: NodeStore,
        tasks: TaskStore,
        machines: Machines,
        events: EventStore,
        wake: Wakeup,
    ) -> None:
        self._computes = computes
        self._generations = generations
        self._nodes = nodes
        self._tasks = tasks
        self._machines = machines
        self._events = events
        self._wake = wake
        self._locks: dict[str, asyncio.Lock] = {}
        self._broken: dict[str, int] = {}
        """How many passes in a row have broken for each compute. Absent means the last one held."""
        self._idle: dict[str, float] = {}
        """When each node last had nothing to do. Absent means it is doing something."""
        self._up_since = now()
        """When this daemon started watching leases. See :func:`unheld`."""

    async def compute(self, compute_id: str) -> None:
        """One pass, and what a pass that broke does to the row.

        A compute on its way up is degraded by a failure: the state says the pool is
        not what was asked for, and the next tick tries again. A compute on its way
        out has nowhere to be degraded to — the failure is a fact on the way to
        ``deleted``, and the next tick carries on giving the machines back. Which way
        it is going is read again here, because the pass that broke may have read the
        compute before the delete that turned it around. Neither is told of one pass
        that broke, nor of two: a failure is counted until it has lasted :data:`STRIKES`
        passes, and a pass that held starts the count over.

        A pass that finds nothing left to reconcile has found a compute that is deleted,
        and says so to whatever still holds something for it: the connections to its
        machines, and the work that was waiting on them. On every such pass rather than
        once, because the tick offers a deleted compute for as long as that work has not
        been answered for, and this is how the offer reaches anybody.
        """
        async with self._lock(compute_id):
            try:
                compute = await self._computes.get(compute_id)
            except NotFoundError:
                self._broken.pop(compute_id, None)
                return
            try:
                if await self._pass(compute):
                    self._locks.pop(compute_id, None)
                    self._wake("compute.deleted", compute_id=compute_id)
                self._broken.pop(compute_id, None)
            except Exception as exc:
                logger.bind(compute_id=compute_id).exception("reconcile failed")
                broken = self._broken[compute_id] = self._broken.get(compute_id, 0) + 1
                if broken < STRIKES:
                    return
                current = await self._computes.get(compute_id)
                if current.spec.desired == "deleted":
                    await self._computes.apply(ComputeDeletionFailed(compute=compute_id, error=str(exc), code=_code(exc)))
                else:
                    await self._computes.apply(ComputeDegraded(compute=compute_id, error=str(exc), code=_code(exc)))

    async def observed(self, compute_id: str, node_id: str, state: NodeState, error: str | None, image: str | None = None) -> None:
        """What the node's own lifecycle reported, and what follows from it.

        The only thing the reconciler is told rather than reads. No query can answer
        whether the SSH connection this process is holding got as far as a running
        worker — only the process holding it knows, and this is how it says so.

        It is also the one moment a machine is known to be fully built, which is the
        only moment an image of it is worth anything. Whether one is taken is the
        spec's decision and the provider's capability, so it is asked of machines and
        settled there.
        """
        logger.bind(compute_id=compute_id, node_id=node_id).debug("node reports {}{}", state, f": {error}" if error else "")
        await self._nodes.observe(
            node_id,
            state,
            Error(code="not_found", message=error, retryable=True) if error else None,
            image=image,
        )
        await self._events.record(NodeEvent(compute=compute_id, node=node_id, state=state, error=error))
        await self.compute(compute_id)

        if state == "ready":
            self._wake("compute.dispatch", compute_id=compute_id)
            await self._machines.bake(compute_id, node_id)

    async def unsettled(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The tick's worklist: the computes that still owe something, and the tasks that can still be answered.

        A deleted compute stays on it while one of its tasks has an attempt without a
        verdict, and that task is not on it: nothing is left to run it, so the compute is
        what is offered, and its pass saying it is deleted is what gets the task answered for.
        """
        return (*await self._computes.live(), *await self._tasks.stranded()), await self._tasks.unsettled()

    async def _pass(self, compute: Compute) -> bool:
        """One pass; ``True`` once there is nothing left of the compute to reconcile."""
        if compute.status.state == "deleted":
            return True

        log = logger.bind(compute_id=compute.id)

        if compute.spec.delete_on_exit and unheld(compute, self._up_since):
            if await self._computes.finished(compute.id):
                log.info("the tasks that held it have settled, and nothing else holds it: deleting it")
                await self._computes.delete(compute.id, compute.revision, f"finished:{compute.id}", "finished")
            else:
                log.info("no lease on it is alive and no task holds it: deleting it")
                await self._computes.apply(ComputeAbandoned(compute=compute.id))
                await self._computes.delete(compute.id, compute.revision, f"abandoned:{compute.id}", "abandoned")
            compute = await self._computes.get(compute.id)

        compute, unlisted = await self._resolved(compute)

        nodes = await self._nodes.of(compute.id)
        digest = compute.spec.image.digest()
        if compute.spec.desired != "deleted":
            drifted = [node for node in nodes if node.state == "ready" and node.image is not None and node.image != digest]
            for node in drifted:
                log.bind(node_id=node.id).info("rank {} runs another image: refreshing it", node.rank)
                await self._nodes.observe(node.id, "bootstrapping")
                await self._announce("bootstrapping", compute.id, node.id)
            adopted = any(node.state in LIVE and node.generation < compute.generation for node in nodes)
            if adopted:
                await self._nodes.adopt(compute.id, compute.generation)
            if drifted or adopted:
                nodes = await self._nodes.of(compute.id)

        alive = [node for node in nodes if node.state in LIVE]
        load, holding, owed = await self._tasks.pressure(compute.id)
        buy, spare = demand(compute, nodes, load)
        lower, upper = bounds(compute.spec)
        standing = not buy and sum(1 for node in alive if node.state == "ready") >= lower
        idle = self._idlers(alive, holding, owed, compute.spec.options.autoscale_idle_timeout, standing)
        surplus = self._surplus(compute, alive, spare, idle)

        log.debug(
            "pass: {} alive within [{}, {}], {} in the queue, nodes {} — buy {}, {} over the target, draining {}",
            len(alive),
            lower,
            upper,
            load,
            census(nodes),
            buy,
            max(spare, 0),
            len(surplus),
        )

        for _ in range(buy):
            node = await self._nodes.request(compute.id, compute.generation)
            log.bind(node_id=node.id).info("wants one more machine")
            await self._announce("requested", compute.id, node.id)

        for node in surplus:
            log.bind(node_id=node.id).info("draining rank {}: it is not needed any more", node.rank)
            await self._nodes.observe(node.id, "draining")
            await self._announce("draining", compute.id, node.id)

        if buy or surplus:
            nodes = await self._nodes.of(compute.id)
        await self._push(compute, nodes, holding)
        return await self._status(compute, nodes, lower, unlisted)

    async def _resolved(self, compute: Compute) -> tuple[Compute, Exception | None]:
        """Ask the provider what became of the machines, and read the compute again afterwards.

        The listing is the slow part of a pass — on a provider that answers a call per
        machine, minutes — and a delete or a resize written while it ran is this pass's
        to act on, not the next one's: every row written below follows from the spec as
        it stands, not as it stood when the pass began.

        A compute being deleted does not wait on a listing that failed. The machines its
        rows name are terminated by name, which asks nothing of the listing; what does is
        the sweep for a machine no row names, so the failure is carried to :meth:`_status`
        rather than dropped, and the compute is not ``deleted`` until a listing has passed.
        A compute still wanted is degraded by the failure, as it always was: the pass
        cannot see the machines it is sizing.
        """
        try:
            await self._machines.resolve(compute)
        except Exception as failure:
            current = await self._computes.get(compute.id)
            if current.spec.desired != "deleted":
                raise
            logger.bind(compute_id=compute.id).warning("the provider could not say what it holds; letting go of what the rows name meanwhile: {}", failure)
            return current, failure
        return await self._computes.get(compute.id), None

    async def _push(self, compute: Compute, nodes: Sequence[Node], holding: Counter[str]) -> None:
        """Re-offer every row that is waiting on somebody, and retire the ones that are done.

        A row in ``requested`` is a machine nobody has bought yet; in ``connecting``,
        one nobody has logged into. Either is a reactor that never ran, or one that
        died halfway, and neither can be told apart from one that is simply still
        working — so the event is sent again, and the reactors are written to ignore
        it if they are.

        A node that is up gets offered too, and that is not a mistake. ``ready`` is a
        fact about the machine, not about this process — the row survives the daemon
        and the SSH connection does not. A daemon that has just come up, or one that
        has attached to a compute somebody else started, finds machines that are
        working perfectly and that nothing here is holding a connection to. Somebody
        has to go and pick them up, and the connector is written to notice when they
        are already in hand.

        A draining node leaves as soon as the work it was holding is finished. This is
        the only place the two halves meet: the reconciler decided it should go, the
        queue decides when.

        A ready node whose image is not the spec's is sent through bootstrapping, and
        refreshed once nothing runs on it — the same wait a draining node gets. A null
        image is a node that never reported one, which is a real bootstrap and is never
        refreshed.
        """
        doomed = compute.spec.desired == "deleted"
        digest = compute.spec.image.digest()

        async def retire(node: Node) -> None:
            await self._nodes.observe(node.id, "deleting")
            await self._announce("deleting", compute.id, node.id)

        for node in nodes:
            match node.state:
                case "requested":
                    await self._announce("requested", compute.id, node.id, record=False)
                case "bootstrapping" if not doomed and node.image is not None and node.image != digest and not holding[node.id]:
                    self._wake("node.connect", compute_id=compute.id, node_id=node.id)
                    self._wake("node.refresh", compute_id=compute.id, node_id=node.id)
                case "connecting" | "bootstrapping" | "ready":
                    self._wake("node.connect", compute_id=compute.id, node_id=node.id)
                case "draining" if doomed or not holding[node.id]:
                    await retire(node)
                case "lost" | "failed":
                    await retire(node)
                case "deleting":
                    await self._announce("deleting", compute.id, node.id, record=False)
                case _:
                    pass

    def _surplus(self, compute: Compute, alive: list[Node], surplus: int, idle: set[str]) -> list[Node]:
        """Which machines to give back, if any.

        Idle for long enough, newest first. Newest because the oldest are the ones
        most likely to be holding something a query cannot see — a broadcast froze its
        ranks when it was admitted, and the low ranks are the ones it froze.

        A compute being deleted skips the waiting. The patience exists to stop a pool
        from thrashing around a burst; a pool nobody wants any more is not going to
        need these machines back in a moment, and making the user watch us hesitate
        before we stop billing them is the wrong kind of caution.
        """
        if surplus <= 0:
            return []

        if compute.spec.desired == "deleted":
            return sorted(alive, key=lambda node: node.rank, reverse=True)[:surplus]

        leavable = [node for node in alive if node.id in idle]
        return sorted(leavable, key=lambda node: node.rank, reverse=True)[:surplus]

    def _idlers(self, nodes: Sequence[Node], holding: Counter[str], owed: frozenset[int], idle_timeout: float, standing: bool) -> set[str]:
        """Nodes with nothing on them, and nothing owed to them, for long enough.

        The clock starts at ``ready``, and only runs while the node stays leavable:
        anything else resets it, so a machine that spends five minutes booting has
        been idle for zero seconds when it arrives. It is read on every pass, not only
        on one with machines to give back: a node that has sat idle for an hour when
        the pool is resized has been idle for an hour, not since the resize.

        It does not run while the pool is short of its floor or still buying, which is
        what ``standing`` says. A client submits nothing until the compute is ready, so
        a machine that came up first and waited ten minutes for the others was never
        without work, only early.
        """
        now = monotonic()

        idle: set[str] = set()
        for node in nodes:
            if not standing or not leavable(node, holding, owed):
                self._idle.pop(node.id, None)
                continue

            since = self._idle.setdefault(node.id, now)
            if now - since >= idle_timeout:
                idle.add(node.id)

        return idle

    async def _status(self, compute: Compute, nodes: Sequence[Node], lower: int, unlisted: Exception | None) -> bool:
        """Say what the count came to, and whether that was the last word.

        The event carries the observation — how many answer, of how many — and
        the state it leads to is the table's to say. Most passes say what the last
        one said, and those write the counts and record nothing.

        The last word on a deletion needs the provider's too. ``unlisted`` is a
        listing that failed this pass, written on the compute as the failure it is,
        and a compute whose rows are all gone is not ``deleted`` on it: the listing is
        what finds a machine no row names, and a compute closed without one may be
        leaving that machine behind.
        """
        live = [node for node in nodes if node.state in LIVE]
        ready = [node for node in live if node.state == "ready"]
        gone = all(node.state == "deleted" for node in nodes)

        if compute.spec.desired == "deleted" and unlisted is not None:
            await self._computes.apply(ComputeDeletionFailed(compute=compute.id, error=str(unlisted), code=_code(unlisted)))
            return False

        if compute.spec.desired == "deleted" and gone:
            try:
                await self._machines.release(compute.id)
            except SkywardError as error:
                if not error.retryable:
                    raise
                await self._computes.apply(ComputeDeletionFailed(compute=compute.id, error=error.message, code=error.code))
                return False
            await self._computes.apply(ComputeDeleted(compute=compute.id))
            for node in nodes:
                self._idle.pop(node.id, None)
            logger.bind(compute_id=compute.id).info("deleted: every machine is gone and the binding is released")
            return True

        event: ComputeDeleting | ComputeReady | ComputeProvisioning
        if compute.spec.desired == "deleted":
            event = ComputeDeleting(compute=compute.id, nodes_ready=len(ready), nodes_total=len(live))
        elif len(ready) >= lower:
            event = ComputeReady(compute=compute.id, nodes_ready=len(ready), nodes_total=len(live), generation=compute.generation)
        else:
            event = ComputeProvisioning(compute=compute.id, nodes_ready=len(ready), nodes_total=len(live), generation=compute.generation)

        if not await self._computes.apply(event):
            return False

        logger.bind(compute_id=compute.id).info("{} → {}, {} of {} nodes ready", compute.status.state, lifecycle.leads(event), len(ready), len(live))

        match event:
            case ComputeReady():
                await self._generations.apply(compute.id, compute.generation)
                self._wake("compute.dispatch", compute_id=compute.id)
        return False

    async def _announce(self, state: NodeState, compute_id: str, node_id: str, record: bool = True) -> None:
        self._wake(f"node.{state}", compute_id=compute_id, node_id=node_id)
        if record:
            await self._events.record(NodeEvent(compute=compute_id, node=node_id, state=state))

    def _lock(self, compute_id: str) -> asyncio.Lock:
        """One pass per compute at a time.

        The emitter already collapses duplicate wakeups, but the tick and an event
        can arrive from different directions at the same moment, and two passes
        interleaved would each write the deficit the other is already writing.

        The store's optimistic lock does not replace this one: it fences a single
        ``apply`` — one read, one decision, one write — and a pass is many writes,
        the node rows among them, which no compute revision covers. Nor could the
        revision fence a whole pass: a binding or a resize bumps it from another
        task by design, and a pass that aborted on those would abort on every pool
        that is being changed.
        """
        return self._locks.setdefault(compute_id, asyncio.Lock())


def census(nodes: Sequence[Node]) -> str:
    """What the rows say, counted by state — the one line that says where a pass stands."""
    counted = Counter(node.state for node in nodes)
    return ", ".join(f"{count} {state}" for state, count in sorted(counted.items())) or "none"


def unheld(compute: Compute, up_since: datetime) -> bool:
    """Whether nothing holds this compute and nothing is coming back for it.

    Two things hold a compute. A lease is a process's sign of life: claimed at birth
    and renewed for as long as the process is alive, by as many processes as are using
    it. A task submitted to hold it holds it until it settles, for work whose process
    left — ``sky run`` — with nothing alive to renew a lease. A compute past the newborn
    grace with neither belongs to processes that are gone — a ``Ctrl-C``, a crash, a
    laptop closed — or to work that is done.

    Unless the daemon is what was gone. A lease that ran out while no daemon was
    there to renew it says nothing about its holder, who has been knocking on a
    closed port; so the grace counts from ``up_since``, when this daemon came up,
    as well as from the compute's birth — whichever is later. A restart that
    outlasts the lease does not tear down the computes it came back to.

    What follows is spelled out on the lease endpoint: ``delete_on_exit`` tears it
    down, anything else sits unheld until something attaches. Sitting unheld is not
    being ignored: the machines are still reconciled, because the compute a shell
    created is never leased by anybody and would otherwise stop being brought up
    sixty seconds into its own provisioning. A compute already being deleted is never
    unheld — teardown must finish no matter who asked.
    """
    if compute.spec.desired == "deleted" or compute.leases or compute.holding:
        return False
    return now() - max(compute.created_at, up_since) > timedelta(seconds=ABANDON_SECONDS)


def leavable(node: Node, holding: Counter[str], owed: frozenset[int]) -> bool:
    """Whether this node may ever be reclaimed, before any question of time.

    Only a ``ready`` node. One still being bought, logged into, or bootstrapped has
    had nothing to do since before it existed — an idle clock started at
    ``requested`` reads boot time as idleness, and boot time is minutes on the
    providers where it matters, so an elastic pool would drain the machines it was
    still waiting for and buy them again when the work arrived.

    And not one holding an execution, or standing on a rank a broadcast froze:
    rank 3 is owed work even when nothing has been placed on it yet, and taking
    the machine leaves the broadcast waiting for a peer that is never coming back.
    """
    return node.state == "ready" and node.id not in holding and node.rank not in owed


def demand(compute: Compute, nodes: Sequence[Node], load: int) -> tuple[int, int]:
    """How many machines to buy, and how many to give back.

    ``initial`` is a size the pool is asked for once rather than a target it is held
    to, so it is counted against the rows the request created: a machine that never
    came up is not bought again, because the pool is standing on what it does have
    and ``min`` is what says whether that is enough. Once per generation, and a
    generation is a resize — a pool grown from three to eight asks for five, and
    what is already up counts whichever definition bought it. It goes on counting once
    it is gone, because a pass writes the new generation on the machines it finds up:
    a machine given back is not a hole in the opening size for the next pass to fill.

    What holds the size afterwards is the floor. Without a ``max`` the compute is
    not elastic and the load says nothing: it is held at ``min`` and tolerated up to
    the size it opened at. Those are the same number for a ``nodes=4`` and they are
    not for a pool that asked for eight and is willing to live on four, which is the
    whole point of the two being different fields — nothing is bought to close that
    gap, and nothing is drained to close it either.

    With a ``max`` the load is what sizes it, between the two. The load is what has
    been asked for and not yet answered — queued and running together, because they
    are the same demand seen a moment apart. Sizing to what is running would size the
    pool to what the pool can already do, and a queue would never be a reason to grow.

    The opening size is asked for only as far as the ceiling allows. An ``initial``
    above it is a definition that disagrees with itself — a resize that moved the
    bounds and left the opening size where it was — and buying the difference would
    be this function contradicting itself inside one pass: machines bought by one
    term and counted as surplus by the other, paid for and then drained.

    What is given back is counted over the machines that are ready, not over the ones
    alive, because only a ready one can go. Counting the ones still booting would have
    the pool pay for each of them with a machine that works, and fall under its floor
    on the promise of machines that may never arrive.
    """
    alive = sum(1 for node in nodes if node.state in LIVE)

    if compute.spec.desired == "deleted":
        return 0, alive

    hold, ceiling = bounds(compute.spec)
    opening = min(compute.spec.nodes.initial, ceiling)

    if compute.spec.nodes.max is not None:
        slots = compute.spec.worker.concurrency or 1
        hold = ceiling = max(hold, min(ceiling, ceil(load / slots)))

    spent = sum(1 for node in nodes if node.generation == compute.generation or node.state in LIVE)

    ready = sum(1 for node in nodes if node.state == "ready")

    return max(hold - alive, opening - spent, 0), ready - ceiling


def bounds(spec: ComputeSpec) -> tuple[int, int]:
    """The range the pool may size itself within.

    A compute with no bounds is not elastic: ``nodes=4`` means four, and the
    clamp collapses onto it.

    A compute running a collective is not elastic either, whatever it asked for.
    ``init_process_group`` freezes the world when the last rank joins, and taking a
    rank away afterwards does not shrink the job — it hangs it, at the next
    all-reduce, on a peer that is never going to answer. It is also the one pool
    that is held to ``initial`` rather than to ``min``: a world of eight that opened
    on six is not a smaller job, it is a rendezvous two ranks short.
    """
    if plugins.collective(spec.plugins):
        return spec.nodes.initial, spec.nodes.initial

    lower = spec.nodes.min if spec.nodes.min is not None else spec.nodes.initial
    upper = spec.nodes.max if spec.nodes.max is not None else spec.nodes.initial

    return min(lower, upper), max(lower, upper)


def _code(exc: Exception) -> ErrorCode:
    """What a failure is filed under on the compute: its own code, when it has one."""
    return exc.code if isinstance(exc, SkywardError) else "reconcile_failed"
