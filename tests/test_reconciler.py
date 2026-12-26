"""One pass of the reconciler: what it reads, and what it lets go of."""

import asyncio
import uuid
from datetime import timedelta
from pathlib import Path

import msgspec
import pytest

from skyward.server.application.connector import Connector
from skyward.server.application.dispatcher import Dispatcher
from skyward.server.application.machines import Machines
from skyward.server.application.mock import SPEC
from skyward.server.application.reconciler import ABANDON_SECONDS, Reconciler, Wakeup
from skyward.server.application.runtimes import Runtimes
from skyward.server.http.emitter import ReconcilingEventEmitter
from skyward.server.http.listeners import build_listeners
from skyward.server.persistence.computes import ComputeStore, GenerationStore
from skyward.server.persistence.events import EventStore
from skyward.server.persistence.functions import BlobStore
from skyward.server.persistence.nodes import NodeStore
from skyward.server.persistence.offers import OfferCache
from skyward.server.persistence.providers import ProviderStore
from skyward.server.persistence.store import now
from skyward.server.persistence.tables import ComputeRow, EventRow, LeaseRow
from skyward.server.persistence.tasks import TaskStore
from skyward.shared.errors import TaskFailedError
from skyward.shared.events import ComputeDeleted
from skyward.shared.schemas import Compute, ComputeCreate, ComputeSpecPatch, LeaseClaim, Node, NodeBounds, NodeState, Task, TaskCreate
from tests.conftest import given

pytestmark = pytest.mark.local

IDLE = SPEC.options.autoscale_idle_timeout + 1
"""Long enough for a machine with nothing on it to be given back."""


class CountingNodes(NodeStore):
    """A node store that counts how often the whole list is asked for."""

    def __init__(self) -> None:
        super().__init__()
        self.listed = 0

    async def of(self, compute_id: str) -> tuple[Node, ...]:
        self.listed += 1
        return await super().of(compute_id)


def describe_one_pass() -> None:
    async def it_reads_the_nodes_once_when_the_pass_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Once after the provider is asked what became of them; a pass that buys and drains nothing has no reason to read them again."""
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch)
        await reconciler.compute(compute)
        nodes.listed = 0

        await reconciler.compute(compute)

        assert nodes.listed == 1

    async def it_forgets_a_compute_once_it_is_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch)
        await reconciler.compute(compute)
        assert compute in reconciler._locks

        await computes.delete(compute, (await computes.get(compute)).revision, "once")
        for node in await nodes.of(compute):
            await nodes.observe(node.id, "deleted")
        await reconciler.compute(compute)

        assert (await computes.get(compute)).status.state == "deleted"
        assert compute not in reconciler._locks
        assert not any(node.id in reconciler._idle for node in await nodes.of(compute))


def describe_a_pass_that_outlives_a_write() -> None:
    async def it_acts_on_the_compute_as_it_stands_once_the_provider_has_answered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The listing can take minutes, and a delete written meanwhile is this pass's to act on, not the next one's."""
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch)
        node = await _ready_node(nodes, compute, image=None)

        async def resolve(found: Compute) -> None:
            await computes.delete(found.id, found.revision, "mid-pass")

        monkeypatch.setattr(reconciler._machines, "resolve", resolve)
        await reconciler.compute(compute)

        assert (await computes.get(compute)).status.state == "deleting", "not degraded by a pass that read it before the delete"
        assert (await _node(nodes, compute, node.id)).state == "deleting", "and the delete is acted on by that same pass"


def describe_a_deleted_compute_whose_provider_cannot_be_listed() -> None:
    async def it_lets_go_of_the_machines_its_rows_name_without_waiting_for_the_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch)
        node = await _ready_node(nodes, compute, image=None)
        await computes.delete(compute, (await computes.get(compute)).revision, "delete")
        monkeypatch.setattr(reconciler._machines, "resolve", _unlisted)

        await reconciler.compute(compute)

        assert (await _node(nodes, compute, node.id)).state == "deleting"
        assert (await computes.get(compute)).status.state == "deleting"

    async def it_is_not_deleted_until_a_listing_has_said_nothing_was_left_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The listing is also the sweep for a machine no row names; a compute deleted without one could be leaking that machine."""
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch)
        await reconciler.compute(compute)
        await computes.delete(compute, (await computes.get(compute)).revision, "delete")
        for node in await nodes.of(compute):
            await nodes.observe(node.id, "deleted")
        monkeypatch.setattr(reconciler._machines, "resolve", _unlisted)

        await reconciler.compute(compute)
        assert (await computes.get(compute)).status.state == "deleting"

        async def listed(*_: object) -> None:
            return None

        monkeypatch.setattr(reconciler._machines, "resolve", listed)
        await reconciler.compute(compute)
        assert (await computes.get(compute)).status.state == "deleted"


def describe_a_pool_scaled_down() -> None:
    async def a_node_idle_since_before_the_resize_leaves_on_the_first_pass_after_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The idle clock runs from the moment a node has nothing to do, not from the moment somebody wants it back."""
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch)
        clock = _Clock()
        monkeypatch.setattr("skyward.server.application.reconciler.monotonic", clock)
        await _resized(computes, compute, NodeBounds(initial=2, min=2, max=8))
        kept, spare = await _ready_node(nodes, compute, image=None), await _ready_node(nodes, compute, image=None)
        await reconciler.compute(compute)
        assert (await _node(nodes, compute, spare.id)).state == "ready", "two is what the pool is held to"

        await _resized(computes, compute, NodeBounds(initial=2, min=1, max=8))
        clock.now += (await computes.get(compute)).spec.options.autoscale_idle_timeout + 1
        await reconciler.compute(compute)

        assert (await _node(nodes, compute, spare.id)).state == "deleting", "idle for longer than the timeout, counted from when it became idle"
        assert (await _node(nodes, compute, kept.id)).state == "ready"


def describe_an_elastic_pool_resized_before_any_work_reached_it() -> None:
    """A client submits nothing until the compute is ready, so the queue is empty for as long as the pool is opening."""

    async def it_becomes_ready_with_every_machine_it_has_when_the_new_floor_is_already_met(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, nodes, reconciler, clock = await _opening(tmp_path, monkeypatch, ready=13, booting=2, lost=0)
        standing = await _ids(nodes, compute, "ready")

        await _resized(computes, compute, NodeBounds(initial=15, min=5, max=20))
        await reconciler.compute(compute)

        assert (await computes.get(compute)).status.state == "ready", "thirteen are up and five is the floor"
        assert await _ids(nodes, compute, "ready") == standing, "waiting for the pool to open is not idling"

    async def it_shrinks_to_the_floor_without_buying_back_what_it_gives_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, nodes, reconciler, clock = await _opening(tmp_path, monkeypatch, ready=13, booting=1, lost=1)
        await _resized(computes, compute, NodeBounds(initial=15, min=12, max=15))

        for _ in range(20):
            await reconciler.compute(compute)
            assert len(await _ids(nodes, compute, "ready")) >= 12, "the floor is met, and giving machines back never breaks it"
            clock.now += IDLE
            await _advance(nodes, compute)

        rows = await nodes.of(compute)
        assert len(rows) == 16, "one bought for the machine that was lost, and none for the machines the pool let go"
        assert [node.state for node in rows if node.state != "deleted"] == ["ready"] * 12

    async def it_keeps_the_only_machine_that_is_up_while_the_others_are_booting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, nodes, reconciler, clock = await _opening(tmp_path, monkeypatch, ready=1, booting=14, lost=0)
        standing = await _ids(nodes, compute, "ready")

        await _resized(computes, compute, NodeBounds(initial=15, min=5, max=20))
        for _ in range(5):
            await reconciler.compute(compute)
            clock.now += IDLE

        assert await _ids(nodes, compute, "ready") == standing, "a machine still booting is not one to give a ready machine back for"
        assert len(await nodes.of(compute)) == 15, "and nothing was bought: the fifteen it opened with are all there"

    async def it_keeps_its_floor_when_the_machines_over_it_are_still_booting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, nodes, reconciler, clock = await _opening(tmp_path, monkeypatch, ready=12, booting=3, lost=0)
        standing = await _ids(nodes, compute, "ready")

        await _resized(computes, compute, NodeBounds(initial=15, min=12, max=15))
        for _ in range(5):
            await reconciler.compute(compute)
            clock.now += IDLE

        assert await _ids(nodes, compute, "ready") == standing
        assert (await computes.get(compute)).status.state == "ready"

    async def it_does_not_trade_idle_machines_for_the_ones_a_larger_opening_buys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, nodes, reconciler, clock = await _opening(tmp_path, monkeypatch, ready=15, booting=0, lost=0)
        standing = await _ids(nodes, compute, "ready")

        await _resized(computes, compute, NodeBounds(initial=18, min=12, max=20))
        await reconciler.compute(compute)

        assert await _ids(nodes, compute, "ready") == standing, "a pool that is growing gives nothing back"
        assert len(await _ids(nodes, compute, "requested")) == 3


def describe_a_node_running_another_image() -> None:
    async def it_is_written_bootstrapping_and_announced_as_such(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        wake = Wakeup()
        woken = _woken(wake)
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch, wake)
        node = await _ready_node(nodes, compute, image="another image")

        await reconciler.compute(compute)

        assert (await _node(nodes, compute, node.id)).state == "bootstrapping"
        assert ("node.bootstrapping", node.id) in woken

    async def it_is_refreshed_once_it_holds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        wake = Wakeup()
        woken = _woken(wake)
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch, wake)
        node = await _ready_node(nodes, compute, image="another image")

        await reconciler.compute(compute)

        assert ("node.refresh", node.id) in woken

    async def it_is_not_refreshed_while_an_execution_runs_on_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        wake = Wakeup()
        woken = _woken(wake)
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch, wake)
        node = await _ready_node(nodes, compute, image="another image")
        tasks = TaskStore(computes, nodes, BlobStore(), EventStore())
        task, _ = await tasks.submit(
            TaskCreate(compute=compute, function="f" * 64, dispatch="one", args_inline=b"args"),
            idempotency_key="held",
        )
        await tasks.observe(task.executions[0].id, "started", node_id=node.id)

        await reconciler.compute(compute)

        assert (await _node(nodes, compute, node.id)).state == "bootstrapping"
        assert ("node.refresh", node.id) not in woken
        assert ("node.connect", node.id) in woken

    async def it_is_never_refreshed_when_it_never_reported_an_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        wake = Wakeup()
        woken = _woken(wake)
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch, wake)
        node = await nodes.request(compute, 1)
        await nodes.observe(node.id, "bootstrapping")

        await reconciler.compute(compute)

        assert (await _node(nodes, compute, node.id)).image is None
        assert ("node.refresh", node.id) not in woken

    async def it_is_left_alone_when_it_runs_the_specs_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        wake = Wakeup()
        woken = _woken(wake)
        computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch, wake)
        digest = (await computes.get(compute)).spec.image.digest()
        node = await _ready_node(nodes, compute, image=digest)

        await reconciler.compute(compute)

        assert (await _node(nodes, compute, node.id)).state == "ready"
        assert not any(event in ("node.bootstrapping", "node.refresh") and node_id == node.id for event, node_id in woken)


def describe_a_deleted_compute() -> None:
    async def it_cancels_what_it_still_held_and_answers_the_caller_waiting_on_it(tmp_path: Path) -> None:
        daemon = await _daemon(tmp_path)
        task = await daemon.submit()
        daemon.runtimes.open(daemon.compute, "pypi", "a private key")
        waiting = asyncio.create_task(daemon.tasks.result(task.id, wait_seconds=30))
        await asyncio.sleep(0.05)
        assert not waiting.done(), "nothing is ever going to run it, and the caller is waiting all the same"

        await daemon.delete()

        with pytest.raises(TaskFailedError) as answered:
            async with asyncio.timeout(5):
                await waiting
        assert answered.value.details["state"] == "cancelled"
        assert f"compute {daemon.compute} was deleted" in answered.value.message
        await daemon.quiet()
        assert daemon.runtimes.of(daemon.compute) is None, "its connections go with it, not when the daemon shuts down"

    async def it_answers_for_what_a_compute_deleted_earlier_left_behind(tmp_path: Path) -> None:
        daemon = await _daemon(tmp_path)
        queued, running = await daemon.submit(), await daemon.submit()
        await daemon.tasks.observe(running.executions[0].id, "started", node_id="nod_gone")
        await daemon.delete_unannounced()

        await daemon.tick()
        await daemon.quiet()

        assert (await daemon.tasks.get(queued.id)).state == "cancelled", "it never left the daemon, so it never ran"
        assert (await daemon.tasks.get(running.id)).state == "indeterminate", "it was on a machine, and what it did there is not known"
        assert await daemon.said(running.id) == ["task.started", "task.indeterminate"]
        assert await daemon.said(queued.id) == ["task.cancelled"], "a caller waiting on the stream hears of it too"
        assert await daemon.reconciler.unsettled() == ((), ()), "answered for once, and never offered again"

    async def the_tick_offers_its_tasks_to_nobody(tmp_path: Path) -> None:
        daemon = await _daemon(tmp_path)
        await daemon.submit()
        alive, _ = await daemon.computes.create(ComputeCreate(spec=SPEC), idempotency_key="alive")
        kept, _ = await daemon.tasks.submit(TaskCreate(compute=alive.id, function="f" * 64, dispatch="one", args_inline=b"args"), idempotency_key="kept")
        await daemon.delete_unannounced()

        computes, tasks = await daemon.reconciler.unsettled()

        assert tasks == (kept.id,), "a task of a deleted compute has nothing left to run it"
        assert computes == (alive.id, daemon.compute), "the compute is offered in its place, until what it owed is answered for"

    async def it_is_not_offered_for_a_task_without_an_attempt_to_answer_for(tmp_path: Path) -> None:
        daemon = await _daemon(tmp_path)
        await _resized(daemon.computes, daemon.compute, NodeBounds(initial=0, min=0, max=8))
        broadcast, _ = await daemon.tasks.submit(
            TaskCreate(compute=daemon.compute, function="f" * 64, dispatch="all", args_inline=b"args"),
            idempotency_key="broadcast",
        )
        await daemon.delete_unannounced()

        assert broadcast.executions == (), "a broadcast admitted to a compute sized to nothing is given no attempt"
        assert await daemon.reconciler.unsettled() == ((), ()), "its deletion has nothing to answer, so there is nothing to offer it for on every tick"


def describe_a_daemon_going_away() -> None:
    async def it_answers_a_result_being_waited_on_with_no_outcome_yet(tmp_path: Path) -> None:
        daemon = await _daemon(tmp_path)
        task = await daemon.submit()
        waiting = asyncio.create_task(daemon.tasks.result(task.id, wait_seconds=30))
        await asyncio.sleep(0.05)
        assert not waiting.done()

        daemon.tasks.close()

        async with asyncio.timeout(1):
            assert await waiting is None, "not a verdict: the caller asks again, of whichever daemon is there by then"


def describe_a_compute_whose_lease_ran_out() -> None:
    async def while_the_daemon_was_down_its_holder_gets_the_minute_to_renew_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        await _unrenewed(compute, seconds=300)

        await reconciler.compute(compute)

        assert (await computes.get(compute)).spec.desired != "deleted", "a holder cannot renew through a daemon that was not there"

    async def once_this_daemon_has_been_up_that_long_nobody_is_coming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        await _unrenewed(compute, seconds=300)
        monkeypatch.setattr(reconciler, "_up_since", now() - timedelta(seconds=ABANDON_SECONDS + 1))

        await reconciler.compute(compute)

        assert (await computes.get(compute)).spec.desired == "deleted"
        assert await _cause(compute) == "abandoned"

    async def another_holders_lease_keeps_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        await _unrenewed(compute, seconds=300)
        await computes.claim_lease(compute, "sdk_alive", LeaseClaim(ttl_seconds=60))
        monkeypatch.setattr(reconciler, "_up_since", now() - timedelta(seconds=ABANDON_SECONDS + 1))

        await reconciler.compute(compute)

        assert (await computes.get(compute)).spec.desired != "deleted"


def describe_a_compute_held_by_its_tasks() -> None:
    async def nothing_renewing_it_takes_nothing_down_while_a_task_is_in_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        await _held(computes, reconciler, monkeypatch, compute)

        await reconciler.compute(compute)

        found = await computes.get(compute)
        assert found.spec.desired != "deleted", "a task that holds the compute is not a lease nobody renews"
        assert (found.holding, found.leases) == (1, ())

    async def once_every_one_of_them_settles_it_is_deleted_as_finished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        tasks, first = await _held(computes, reconciler, monkeypatch, compute)
        second = await _submit(tasks, compute, hold=True)
        await tasks.observe(first.executions[0].id, "succeeded")

        await reconciler.compute(compute)

        assert (await computes.get(compute)).spec.desired != "deleted", "the second run still holds it"

        await tasks.observe(second.executions[0].id, "failed")
        await reconciler.compute(compute)

        assert (await computes.get(compute)).spec.desired == "deleted"
        assert await _cause(compute) == "finished"

    async def a_live_lease_keeps_it_after_they_settle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, compute, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        tasks, task = await _held(computes, reconciler, monkeypatch, compute)
        await computes.claim_lease(compute, "sdk_1", LeaseClaim(ttl_seconds=60))
        await tasks.observe(task.executions[0].id, "succeeded")

        await reconciler.compute(compute)

        assert (await computes.get(compute)).spec.desired != "deleted"

    async def a_task_that_does_not_hold_it_keeps_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A pool's tasks: the script that submitted them died, and its machines must not bill for as long as they run."""
        computes, compute, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        tasks = TaskStore(computes, NodeStore(), BlobStore(), EventStore())
        await _submit(tasks, compute)
        await _unrenewed(compute, seconds=300)
        monkeypatch.setattr(reconciler, "_up_since", now() - timedelta(seconds=ABANDON_SECONDS + 1))

        await reconciler.compute(compute)

        assert (await computes.get(compute)).spec.desired == "deleted"
        assert await _cause(compute) == "abandoned"

    async def one_that_keeps_itself_is_left_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        computes, _, _, reconciler = await _reconciler(tmp_path, monkeypatch)
        kept, _ = await computes.create(ComputeCreate(spec=msgspec.structs.replace(SPEC, delete_on_exit=False)), idempotency_key="kept")
        tasks, task = await _held(computes, reconciler, monkeypatch, kept.id)
        await tasks.observe(task.executions[0].id, "failed")

        await reconciler.compute(kept.id)

        found = await computes.get(kept.id)
        assert found.spec.desired == "running"
        assert found.holding == 0, "whatever the task came to, it no longer holds the compute"


async def _held(computes: ComputeStore, reconciler: Reconciler, monkeypatch: pytest.MonkeyPatch, compute: str) -> tuple[TaskStore, Task]:
    """A task queued on the compute holding it, as ``sky run`` leaves it, long past any grace a daemon gives."""
    tasks = TaskStore(computes, NodeStore(), BlobStore(), EventStore())
    task = await _submit(tasks, compute, hold=True)
    await ComputeRow.update({ComputeRow.created_at: now() - timedelta(seconds=10 * ABANDON_SECONDS)}).where(ComputeRow.id == compute).run()
    monkeypatch.setattr(reconciler, "_up_since", now() - timedelta(seconds=10 * ABANDON_SECONDS))
    return tasks, task


async def _submit(tasks: TaskStore, compute: str, *, hold: bool = False) -> Task:
    task, _ = await tasks.submit(
        TaskCreate(compute=compute, function="f" * 64, dispatch="one", args_inline=b"args", hold=hold),
        idempotency_key=uuid.uuid4().hex,
    )
    return task


async def _unrenewed(compute: str, seconds: float) -> None:
    """Make the compute older than the newborn grace, with a lease its holder last renewed ``seconds`` ago."""
    await ComputeRow.update({ComputeRow.created_at: now() - timedelta(seconds=seconds + ABANDON_SECONDS)}).where(ComputeRow.id == compute).run()
    await LeaseRow(id=f"{compute}:sdk_gone", compute_id=compute, holder="sdk_gone", expires_at=now() - timedelta(seconds=seconds)).save().run()


async def _cause(compute: str) -> str | None:
    row = await ComputeRow.select(ComputeRow.deletion_cause).where(ComputeRow.id == compute).first()
    return None if row is None else row["deletion_cause"]


async def _reconciler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wake: Wakeup | None = None) -> tuple[ComputeStore, str, CountingNodes, Reconciler]:
    """A reconciler over a compute of its own, with a provider that has nothing to say."""
    events = EventStore()
    computes, compute = await given(tmp_path / "skyward.sqlite", events=events)
    nodes, blobs = CountingNodes(), BlobStore()
    machines = Machines(computes, nodes, ProviderStore(), OfferCache(ProviderStore()), blobs, events)

    async def nothing(*_: object) -> None:
        return None

    monkeypatch.setattr(machines, "resolve", nothing)
    reconciler = Reconciler(computes, GenerationStore(computes), nodes, TaskStore(computes, nodes, blobs, events), machines, events, wake or Wakeup())
    return computes, compute.id, nodes, reconciler


async def _opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ready: int,
    booting: int,
    lost: int,
) -> tuple[ComputeStore, str, CountingNodes, Reconciler, "_Clock"]:
    """A pool of fifteen that nothing was submitted to, its ready machines up for longer than the idle timeout."""
    computes, compute, nodes, reconciler = await _reconciler(tmp_path, monkeypatch)
    clock = _Clock()
    monkeypatch.setattr("skyward.server.application.reconciler.monotonic", clock)
    await _resized(computes, compute, NodeBounds(initial=15))
    generation = (await computes.get(compute)).generation
    states: tuple[NodeState, ...] = ("ready",) * ready + ("bootstrapping",) * (booting + lost)
    opened = [await nodes.request(compute, generation) for _ in states]
    for node, state in zip(opened, states, strict=True):
        await nodes.observe(node.id, state)
    await reconciler.compute(compute)
    clock.now += IDLE
    for node in opened[len(opened) - lost :]:
        await nodes.observe(node.id, "lost")
    return computes, compute, nodes, reconciler, clock


async def _advance(nodes: NodeStore, compute: str) -> None:
    """Every machine reaches where it was going: one on its way up is ready, one being given back is gone."""
    for node in await nodes.of(compute):
        match node.state:
            case "requested" | "bootstrapping":
                await nodes.observe(node.id, "ready")
            case "deleting":
                await nodes.observe(node.id, "deleted")
            case _:
                pass


async def _ids(nodes: NodeStore, compute: str, state: NodeState) -> set[str]:
    return {node.id for node in await nodes.of(compute) if node.state == state}


async def _unlisted(*_: object) -> None:
    """A provider whose listing is not answering: the gateway in front of it timed out."""
    raise RuntimeError("504 gateway time-out")


async def _resized(computes: ComputeStore, compute: str, nodes: NodeBounds) -> None:
    found = await computes.get(compute)
    await computes.patch(compute, ComputeSpecPatch(nodes=nodes), found.revision)


class _Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _woken(wake: Wakeup) -> list[tuple[str, str | None]]:
    """Every wakeup the reconciler emits, as (event, node id), in the order it emits them."""
    calls: list[tuple[str, str | None]] = []
    wake.bind(lambda event, **payload: calls.append((event, payload.get("node_id"))))
    return calls


async def _ready_node(nodes: NodeStore, compute: str, image: str | None) -> Node:
    """A node that reported ready having built ``image``."""
    node = await nodes.request(compute, 1)
    await nodes.observe(node.id, "ready", image=image)
    return node


async def _node(nodes: NodeStore, compute: str, node_id: str) -> Node:
    return next(node for node in await nodes.of(compute) if node.id == node_id)


class _Daemon:
    """The control plane over one compute, wired as the app wires it: the wakeups reach the listeners through the bus."""

    def __init__(
        self,
        computes: ComputeStore,
        tasks: TaskStore,
        runtimes: Runtimes,
        reconciler: Reconciler,
        bus: ReconcilingEventEmitter,
        compute: str,
    ) -> None:
        self.computes, self.tasks, self.runtimes, self.reconciler, self.bus, self.compute = computes, tasks, runtimes, reconciler, bus, compute

    async def submit(self) -> Task:
        task, _ = await self.tasks.submit(
            TaskCreate(compute=self.compute, function="f" * 64, dispatch="one", args_inline=b"args"),
            idempotency_key=uuid.uuid4().hex,
        )
        return task

    async def delete(self) -> None:
        """What deleting the compute sets going, as far as the pass that finds no machine left."""
        await self.computes.delete(self.compute, (await self.computes.get(self.compute)).revision, "delete")
        await self.reconciler.compute(self.compute)

    async def delete_unannounced(self) -> None:
        """The compute as a daemon that answered for nothing left it: deleted, and nobody told."""
        await self.computes.delete(self.compute, (await self.computes.get(self.compute)).revision, "delete")
        await self.computes.apply(ComputeDeleted(compute=self.compute))

    async def tick(self) -> None:
        """What the daemon's clock offers on every turn, without the clock."""
        computes, tasks = await self.reconciler.unsettled()
        for compute_id in computes:
            self.bus.emit("compute.changed", compute_id=compute_id)
        for task_id in tasks:
            self.bus.emit("task.changed", task_id=task_id)

    async def quiet(self) -> None:
        """Until every wakeup emitted so far has run, and every wakeup those emitted in turn."""
        async with asyncio.timeout(5):
            while self.bus._running or self.bus._loose:
                await asyncio.sleep(0.01)

    async def said(self, task: str) -> list[str]:
        rows = await EventRow.select(EventRow.type).where(EventRow.task_id == task).order_by(EventRow.sequence)
        return [row["type"] for row in rows]


async def _daemon(tmp_path: Path) -> _Daemon:
    events = EventStore()
    computes, compute = await given(tmp_path / "skyward.sqlite", events=events)
    nodes, blobs = NodeStore(), BlobStore()
    tasks = TaskStore(computes, nodes, blobs, events)
    machines = Machines(computes, nodes, ProviderStore(), OfferCache(ProviderStore()), blobs, events)

    async def quiet(*_: object) -> None:
        pass

    runtimes = Runtimes(listener=lambda *_: None, output=quiet, sample=quiet, phase=quiet)
    wake = Wakeup()
    reconciler = Reconciler(computes, GenerationStore(computes), nodes, tasks, machines, events, wake)
    dispatcher = Dispatcher(computes, tasks, nodes, blobs, runtimes, wake)
    bus = ReconcilingEventEmitter(build_listeners(reconciler, dispatcher, machines, Connector(computes, nodes, runtimes, blobs)))
    wake.bind(bus.emit)
    return _Daemon(computes, tasks, runtimes, reconciler, bus, compute.id)
