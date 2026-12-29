"""Trying again, and who gets to say so.

An attempt that did not answer is not an outcome yet. The task's retry decision —
a ``(reason, attempt) -> bool`` of the user's — is asked on the side that holds the
reason: the worker for an exception, the daemon for a loss. Whichever side answers,
the daemon is the one that writes the next execution down and places it elsewhere.
"""

import asyncio
import json
import os
import sqlite3
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import casty
import msgspec
import pytest

import skyward.server.application.dispatcher as dispatcher_module
from skyward.core.function import Pending, function
from skyward.core.view import ComputeView, observe
from skyward.server.application.dispatcher import Dispatcher
from skyward.server.application.runtimes import Runtimes
from skyward.server.http.app import Wakeup
from skyward.server.persistence.computes import ComputeStore
from skyward.server.persistence.db import connect
from skyward.server.persistence.events import EventStore
from skyward.server.persistence.functions import BlobStore
from skyward.server.persistence.nodes import NodeStore
from skyward.server.persistence.tables import ComputeRow, EventRow, GenerationRow
from skyward.server.persistence.tasks import TaskStore
from skyward.shared import codec, frames, retry
from skyward.shared.errors import TaskFailedError, TaskIndeterminateError
from skyward.shared.events import TaskEvent
from skyward.shared.frames import Done, Failed, Lookup, Lost, Unknown
from skyward.shared.provider import Machine
from skyward.shared.schemas import Error, ExecutionState, Task, TaskCreate
from skyward.worker import ipc, worker
from tests.conftest import Workers, execution, given, hosting

pytestmark = pytest.mark.local


def never(reason: retry.Reason, attempt: int) -> bool:
    return False


def always(reason: retry.Reason, attempt: int) -> bool:
    return True


def broken(reason: retry.Reason, attempt: int) -> bool:
    raise RuntimeError("the decision itself is broken")


def _lookup(answer: bytes) -> Lookup:
    return msgspec.msgpack.decode(answer, type=Lookup)


finished = threading.Event()
"""What :func:`unfinished` waits for. Both at module level, so the function is pickled by reference: an event does not pickle."""


def unfinished() -> int:
    finished.wait(5)
    return 42


def answer() -> int:
    return 42


worker_loops: list[asyncio.AbstractEventLoop] = []
deciding_threads: list[int] = []


def through_the_loop(reason: retry.Reason, attempt: int) -> bool:
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), worker_loops[0]).result(timeout=2)
    deciding_threads.append(threading.get_ident())
    return True


def describe_the_decision() -> None:
    def by_default_it_tries_once_more_after_a_loss_and_never_after_an_exception() -> None:
        assert retry.decide(retry.default, retry.Lost("node_gone"), 1)
        assert not retry.decide(retry.default, retry.Lost("node_gone"), 2)
        assert not retry.decide(retry.default, ValueError("no"), 1)

    def none_is_no_retry_at_all() -> None:
        assert not retry.decide(None, retry.Lost("node_gone"), 1)

    def a_decision_that_raises_is_a_no() -> None:
        assert not retry.decide(broken, retry.Lost("node_gone"), 1)

    def one_that_always_says_yes_is_stopped_at_the_ceiling() -> None:
        assert retry.decide(always, ValueError("no"), retry.CEILING - 1)
        assert not retry.decide(always, ValueError("no"), retry.CEILING)


def describe_a_call() -> None:
    def inherits_the_pool_s_decision_unless_it_names_one() -> None:
        @function
        def plain() -> int:
            return 1

        @function(retry=never)
        def stubborn() -> int:
            return 1

        assert plain().retry is not None and not callable(plain().retry), "unset, so the pool decides"
        assert stubborn().retry is never
        assert plain().with_retry(None).retry is None


def describe_the_worker() -> None:
    @pytest.fixture
    def on_a_node(monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SKYWARD_NODE", "nod_test")
        monkeypatch.setenv("SKYWARD_COMPUTE", "cmp_test")
        monkeypatch.setenv("SKYWARD_RANK", "0")
        monkeypatch.setenv("SKYWARD_PEERS", "10.0.0.1")
        monkeypatch.setenv("SKYWARD_PLUGINS", "[]")
        monkeypatch.setattr(worker, "admission", asyncio.Semaphore(8), raising=False)

    def it_asks_the_decision_with_the_live_exception(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "MODE", "thread")
        monkeypatch.setattr(worker, "thread_pool", ThreadPoolExecutor(1), raising=False)

        def blow_up() -> None:
            raise ValueError("the function said no")

        def only_value_errors(reason: retry.Reason, attempt: int) -> bool:
            return isinstance(reason, ValueError) and attempt == 1

        arguments = codec.dumps(((), {}))

        async def scenario() -> tuple[object, object, object]:
            first = await worker.execute("tsk_1", codec.dumps(blow_up), arguments, codec.dumps(only_value_errors), 1)
            second = await worker.execute("tsk_2", codec.dumps(blow_up), arguments, codec.dumps(only_value_errors), 2)
            bare = await worker.execute("tsk_3", codec.dumps(blow_up), arguments)
            return first, second, bare

        first, second, bare = worker.asyncio.run(scenario())

        assert isinstance(first, Failed) and first.retry, "the decision saw the ValueError and the first attempt"
        assert isinstance(second, Failed) and not second.retry
        assert isinstance(bare, Failed) and not bare.retry, "no decision, no retry"

    def it_asks_inside_the_subprocess_too(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "MODE", "process")

        def blow_up() -> None:
            raise ValueError("the function said no")

        arguments = codec.dumps(((), {}))

        async def scenario() -> tuple[object, object]:
            with ipc.pool("process", reuse=True, workers=1) as pool:
                monkeypatch.setattr(worker, "subprocesses", pool)
                failed = await worker.execute("tsk_1", codec.dumps(blow_up), arguments, codec.dumps(always), 1)
                done = await worker.execute("tsk_2", codec.dumps(answer), arguments, codec.dumps(always), 1)
                return failed, done

        failed, done = worker.asyncio.run(scenario())

        assert isinstance(failed, Failed) and failed.retry
        assert isinstance(done, Done)

    async def it_answers_a_wait_for_an_attempt_once_the_attempt_is_over(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "MODE", "thread")
        monkeypatch.setattr(worker, "thread_pool", ThreadPoolExecutor(1), raising=False)
        finished.clear()

        try:
            async with hosting() as system:
                waited = execution(system, "exe_waited_on")
                await waited.ask(worker.Run(codec.dumps(unfinished), codec.dumps(((), {}))))
                assert "exe_waited_on" in worker.outcomes, "the handing over is answered once the worker holds the attempt"

                waiting = asyncio.create_task(waited.ask(worker.Result()))
                never = _lookup(await execution(system, "exe_never_sent").ask(worker.Result()))
                await asyncio.sleep(0.1)

                assert never == Unknown(), "an attempt the worker never had is answered at once"
                assert not waiting.done(), "an attempt still running is not answered yet"

                finished.set()
                async with asyncio.timeout(5):
                    answered = _lookup(await waiting)

            assert isinstance(answered, Done)
        finally:
            finished.set()

    async def it_says_an_attempt_is_not_done_once_it_held_the_question_long_enough(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """A wait is let go of before the ask's own deadline, and the attempt goes on without it."""
        monkeypatch.setattr(worker, "MODE", "thread")
        monkeypatch.setattr(worker, "thread_pool", ThreadPoolExecutor(1), raising=False)
        monkeypatch.setattr(worker, "HOLD", 0.2)
        finished.clear()

        try:
            async with hosting() as system:
                held = execution(system, "exe_held")
                await held.ask(worker.Run(codec.dumps(unfinished), codec.dumps(((), {}))))

                async with asyncio.timeout(5):
                    first = _lookup(await held.ask(worker.Result()))
                finished.set()
                async with asyncio.timeout(5):
                    while isinstance(second := _lookup(await held.ask(worker.Result())), frames.Pending):
                        pass

            assert first == frames.Pending()
            assert isinstance(second, Done), "the attempt ran on while nobody was waiting on it"
        finally:
            finished.set()

    async def it_takes_an_attempt_on_once_however_many_times_it_is_handed_over(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """A daemon that lost the answer to a handing over cannot tell whether it arrived, and sends the same one again."""
        ran: list[str] = []

        async def counted(id: str, code: bytes, args: bytes, decision: bytes = b"", attempt: int = 1) -> Done:
            ran.append(id)
            return Done(value=b"")

        monkeypatch.setattr(worker, "execute", counted)

        async with hosting() as system:
            twice = execution(system, "exe_twice")
            await twice.ask(worker.Run(b"", b""))
            await twice.ask(worker.Run(b"", b""))
            async with asyncio.timeout(5):
                answered = _lookup(await twice.ask(worker.Result()))

        assert isinstance(answered, Done)
        assert ran == ["exe_twice"]

    async def it_answers_a_wait_for_an_attempt_that_arrived_and_waits_for_a_slot(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "MODE", "thread")
        monkeypatch.setattr(worker, "thread_pool", ThreadPoolExecutor(1), raising=False)
        monkeypatch.setattr(worker, "admission", asyncio.Semaphore(1))
        arguments = codec.dumps(((), {}))
        finished.clear()

        try:
            async with hosting() as system:
                holding = execution(system, "exe_holding_the_slot")
                behind = execution(system, "exe_behind_it")
                await holding.ask(worker.Run(codec.dumps(unfinished), arguments))
                await behind.ask(worker.Run(codec.dumps(answer), arguments))

                waiting = asyncio.create_task(behind.ask(worker.Result()))
                await asyncio.sleep(0.1)
                assert not waiting.done(), "an attempt waiting for a slot is not one the worker never had"

                finished.set()
                async with asyncio.timeout(5):
                    answered = _lookup(await waiting)

            assert isinstance(answered, Done)
        finally:
            finished.set()

    async def it_answers_a_wait_with_a_loss_when_the_attempt_ends_without_an_outcome(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        async def breaks(id: str, code: bytes, args: bytes, decision: bytes = b"", attempt: int = 1) -> Done:
            entered.set()
            await release.wait()
            raise RuntimeError("execute itself broke")

        monkeypatch.setattr(worker, "execute", breaks)

        async with hosting() as system:
            broken = execution(system, "exe_broken")
            await broken.ask(worker.Run(b"", b""))
            async with asyncio.timeout(5):
                await entered.wait()

            waiting = asyncio.create_task(broken.ask(worker.Result()))
            await asyncio.sleep(0.1)
            assert not waiting.done(), "an attempt still running is not answered yet"

            release.set()
            async with asyncio.timeout(5):
                answered = _lookup(await waiting)

        assert isinstance(answered, Lost), "a wait on an attempt that ended without an outcome hears a loss"

    async def it_forgets_an_outcome_once_the_daemon_says_it_recorded_it(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "MODE", "thread")
        monkeypatch.setattr(worker, "thread_pool", ThreadPoolExecutor(1), raising=False)
        arguments = codec.dumps(((), {}))

        async with hosting() as system:
            for id in ("exe_recorded", "exe_kept"):
                await execution(system, id).ask(worker.Run(codec.dumps(answer), arguments))
                assert isinstance(_lookup(await execution(system, id).ask(worker.Result())), Done)

            await execution(system, "exe_next").ask(worker.Run(codec.dumps(answer), arguments, settled=("exe_recorded",)))

            assert "exe_recorded" not in worker.outcomes
            assert {"exe_kept", "exe_next"} <= worker.outcomes.keys(), "only what the daemon named is dropped"
            assert _lookup(await execution(system, "exe_recorded").ask(worker.Result())) == Unknown()

    async def it_drops_an_outcome_nobody_acknowledged_after_keep_seconds(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "MODE", "thread")
        monkeypatch.setattr(worker, "thread_pool", ThreadPoolExecutor(1), raising=False)
        monkeypatch.setattr(worker, "KEEP_SECONDS", 0.2)

        async with hosting() as system:
            unacknowledged = execution(system, "exe_unacknowledged")
            await unacknowledged.ask(worker.Run(codec.dumps(answer), codec.dumps(((), {}))))
            kept = _lookup(await unacknowledged.ask(worker.Result()))
            assert isinstance(kept, Done), "within its time it is still answered"

            async with asyncio.timeout(5):
                while "exe_unacknowledged" in worker.outcomes:
                    await asyncio.sleep(0.02)

            assert _lookup(await unacknowledged.ask(worker.Result())) == Unknown()

    def it_asks_the_decision_off_the_event_loop_thread(on_a_node: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "MODE", "thread")
        monkeypatch.setattr(worker, "thread_pool", ThreadPoolExecutor(1), raising=False)
        deciding_threads.clear()

        def blow_up() -> None:
            raise ValueError("the function said no")

        async def scenario() -> tuple[object, int]:
            worker_loops[:] = [asyncio.get_running_loop()]
            async with asyncio.timeout(10):
                failed = await worker.execute("tsk_loop", codec.dumps(blow_up), codec.dumps(((), {})), codec.dumps(through_the_loop), 1)
            return failed, threading.get_ident()

        failed, loop_thread = worker.asyncio.run(scenario())

        assert isinstance(failed, Failed) and failed.retry, "a decision that waits on the loop still answers"
        assert deciding_threads and loop_thread not in deciding_threads


class _Plane:
    """The daemon's stores over one compute, with its nodes ready and a task on one of them."""

    def __init__(
        self,
        tasks: TaskStore,
        nodes: NodeStore,
        blobs: BlobStore,
        events: EventStore,
        dispatcher: Dispatcher,
        runtimes: Runtimes,
        compute: str,
    ) -> None:
        self.tasks, self.nodes, self.blobs, self.events, self.dispatcher, self.compute = tasks, nodes, blobs, events, dispatcher, compute
        self.runtimes = runtimes
        self.woken: list[str] = []
        self.node_ids: tuple[str, ...] = ()

    async def submit(self, decision: retry.Retry | None) -> Task:
        sha = await self.blobs.store(codec.dumps(decision)) if decision else None
        task, _ = await self.tasks.submit(
            TaskCreate(compute=self.compute, function="f" * 64, dispatch="one", args_inline=b"args", retry=sha),
            idempotency_key=os.urandom(4).hex(),
        )
        await self.tasks.observe(task.executions[0].id, "started", node_id=self.node_ids[0])
        return await self.tasks.get(task.id)

    async def said(self, task: str) -> list[tuple[str, int]]:
        rows = await EventRow.select(EventRow.payload).where(EventRow.compute_id == self.compute).order_by(EventRow.sequence)
        events = [json.loads(row["payload"]) for row in rows]
        return [(event["state"], event["attempt"]) for event in events if event["type"] == "task.state" and event["task"] == task]


async def _plane(database: Path, machines: int = 2) -> _Plane:
    events = EventStore()
    computes, compute = await given(database, events=events)
    nodes, blobs = NodeStore(), BlobStore()
    tasks = TaskStore(computes, nodes, blobs, events)

    async def quiet(*_: object) -> None:
        pass

    runtimes = Runtimes(listener=lambda *_: None, output=quiet, sample=quiet, phase=quiet)
    plane = _Plane(tasks, nodes, blobs, events, Dispatcher(computes, tasks, nodes, blobs, runtimes, Wakeup()), runtimes, compute.id)

    ids = []
    for index in range(machines):
        node = await nodes.request(compute.id, compute.generation)
        await nodes.launched(node.id, Machine(id=f"m-{index}", state="running", host=f"10.0.0.{index}"))
        await nodes.observe(node.id, "connecting")
        await nodes.observe(node.id, "ready")
        ids.append(node.id)
    plane.node_ids = tuple(ids)
    return plane


def describe_the_daemon() -> None:
    def describe_when_an_attempt_is_lost() -> None:
        async def it_writes_the_next_one_down_and_says_so(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)
            first = task.executions[0]

            await plane.dispatcher._lost(task, first, RuntimeError("the worker no longer has it"), retry.Lost("worker_restarted", plane.node_ids[0]))

            task = await plane.tasks.get(task.id)
            assert task.state == "queued", "back in the queue, never indeterminate in between"
            assert [(e.ordinal, e.state, e.retry_of) for e in task.executions] == [(1, "indeterminate", None), (2, "created", first.id)]
            assert await plane.said(task.id) == [("started", 1), ("retrying", 2)]
            assert await plane.tasks.result(task.id, wait_seconds=0) is None, "a caller waiting on it keeps waiting"

        async def once_the_decision_says_no_it_is_indeterminate(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)
            await plane.dispatcher._lost(task, task.executions[0], RuntimeError("gone"), retry.Lost("node_gone", plane.node_ids[0]))
            task = await plane.tasks.get(task.id)
            second = task.executions[1]
            await plane.tasks.observe(second.id, "started", node_id=plane.node_ids[1])

            await plane.dispatcher._lost(task, second, RuntimeError("gone again"), retry.Lost("node_gone", plane.node_ids[1]))

            task = await plane.tasks.get(task.id)
            assert task.state == "indeterminate"
            assert await plane.said(task.id) == [("started", 1), ("retrying", 2), ("started", 2), ("indeterminate", 2)]
            with pytest.raises(TaskIndeterminateError):
                await plane.tasks.result(task.id, wait_seconds=0)

        async def a_task_with_no_decision_is_indeterminate_at_once(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(None)

            await plane.dispatcher._lost(task, task.executions[0], RuntimeError("gone"), retry.Lost("node_gone", plane.node_ids[0]))

            assert (await plane.tasks.get(task.id)).state == "indeterminate"
            assert await plane.said(task.id) == [("started", 1), ("indeterminate", 1)]

        async def a_decision_that_raises_counts_as_no(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(broken)

            await plane.dispatcher._lost(task, task.executions[0], RuntimeError("gone"), retry.Lost("node_gone", plane.node_ids[0]))

            assert (await plane.tasks.get(task.id)).state == "indeterminate"

    def describe_when_it_comes_back_to_an_attempt_in_flight() -> None:
        async def it_waits_for_a_node_it_has_not_picked_up_yet(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)
            plane.runtimes.open(plane.compute, "pypi", "a private key")

            await plane.dispatcher.task(task.id)

            task = await plane.tasks.get(task.id)
            assert [(e.ordinal, e.state) for e in task.executions] == [(1, "started")], "the node is ready, and its worker still owes the outcome"
            assert await plane.said(task.id) == [("started", 1)], "nothing past its start"

        async def it_waits_for_a_node_it_is_taking_hold_of_again(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)
            plane.runtimes.open(plane.compute, "pypi", "a private key")

            for state in ("connecting", "bootstrapping"):
                await plane.nodes.observe(plane.node_ids[0], state)
                await plane.dispatcher.task(task.id)

            task = await plane.tasks.get(task.id)
            assert [(e.ordinal, e.state) for e in task.executions] == [(1, "started")], "a node coming back after a restart has not gone away"
            assert await plane.said(task.id) == [("started", 1)], "nothing past its start"

        async def it_calls_the_attempt_lost_once_the_node_is(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)
            plane.runtimes.open(plane.compute, "pypi", "a private key")
            await plane.nodes.observe(plane.node_ids[0], "lost")

            await plane.dispatcher.task(task.id)

            task = await plane.tasks.get(task.id)
            assert [(e.ordinal, e.state) for e in task.executions] == [(1, "indeterminate"), (2, "created")]
            assert await plane.said(task.id) == [("started", 1), ("retrying", 2)]

    def describe_when_the_function_raised() -> None:
        async def the_worker_s_answer_is_what_counts(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)
            first = task.executions[0]

            await plane.dispatcher._settle(task, first, Failed(error="no", traceback="Traceback", retry=True), plane.node_ids[0])

            task = await plane.tasks.get(task.id)
            assert task.state == "queued"
            assert [(e.ordinal, e.state) for e in task.executions] == [(1, "failed"), (2, "created")]
            assert task.executions[0].error == Error(code="task_failed", message="no", retryable=False, details={"traceback": "Traceback"})
            assert await plane.said(task.id) == [("started", 1), ("retrying", 2)]

        async def and_by_default_it_is_no(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)

            await plane.dispatcher._settle(task, task.executions[0], Failed(error="no", traceback="Traceback"), plane.node_ids[0])

            assert (await plane.tasks.get(task.id)).state == "failed"
            assert await plane.said(task.id) == [("started", 1), ("failed", 1)]

    def describe_placing_the_next_attempt() -> None:
        async def it_prefers_a_node_other_than_the_one_that_lost_it(tmp_path: Path) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            task = await plane.submit(retry.default)
            await plane.dispatcher._lost(task, task.executions[0], RuntimeError("gone"), retry.Lost("worker_restarted", plane.node_ids[0]))
            task = await plane.tasks.get(task.id)
            second = task.executions[1]

            assert await plane.dispatcher._placement(task, second, plane.node_ids) == plane.node_ids[1]
            assert await plane.dispatcher._placement(task, second, (plane.node_ids[0],)) == plane.node_ids[0], "with nowhere else to go, it goes there"

    def describe_acknowledging_what_it_recorded() -> None:
        async def the_next_attempt_to_the_same_node_carries_the_recorded_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
            plane = await _plane(tmp_path / "skyward.sqlite")
            runtime = plane.runtimes.open(plane.compute, "pypi", "a private key")
            sent: list[tuple[str, str, tuple[str, ...]]] = []

            class Attempt:
                """The attempt's key on the worker, answering a handing over and then its outcome."""

                def __init__(self, node_id: str, id: str) -> None:
                    self.node_id, self.id = node_id, id

                async def ask(self, message: worker.ExecutionMessage) -> bytes | None:
                    match message:
                        case worker.Run(settled=settled):
                            sent.append((self.node_id, self.id, tuple(sorted(str(id) for id in settled))))
                            return None
                        case _:
                            return worker.encode(Done(value=b"42"))

            async def at(node_id: str, id: str) -> Attempt:
                return Attempt(node_id, id)

            async def linked(_: str) -> None:
                pass

            monkeypatch.setattr(runtime, "execution", at)
            monkeypatch.setattr(runtime, "linked", linked)
            code = await plane.blobs.store(codec.dumps(answer))

            async def attempt(node_id: str) -> str:
                task, _ = await plane.tasks.submit(
                    TaskCreate(compute=plane.compute, function=code, dispatch="one", args_inline=b"args"),
                    idempotency_key=os.urandom(4).hex(),
                )
                execution = task.executions[0]
                await plane.dispatcher._run(task, execution, runtime, node_id)
                assert (await plane.tasks.get(task.id)).state == "succeeded"
                return execution.id

            first_node, second_node = plane.node_ids
            first = await attempt(first_node)
            second = await attempt(first_node)
            elsewhere = await attempt(second_node)
            await attempt(first_node)

            assert sent == [
                (first_node, first, ()),
                (first_node, second, (first,)),
                (second_node, elsewhere, ()),
                (first_node, sent[3][1], (second,)),
            ], "each node hears only of its own recorded outcomes, and hears of each once"


def describe_a_compute_whose_workers_are_each_dialled_alone() -> None:
    async def it_starts_a_task_while_the_dial_to_another_node_is_stuck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An outage leaves every old node a dial that ends at its deadline, and the replacements must not queue behind them."""
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=2)
        old, new = plane.node_ids
        workers.stuck.add(old)
        workers.running.add(new)
        stranded, placed = await _queue(plane, 0), await _queue(plane, 1)

        async with asyncio.timeout(0.5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _in(plane, placed, "started"))

        assert old in workers.dials and await _in(plane, stranded, "dispatching")
        await plane.runtimes.close(plane.compute)

    async def it_starts_every_node_s_task_as_soon_as_its_own_dial_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=10)
        workers.latency = 0.15
        workers.running.update(plane.node_ids)
        tasks = [await _queue(plane, rank) for rank in range(10)]

        async with asyncio.timeout(0.6):
            await plane.dispatcher.resume(plane.compute)
            for task in tasks:
                await _until(lambda task=task: _in(plane, task, "started"))

        assert workers.peak == 10, "every dial was in flight at once"
        assert sorted(workers.dials) == sorted(plane.node_ids), "and each node was dialled once"
        await plane.runtimes.close(plane.compute)

    async def it_hands_an_attempt_over_once_however_many_passes_offer_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=2)
        workers.latency = 0.05
        workers.running.update(plane.node_ids)
        tasks = [await _queue(plane, rank) for rank in (0, 1)]

        async def offer() -> None:
            await asyncio.gather(
                *(plane.dispatcher.resume(plane.compute) for _ in range(5)),
                *(plane.dispatcher.task(task.id) for task in tasks for _ in range(5)),
            )

        async with asyncio.timeout(5):
            await offer()
            for task in tasks:
                await _until(lambda task=task: _in(plane, task, "started"))
            await offer()
            workers.running.clear()
            for task in tasks:
                await _until(lambda task=task: _in(plane, task, "succeeded"))

        assert sorted(workers.runs) == sorted((node_id, task.executions[0].id) for node_id, task in zip(plane.node_ids, tasks, strict=True))

    async def it_waits_for_the_same_attempt_across_a_dropped_link_while_others_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=2)
        monkeypatch.setattr(dispatcher_module, "RELINK", 0.02)
        dropping, steady = plane.node_ids
        workers.running.update(plane.node_ids)
        kept = await _queue(plane, 0)
        id = kept.executions[0].id

        async with asyncio.timeout(5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _now(workers.asked == [(dropping, id)]))

            workers.links[dropping].drop()
            other = await _queue(plane, 1)
            async with asyncio.timeout(0.5):
                await plane.dispatcher.resume(plane.compute)
                await _until(lambda: _in(plane, other, "started"))
            assert await _in(plane, kept, "started"), "a link that is down says nothing about the attempt behind it"

            workers.links[dropping].restore()
            await _until(lambda: _now(workers.asked.count((dropping, id)) == 2))
            workers.running.clear()
            await _until(lambda: _in(plane, kept, "succeeded"))
            await _until(lambda: _in(plane, other, "succeeded"))

        assert workers.runs == [(dropping, id), (steady, other.executions[0].id)], "the attempt was handed over once"
        assert [e.id for e in (await plane.tasks.get(kept.id)).executions] == [id]

    async def it_stops_waiting_at_once_when_the_node_is_let_go_of(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        monkeypatch.setattr(dispatcher_module, "RELINK", 30.0)
        (node_id,) = plane.node_ids
        workers.running.add(node_id)
        task = await _queue(plane, 0)
        runtime = plane.runtimes.holding(plane.compute)

        async with asyncio.timeout(5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _now(bool(workers.asked)))

        async with asyncio.timeout(0.5):
            await runtime.detach(node_id)
            await _until(lambda: _now(not runtime.dispatched))

        assert await _in(plane, task, "started"), "whether it went with its node is the store's to say"

    async def it_dials_again_for_an_attempt_whose_dial_timed_out_before_it_was_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Nothing ran, so there is no loss to ask a retry decision about, and a task that has none still gets its answer."""
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        monkeypatch.setattr(dispatcher_module, "RELINK", 0.01)
        workers.expiring.update({0, 1})
        task = await _queue(plane, 0, decision=None)

        async with asyncio.timeout(5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _in(plane, task, "succeeded"))

        assert len(workers.dials) == 3
        assert workers.runs == [(plane.node_ids[0], task.executions[0].id)]

    async def it_does_not_send_an_attempt_that_was_answered_for_while_it_was_dialling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        monkeypatch.setattr(dispatcher_module, "RELINK", 0.05)
        workers.expiring.add(0)
        task = await _queue(plane, 0)
        runtime = plane.runtimes.holding(plane.compute)

        async with asyncio.timeout(5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _now(bool(workers.dials)))
            await plane.tasks.observe(task.executions[0].id, "timed_out", stopping=True)
            await _until(lambda: _now(not runtime.dispatched))

        (execution,) = (await plane.tasks.get(task.id)).executions
        assert (execution.state, execution.stopping) == ("timed_out", False), "its verdict stands and its slot is free"
        assert workers.runs == []

    async def it_hands_over_again_an_attempt_its_client_was_stopped_before_sending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Another caller dials again between the attempt being addressed and being sent, while its start is written."""
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        (node_id,) = plane.node_ids
        runtime = plane.runtimes.holding(plane.compute)
        task = await _queue(plane, 0, decision=None)
        observe = plane.tasks.observe

        async def observed(execution_id: str, state: ExecutionState, node_id: str | None = None, result_sha256: str | None = None) -> bool:
            if state == "started" and node_id:
                await runtime._redial(node_id, await runtime.system(node_id))
            return await observe(execution_id, state, node_id=node_id, result_sha256=result_sha256)

        monkeypatch.setattr(plane.tasks, "observe", observed)

        async with asyncio.timeout(5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _in(plane, task, "succeeded"))

        assert workers.runs == [(node_id, task.executions[0].id)]
        assert [client.stopped for client in workers.clients] == [True, False]

    async def it_survives_a_node_let_go_of_while_it_asks_it_to_stop_an_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The sweep runs on the daemon's tick, which a cancellation escaping it would end for every compute."""
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        (node_id,) = plane.node_ids
        workers.stuck.add(node_id)
        task = await _queue(plane, 0, run_timeout=0.01)
        await plane.tasks.observe(task.executions[0].id, "started", node_id=node_id)
        await asyncio.sleep(0.02)

        async with asyncio.timeout(1):
            sweep = asyncio.create_task(plane.dispatcher.expire())
            await _until(lambda: _now(bool(workers.dials)))
            await plane.runtimes.detach(plane.compute, node_id)
            await sweep

        assert await _in(plane, task, "timed_out")

    async def it_asks_every_node_to_stop_its_attempt_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """One node that never answers costs a sweep its whole deadline, and a broadcast has an attempt on each."""
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=5)
        monkeypatch.setattr(dispatcher_module, "STOP_SECONDS", 0.2)
        workers.stuck.update(plane.node_ids)
        task, _ = await plane.tasks.submit(
            TaskCreate(compute=plane.compute, function="f" * 64, dispatch="all", args_inline=b"args"), idempotency_key="broadcast"
        )
        for attempt in task.executions:
            await plane.tasks.observe(attempt.id, "started", node_id=plane.node_ids[attempt.rank])
        await plane.tasks.cancel(task.id, idempotency_key="cancel")

        async with asyncio.timeout(0.7):
            await plane.dispatcher.task(task.id)

        assert set(workers.dials) == set(plane.node_ids)
        await plane.runtimes.close(plane.compute)

    async def it_asks_nothing_of_a_node_whose_link_is_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        (node_id,) = plane.node_ids
        workers.links[node_id].drop()

        await plane.dispatcher._stop(plane.compute, node_id, "exe_1")

        assert workers.dials == []

    async def it_gives_up_on_a_wedged_worker_and_lets_a_retry_land(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Repeated dial timeouts behind a live link free the slot instead of dialling forever."""
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=2)
        monkeypatch.setattr(dispatcher_module, "RELINK", 0.01)
        workers.expiring.update({0, 1, 2})
        decision = await plane.blobs.store(codec.dumps(retry.default))
        task = await _queue(plane, None, decision=decision)
        runtime = plane.runtimes.holding(plane.compute)

        async with asyncio.timeout(5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _now(not runtime.dispatched))
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _settled_to(plane, task, "succeeded"))
            await _until(lambda: _now(not runtime.dispatched))

        executions = (await plane.tasks.get(task.id)).executions
        assert [e.state for e in executions] == ["indeterminate", "succeeded"]
        assert all(not e.stopping for e in executions)
        assert len(workers.dials) == 4

    async def it_releases_a_wedged_attempt_that_expires_while_dialling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        monkeypatch.setattr(dispatcher_module, "RELINK", 0.01)
        workers.latency = 0.02
        workers.expiring.update(range(10))
        task = await _queue(plane, 0)
        runtime = plane.runtimes.holding(plane.compute)

        async with asyncio.timeout(2):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _now(bool(workers.dials)))
            await plane.tasks.observe(task.executions[0].id, "timed_out", stopping=True)
            await _until(lambda: _now(not runtime.dispatched))

        (execution,) = (await plane.tasks.get(task.id)).executions
        assert (execution.state, execution.stopping) == ("timed_out", False)
        assert workers.runs == []
        assert len(workers.dials) <= 2

    async def it_stops_dialling_a_wedged_worker_when_the_task_is_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        monkeypatch.setattr(dispatcher_module, "RELINK", 0.01)
        workers.latency = 0.02
        workers.expiring.update(range(10))
        task = await _queue(plane, 0)
        runtime = plane.runtimes.holding(plane.compute)

        async with asyncio.timeout(2):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _now(bool(workers.dials)))
            await plane.tasks.cancel(task.id, idempotency_key="cancel-wedged")
            await _until(lambda: _now(not runtime.dispatched))

        (execution,) = (await plane.tasks.get(task.id)).executions
        assert (execution.state, execution.stopping) == ("cancelled", False)
        assert workers.runs == []
        assert len(workers.dials) <= 2

    async def it_does_not_reattach_an_attempt_released_while_stop_was_in_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, _ = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        (node_id,) = plane.node_ids
        runtime = plane.runtimes.holding(plane.compute)
        task = await _queue(plane, 0)
        execution_id = task.executions[0].id
        await plane.tasks.observe(execution_id, "started", node_id=node_id)
        await plane.tasks.observe(execution_id, "timed_out", stopping=True)

        async def release_during_stop(_compute_id: str, _node_id: str, stopped_id: str) -> None:
            await plane.tasks.release(stopped_id)

        monkeypatch.setattr(plane.dispatcher, "_stop", release_during_stop)

        await plane.dispatcher.task(task.id)

        assert execution_id not in runtime.dispatched

    async def it_cancels_without_sending_when_client_stopped_after_cancel_requested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        plane, workers = await _standalone(tmp_path / "skyward.sqlite", monkeypatch, machines=1)
        (node_id,) = plane.node_ids
        runtime = plane.runtimes.holding(plane.compute)
        task = await _queue(plane, 0, decision=None)
        observe = plane.tasks.observe

        async def observed(execution_id: str, state: ExecutionState, node_id: str | None = None, result_sha256: str | None = None) -> bool:
            written = await observe(execution_id, state, node_id=node_id, result_sha256=result_sha256)
            if state == "started" and node_id:
                await plane.tasks.cancel(task.id, idempotency_key="cancel-before-send")
                await runtime._redial(node_id, await runtime.system(node_id))
            return written

        monkeypatch.setattr(plane.tasks, "observe", observed)

        async with asyncio.timeout(5):
            await plane.dispatcher.resume(plane.compute)
            await _until(lambda: _now(not runtime.dispatched))

        (execution,) = (await plane.tasks.get(task.id)).executions
        assert (execution.state, execution.stopping) == ("cancelled", False)
        assert workers.runs == []


async def _standalone(database: Path, monkeypatch: pytest.MonkeyPatch, machines: int) -> tuple[_Plane, Workers]:
    """The daemon over a compute with no cluster, holding every node of it with a worker behind each."""
    plane = await _plane(database, machines)
    workers = Workers()
    monkeypatch.setattr(casty, "Client", workers.client)
    runtime = plane.runtimes.open(plane.compute, "pypi", "a private key", cluster=False)
    for node_id in plane.node_ids:
        workers.join(runtime, node_id)
    return plane, workers


async def _queue(plane: _Plane, rank: int | None, decision: str | None | msgspec.UnsetType = msgspec.UNSET, run_timeout: float | None = None) -> Task:
    """A task waiting for the node at one rank, or any ready node when ``rank`` is ``None``."""
    code = await plane.blobs.store(codec.dumps(answer))
    task, _ = await plane.tasks.submit(
        TaskCreate(
            compute=plane.compute,
            function=code,
            dispatch="one",
            rank=rank,
            args_inline=b"args",
            retry=decision,
            run_timeout_seconds=run_timeout,
        ),
        idempotency_key=os.urandom(4).hex(),
    )
    return task


async def _in(plane: _Plane, task: Task, state: ExecutionState) -> bool:
    """Whether the task's only attempt is in that state."""
    return [execution.state for execution in (await plane.tasks.get(task.id)).executions] == [state]


async def _settled_to(plane: _Plane, task: Task, state: ExecutionState) -> bool:
    """Whether the task's latest attempt reached that state."""
    executions = (await plane.tasks.get(task.id)).executions
    return bool(executions) and executions[-1].state == state


async def _now(holds: bool) -> bool:
    return holds


async def _until(holds: Callable[[], Awaitable[bool]]) -> None:
    while not await holds():
        await asyncio.sleep(0.005)


def describe_the_client_s_view() -> None:
    def a_retrying_task_is_queued_again() -> None:
        view = observe(ComputeView(id="cmp_1"), TaskEvent(compute="cmp_1", task="tsk_1", state="started"))
        view = observe(view, TaskEvent(compute="cmp_1", task="tsk_1", state="retrying", attempt=2))

        assert [task.state for task in view.tasks] == ["queued"]

    def a_pending_call_starts_unset() -> None:
        assert Pending(fn=len, args=(), kwargs={}).retry is not None


OLD_TASKS = (
    'CREATE TABLE "tasks" ("id" VARCHAR(255) PRIMARY KEY NOT NULL DEFAULT \'\', "compute_id" VARCHAR(255) NOT NULL DEFAULT \'\', '
    '"generation" INTEGER NOT NULL DEFAULT 0, "function" VARCHAR(255) NOT NULL DEFAULT \'\', "args_sha256" VARCHAR(255) NOT NULL DEFAULT \'\', '
    '"dispatch" VARCHAR(255) NOT NULL DEFAULT \'\', "state" VARCHAR(255) NOT NULL DEFAULT \'\', "retry" JSONB NOT NULL DEFAULT \'{}\', '
    '"correlation_id" VARCHAR(255) DEFAULT null, "submitted_at" TIMESTAMPTZ NOT NULL DEFAULT current_timestamp, '
    '"deadline_at" TIMESTAMPTZ DEFAULT null, "result_sha256" VARCHAR(255) DEFAULT null, "finished_at" TIMESTAMPTZ DEFAULT null)'
)
"""The tasks table as a file written before the retry decision was a blob."""


def describe_a_file_written_under_the_old_vocabulary() -> None:
    async def it_still_opens_and_takes_tasks(tmp_path: Path) -> None:
        path = tmp_path / "skyward.sqlite"
        with sqlite3.connect(path) as old:
            old.execute(OLD_TASKS)
            old.execute("INSERT INTO tasks (id, compute_id, dispatch, state, retry) VALUES ('tsk_old', 'cmp_old', 'one', 'succeeded', '{}')")

        computes, compute = await given(path)
        tasks = TaskStore(computes, NodeStore(), BlobStore(), EventStore())
        fresh, _ = await tasks.submit(TaskCreate(compute=compute.id, function="f" * 64, dispatch="one", args_inline=b"args"), idempotency_key="k")

        assert (await tasks.get("tsk_old")).retry is None, "an old row has no decision, and says so"
        assert (await tasks.get(fresh.id)).retry == compute.spec.retry

    async def a_spec_holding_the_old_counters_is_mended_on_the_next_open(tmp_path: Path) -> None:
        database = tmp_path / "skyward.sqlite"
        computes, compute = await given(database)
        aged = "json_set(spec, '$.retry', json_object('safe_retries', 3, 'ambiguous_retries', 0))"
        await ComputeRow.raw(f"UPDATE computes SET spec = {aged}").run()
        await GenerationRow.raw(f"UPDATE generations SET spec = {aged}").run()
        await ComputeRow.raw("PRAGMA user_version = 0").run()

        await connect(database)

        mended = await ComputeStore(EventStore(), NodeStore()).get(compute.id)
        assert mended.spec.retry is None, "the counters nobody read are gone, and that reads as no decision"
        assert all(row["kind"] != "object" for row in await GenerationRow.raw("SELECT json_type(spec, '$.retry') AS kind FROM generations").run())


def describe_the_reason_a_caller_is_handed() -> None:
    async def it_is_the_ending_of_the_attempt_that_counts_not_of_one_a_retry_superseded(tmp_path: Path) -> None:
        plane = await _plane(tmp_path / "skyward.sqlite")
        task = await plane.submit(retry.default)
        gone = retry.Lost("node_gone", plane.node_ids[0])
        await plane.dispatcher._lost(task, task.executions[0], RuntimeError("node nod_gone went away while it held the task"), gone)
        again = next(e for e in (await plane.tasks.get(task.id)).executions if e.ordinal == 2)
        await plane.tasks.observe(again.id, "started", node_id=plane.node_ids[1])
        failure = Error(code="task_failed", message="no such host", retryable=False, details={"traceback": "Traceback: no such host"})
        await plane.tasks.observe(again.id, "failed", error=failure)

        with pytest.raises(TaskFailedError) as raised:
            await plane.tasks.result(task.id, wait_seconds=0)

        assert raised.value.message == "no such host"
        assert raised.value.details["traceback"] == "Traceback: no such host"
