"""How the workers of one compute find each other, and how the daemon finds them.

The workers form one casty cluster and the daemon is a client of it. The only
decision in that is which node opens the cluster rather than joining it, and the
rows cannot answer it: a machine gets its address when the provider hands it over,
not in rank order, so the lowest-ranked node with an address a second from now is
not the one it is right now. Deciding it twice is a compute with two clusters, each
holding some of the workers and neither reachable from the other — with the daemon
inside whichever one it dialled first.
"""

import asyncio
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import casty
import msgspec
import pytest

import skyward.server.application.runtimes as runtimes_module
from skyward.server.application.connector import Connector, _peers, _seeds
from skyward.server.application.mock import OFFER, SPEC
from skyward.server.application.runtimes import Runtime, Runtimes
from skyward.server.application.ssh import SshUnavailableError
from skyward.server.persistence.computes import ComputeStore, Infrastructure
from skyward.server.persistence.db import connect as database
from skyward.server.persistence.events import EventStore
from skyward.server.persistence.functions import BlobStore
from skyward.server.persistence.nodes import NodeStore
from skyward.shared.errors import ComputeNotConnectedError
from skyward.shared.provider import Machine
from skyward.shared.schemas import ComputeCreate, Node, NodeState
from skyward.worker import worker
from tests.conftest import Workers, machinery

pytestmark = pytest.mark.local


def describe_which_node_opens_the_cluster() -> None:
    def it_is_the_first_machine_the_daemon_takes_hold_of() -> None:
        runtime = _runtime()

        assert runtime.opens("nod_2", formed=False)

    def it_is_exactly_one_of_them_when_every_machine_connects_at_once() -> None:
        """A compute opens all of its machines together, and the answer is a door, not none.

        Asking whether this is the only machine here answers no for every one of
        fifteen connects a moment apart — each of the other fourteen has already
        claimed — and a compute where nobody opens the cluster is fifteen workers
        waiting out the seed timeout, dying and being started again.
        """
        runtime = _runtime()
        machines = tuple(f"nod_{rank}" for rank in range(15))
        for machine in machines:
            runtime.claim(machine)

        assert sum(runtime.opens(machine, formed=False) for machine in machines) == 1

    def it_is_still_the_same_machine_when_its_own_connect_asks_again() -> None:
        runtime = _runtime()
        runtime.claim("nod_2")

        assert runtime.opens("nod_2", formed=False)
        assert runtime.opens("nod_2", formed=False)

    def it_is_not_one_that_asks_after_the_door_was_given_to_another() -> None:
        runtime = _runtime()
        runtime.claim("nod_2")
        runtime.claim("nod_0")

        assert runtime.opens("nod_2", formed=False)
        assert not runtime.opens("nod_0", formed=False)

    def it_is_nobody_once_a_worker_is_up_to_knock_on() -> None:
        runtime = _runtime()
        runtime.track("nod_2", machinery("10.0.0.3", tunnel=40000))

        assert not runtime.opens("nod_0", formed=False)

    def it_is_nobody_on_a_compute_that_was_already_running_before_this_daemon() -> None:
        """A daemon that restarted holds nothing, and every machine looks like the first.

        The cluster is out there with fourteen workers in it, and the one node whose
        worker died is about to be started again — pointed at them, not told to open
        a second cluster of its own.
        """
        runtime = _runtime()
        runtime.claim("nod_2")

        assert not runtime.opens("nod_2", formed=True)

    def it_is_another_machine_when_the_one_that_was_given_the_door_never_opened_it() -> None:
        """Its connect died on the way, and a door nobody is standing in is not a door."""
        runtime = _runtime()
        runtime.claim("nod_2")
        assert runtime.opens("nod_2", formed=False)
        runtime.release("nod_2")

        runtime.claim("nod_0")

        assert runtime.opens("nod_0", formed=False)

    def it_is_every_machine_of_a_compute_that_has_no_cluster() -> None:
        """One worker per machine, each its own; nobody knocks on anybody."""
        runtime = _runtime(cluster=False)
        runtime.claim("nod_2")

        assert runtime.opens("nod_0", formed=False)


def describe_a_compute_whose_machines_all_connect_at_once() -> None:
    async def exactly_one_worker_is_started_to_open_the_cluster(tmp_path: Path) -> None:
        """Fifteen machines, ready together, taken hold of together.

        The shape a real compute arrives in, and the one neither the unit of the
        decision nor a two-container pool reproduces: every connect claims its machine
        before any of them gets as far as asking who opens the cluster. None opening it
        is fifteen workers waiting out the seed timeout; two is a compute split in
        half.
        """
        connector, nodes, started = await _connecting(tmp_path, machines=15)

        async with asyncio.TaskGroup() as connects:
            for node in nodes:
                connects.create_task(connector.connect(node.compute_id, node.id))

        assert len(started) == 15, "every machine was taken hold of"
        assert sum(not seeds for seeds in started.values()) == 1, "and exactly one of them was told to open the cluster"

    async def the_others_are_pointed_at_the_machine_that_opens_it(tmp_path: Path) -> None:
        connector, nodes, started = await _connecting(tmp_path, machines=15)

        async with asyncio.TaskGroup() as connects:
            for node in nodes:
                connects.create_task(connector.connect(node.compute_id, node.id))

        addresses = {node.id: node.address for node in nodes}
        door = next(f"{addresses[node_id]}:{worker.PORT}" for node_id, seeds in started.items() if not seeds)
        assert all(door in seeds for seeds in started.values() if seeds), "the door is in everybody else's seed list"


def describe_whom_a_worker_knocks_on() -> None:
    def it_knocks_on_nobody_when_it_is_the_one_opening_the_cluster() -> None:
        rows = (_row("nod_0", 0, "10.0.0.1"), _row("nod_2", 2, "10.0.0.3"))

        assert _seeds(rows, rows[1], opens=True) == ()

    def it_knocks_on_the_machine_that_opened_the_cluster_although_it_ranks_higher() -> None:
        """The split this is here to prevent.

        Rank 2 got its address first and opened the cluster. Rank 0 arrives two
        seconds later and is now the lowest-ranked node with an address — which used
        to be the whole rule, and made it open a second cluster of its own.
        """
        rows = (_row("nod_0", 0, "10.0.0.1"), _row("nod_2", 2, "10.0.0.3"))

        assert _seeds(rows, rows[0], opens=False) == (f"10.0.0.3:{worker.PORT}",)

    def it_knocks_on_every_live_machine_that_has_an_address_but_itself() -> None:
        rows = (_row("nod_0", 0, "10.0.0.1"), _row("nod_1", 1, "10.0.0.2"), _row("nod_2", 2, "10.0.0.3"))

        assert _seeds(rows, rows[1], opens=False) == (f"10.0.0.1:{worker.PORT}", f"10.0.0.3:{worker.PORT}")

    def it_leaves_out_a_machine_that_is_not_alive_and_one_with_no_address_yet() -> None:
        rows = (
            _row("nod_0", 0, "10.0.0.1", state="failed"),
            _row("nod_1", 1, None),
            _row("nod_2", 2, "10.0.0.3"),
            _row("nod_3", 3, "10.0.0.4"),
        )

        assert _seeds(rows, rows[3], opens=False) == (f"10.0.0.3:{worker.PORT}",)

    def it_knocks_on_nobody_when_there_is_nobody_left_to_knock_on() -> None:
        rows = (_row("nod_0", 0, "10.0.0.1", state="failed"), _row("nod_2", 2, "10.0.0.3"))

        assert _seeds(rows, rows[1], opens=False) == (), "somebody has to open it, and everyone else is gone"


def describe_the_world_a_worker_is_told_about() -> None:
    def it_is_every_live_machine_that_has_an_address_in_rank_order() -> None:
        rows = (_row("nod_2", 2, "10.0.0.3"), _row("nod_0", 0, "10.0.0.1"), _row("nod_1", 1, None))

        assert _peers(rows) == ("10.0.0.1", "10.0.0.3")


def describe_a_client_that_dialled_the_wrong_cluster() -> None:
    async def it_dials_again_when_a_worker_that_is_up_is_not_in_its_view(monkeypatch: pytest.MonkeyPatch) -> None:
        """What a split leaves behind: the daemon inside the cluster of one.

        Without another dial the miss is permanent — the client is built once and
        kept — and every task placed on the other fourteen machines dies waiting for
        a member that this client is never going to see.
        """
        runtime, dialled = await _dialling(monkeypatch, ("10.0.0.1",), ("10.0.0.1", "10.0.0.2"))

        found = await runtime.member("nod_1")

        assert found.node.address == f"10.0.0.2:{worker.PORT}"
        assert dialled[0].closed, "the client that saw the wrong cluster is dropped, not kept beside the new one"

    async def it_dials_again_only_once_for_a_worker_that_is_in_no_cluster_at_all(monkeypatch: pytest.MonkeyPatch) -> None:
        """A dropped client takes every ask riding it with it, so a dead worker gets one and no more.

        The second attempt placed on that node finds the same absence, and dialling
        again over it would cost the compute every function running on every other
        machine, over and over, to learn the same thing.
        """
        runtime, dialled = await _dialling(monkeypatch, ("10.0.0.1",), ("10.0.0.1",))

        for _ in range(2):
            with pytest.raises(ComputeNotConnectedError):
                await runtime.member("nod_1")

        assert len(dialled) == 2, "one dial to find out, and none after that"

    async def it_does_not_redial_the_shared_client_when_a_detached_node_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, dialled = await _dialling(monkeypatch, ("10.0.0.1",), ("10.0.0.1",))
        monkeypatch.setattr(runtimes_module, "MEMBERSHIP", 5.0)
        waiting = asyncio.create_task(runtime.member("nod_1"))
        await asyncio.sleep(0.02)

        async with asyncio.timeout(0.5):
            await runtime.detach("nod_1")
            with pytest.raises(SshUnavailableError):
                await waiting

        assert len(dialled) == 1
        assert not dialled[0].closed


def describe_a_compute_whose_workers_are_each_dialled_alone() -> None:
    async def it_reaches_a_worker_while_another_node_s_never_answers(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_old", "nod_new")
        workers.stuck.add("nod_old")
        stuck = asyncio.create_task(runtime.member("nod_old"))
        await _dialled(workers, "nod_old")

        async with asyncio.timeout(0.5):
            await runtime.member("nod_new")

        assert not stuck.done()
        await runtime.close()

    async def it_dials_once_for_everybody_who_needs_the_same_worker(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_0")
        workers.latency = 0.05

        clients = await asyncio.gather(*(runtime.system("nod_0") for _ in range(5)))

        assert workers.dials == ["nod_0"]
        assert len(set(map(id, clients))) == 1

    async def it_goes_on_dialling_for_the_others_when_one_who_waited_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_0")
        workers.latency = 0.1
        first, second = (asyncio.create_task(runtime.system("nod_0")) for _ in range(2))
        await _dialled(workers, "nod_0")

        first.cancel()
        await second

        assert first.cancelled()
        assert workers.dials == ["nod_0"]

    async def it_asks_for_the_client_once_to_address_an_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, _ = _standalone(monkeypatch, "nod_0")
        dialling, asked = runtime.system, list[str | None]()

        async def system(node_id: str | None = None) -> casty.Client:
            asked.append(node_id)
            return await dialling(node_id)

        monkeypatch.setattr(runtime, "system", system)

        await runtime.execution("nod_0", "exe_1")

        assert asked == ["nod_0"]

    async def it_addresses_an_attempt_through_the_client_that_found_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
        """The dial that answers a miss drops the client before it, and an ask through that one goes nowhere."""
        runtime, workers = _standalone(monkeypatch, "nod_0")
        workers.missing["nod_0"] = 1

        attempt = await runtime.execution("nod_0", "exe_1")
        await attempt.ask(worker.Run(b"", b""))

        assert [client.stopped for client in workers.clients] == [True, False]
        assert workers.runs == [("nod_0", "exe_1")]

    async def it_forgets_only_the_node_it_dials_again(monkeypatch: pytest.MonkeyPatch) -> None:
        """A node already dialled again over is not owed another dial because a different node was."""
        runtime, workers = _standalone(monkeypatch, "nod_a", "nod_b")
        workers.missing.update({"nod_a": 9, "nod_b": 9})

        for node_id in ("nod_b", "nod_a", "nod_b"):
            with pytest.raises(ComputeNotConnectedError):
                await runtime.member(node_id)

        assert workers.dials == ["nod_b", "nod_b", "nod_a", "nod_a"]

    async def it_replaces_a_client_once_for_everybody_who_missed_on_it(monkeypatch: pytest.MonkeyPatch) -> None:
        """The second to miss does so after the first has the new client, which every ask since then is riding."""
        runtime, workers = _standalone(monkeypatch, "nod_0")
        monkeypatch.setattr(runtimes_module, "MEMBERSHIP", 0.1)
        workers.missing["nod_0"] = 1

        first = asyncio.create_task(runtime.member("nod_0"))
        await _dialled(workers, "nod_0")
        await asyncio.sleep(0.03)
        second = asyncio.create_task(runtime.member("nod_0"))
        await asyncio.gather(first, second)

        assert workers.dials == ["nod_0", "nod_0"]
        assert [client.stopped for client in workers.clients] == [True, False]

    async def it_calls_a_client_replaced_under_whoever_was_watching_it_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_0")
        monkeypatch.setattr(runtimes_module, "MEMBERSHIP", 30.0)
        workers.missing["nod_0"] = 1
        watching = asyncio.create_task(runtime.member("nod_0"))
        await _dialled(workers, "nod_0")
        stale = await runtime.system("nod_0")

        await runtime._redial("nod_0", stale)

        async with asyncio.timeout(1):
            with pytest.raises(casty.Unavailable):
                await watching

    async def it_still_owes_a_node_its_other_dial_when_that_dial_timed_out(monkeypatch: pytest.MonkeyPatch) -> None:
        """A dial that ended at its deadline did not look for the worker, so the next caller may still dial again over it."""
        runtime, workers = _standalone(monkeypatch, "nod_0")
        workers.missing["nod_0"] = 2
        workers.expiring.add(1)

        with pytest.raises(TimeoutError):
            await runtime.member("nod_0")
        await runtime.member("nod_0")

        assert len(workers.dials) == 4, "missed, timed out, missed, found"

    def describe_when_a_node_is_let_go_of() -> None:
        async def it_ends_the_dial_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
            runtime, workers = _standalone(monkeypatch, "nod_old")
            workers.stuck.add("nod_old")
            waiting = asyncio.create_task(runtime.member("nod_old"))
            await _dialled(workers, "nod_old")

            async with asyncio.timeout(0.1):
                await runtime.detach("nod_old")
                with pytest.raises(SshUnavailableError):
                    await waiting

            assert workers.dialling == 0

        async def it_stops_a_client_whose_handshake_landed_as_its_dial_was_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
            runtime, workers = _standalone(monkeypatch, "nod_old")
            workers.landing.add("nod_old")
            waiting = asyncio.create_task(runtime.member("nod_old"))
            await _dialled(workers, "nod_old")

            await runtime.detach("nod_old")
            with pytest.raises(SshUnavailableError):
                await waiting

            assert [client.gone for client in workers.clients] == [True]
            assert not runtime._systems

        async def it_stops_that_client_even_if_the_compute_closes_meanwhile(monkeypatch: pytest.MonkeyPatch) -> None:
            runtime, workers = _standalone(monkeypatch, "nod_old")
            workers.landing.add("nod_old")
            workers.closing = 0.05
            waiting = asyncio.create_task(runtime.member("nod_old"))
            await _dialled(workers, "nod_old")

            await runtime.detach("nod_old")
            with pytest.raises(SshUnavailableError):
                async with asyncio.timeout(1):
                    await asyncio.gather(waiting, runtime.close())

            async with asyncio.timeout(1):
                while not workers.clients[0].gone:
                    await asyncio.sleep(0.005)

        async def it_keeps_no_client_whose_node_went_away_while_it_was_dialled(monkeypatch: pytest.MonkeyPatch) -> None:
            """The channel gave up on its own, so nobody cancelled the dial and its handshake went through."""
            runtime, workers = _standalone(monkeypatch, "nod_old")
            workers.latency = 0.05
            waiting = asyncio.create_task(runtime.member("nod_old"))
            await _dialled(workers, "nod_old")

            await workers.links["nod_old"].close()
            with pytest.raises(SshUnavailableError):
                await waiting

            assert [client.gone for client in workers.clients] == [True]
            assert not runtime._systems

        async def it_refuses_whoever_asks_for_it_afterwards_without_a_dial(monkeypatch: pytest.MonkeyPatch) -> None:
            runtime, workers = _standalone(monkeypatch, "nod_old")
            await runtime.detach("nod_old")

            async with asyncio.timeout(0.05):
                for asking in (runtime.system, runtime.member, runtime.control):
                    with pytest.raises(SshUnavailableError):
                        await asking("nod_old")

            assert workers.dials == []

        async def it_ends_a_wait_for_a_worker_that_is_not_in_view(monkeypatch: pytest.MonkeyPatch) -> None:
            runtime, workers = _standalone(monkeypatch, "nod_old")
            monkeypatch.setattr(runtimes_module, "MEMBERSHIP", 30.0)
            workers.missing["nod_old"] = 9
            waiting = asyncio.create_task(runtime.member("nod_old"))
            await _dialled(workers, "nod_old")

            await runtime.detach("nod_old")
            async with asyncio.timeout(0.5):
                with pytest.raises(SshUnavailableError):
                    await waiting

            assert workers.dials == ["nod_old"], "a node that is gone is not dialled again"

    async def it_ends_every_dial_in_flight_when_the_compute_closes(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_0", "nod_1")
        workers.stuck.update({"nod_0", "nod_1"})
        waiting = [asyncio.create_task(runtime.member(node_id)) for node_id in ("nod_0", "nod_1")]
        await _dialled(workers, "nod_0", "nod_1")

        async with asyncio.timeout(0.5):
            await runtime.close()
            outcomes = await asyncio.gather(*waiting, return_exceptions=True)

        assert [type(outcome) for outcome in outcomes] == [SshUnavailableError, SshUnavailableError]
        assert workers.dialling == 0

    async def it_dials_nobody_once_the_compute_is_closing(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_0", "nod_1")
        await runtime.system("nod_0")
        workers.closing = 0.05
        closing = asyncio.create_task(runtime.close())
        async with asyncio.timeout(1):
            while not workers.clients[0].stopped:
                await asyncio.sleep(0)

            with pytest.raises(SshUnavailableError):
                await runtime.system("nod_1")
            await closing

        assert workers.dials == ["nod_0"]
        assert [client.gone for client in workers.clients] == [True]
        assert not runtime._systems

    async def it_does_not_start_a_node_when_the_runtime_closes_while_resolving_source(monkeypatch: pytest.MonkeyPatch) -> None:
        runtimes = Runtimes(lambda *_: None, _quiet, _quiet, _quiet)
        runtime = runtimes.open("cmp_test", "pypi", "key", cluster=False)
        resolving, release = asyncio.Event(), asyncio.Event()

        async def source() -> object:
            resolving.set()
            await release.wait()
            return object()

        monkeypatch.setattr(runtime, "source", source)
        starting = asyncio.create_task(
            runtimes.start(
                runtime,
                "nod_0",
                Machine(id="m-0", state="running", host="10.0.0.1", private_host="10.0.0.1"),
                SPEC.image,
                rank=0,
                peers=("10.0.0.1",),
                seeds=(),
                concurrency=1,
                plugins=(),
            )
        )

        async with asyncio.timeout(1):
            await resolving.wait()
            await runtimes.close("cmp_test")
            release.set()
            await starting

        assert runtime.closed
        assert runtime.nodes == {}


def describe_telling_a_worker_the_compute_was_resized() -> None:
    peers = ("10.0.0.1", "10.0.0.2")

    async def it_waits_for_a_link_that_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_0")
        workers.links["nod_0"].drop()

        await runtime.retopology("nod_0", peers)
        assert runtime.ready == ("nod_0",) and workers.dials == []
        assert runtime.nodes["nod_0"].peers != peers

        workers.links["nod_0"].restore()
        await runtime.retopology("nod_0", peers)
        assert runtime.nodes["nod_0"].peers == peers

    async def it_tells_it_again_on_the_next_pass_when_it_was_not_reached(monkeypatch: pytest.MonkeyPatch) -> None:
        runtime, workers = _standalone(monkeypatch, "nod_0")
        workers.expiring.add(0)

        await runtime.retopology("nod_0", peers)
        assert runtime.nodes["nod_0"].peers != peers

        await runtime.retopology("nod_0", peers)
        assert runtime.nodes["nod_0"].peers == peers


class _Recording(Runtimes):
    """The runtimes with the machine taken out: what each node would be started with, and no SSH."""

    def __init__(self, started: dict[str, tuple[str, ...]]) -> None:
        super().__init__(lambda *_: None, _quiet, _quiet, _quiet)
        self._started = started

    async def start(self, runtime: Runtime, node_id: str, machine: Machine, **built: object) -> None:
        self._started[node_id] = built["seeds"]  # type: ignore[assignment]
        runtime.track(node_id, machinery(machine.host or ""))


class _View:
    """A casty client that sees whichever cluster it was dialled into."""

    def __init__(self, members: Sequence[str]) -> None:
        self.members = tuple(
            casty.Member(node=casty.NodeId(address=f"{addr}:{worker.PORT}", incarnation=uuid.uuid4()), status="alive", types=frozenset())
            for addr in members
        )
        self.closed = False

    async def __aenter__(self) -> "_View":
        return self

    async def __aexit__(self, *_: object) -> None:
        self.closed = True


def _runtime(cluster: bool = True) -> Runtime:
    return Runtime("cmp_test", "auto", "key", cluster)


async def _quiet(*_: object) -> None:
    pass


def _row(node_id: str, rank: int, address: str | None, state: NodeState = "ready") -> Node:
    return Node(
        id=node_id,
        compute_id="cmp_test",
        generation=1,
        rank=rank,
        revision=1,
        desired="present",
        state=state,
        provider_binding={},
        created_at=datetime.now(UTC),
        address=address,
    )


def _standalone(monkeypatch: pytest.MonkeyPatch, *node_ids: str) -> tuple[Runtime, Workers]:
    """A runtime with no cluster, holding the nodes named, each ready and with a worker of its own."""
    workers = Workers()
    monkeypatch.setattr(casty, "Client", workers.client)
    monkeypatch.setattr(runtimes_module, "MEMBERSHIP", 0.05)
    runtime = _runtime(cluster=False)
    for node_id in node_ids:
        workers.join(runtime, node_id)
    return runtime, workers


async def _dialled(workers: Workers, *node_ids: str) -> None:
    """Until every node named has been dialled."""
    async with asyncio.timeout(5):
        while not set(node_ids) <= set(workers.dials):
            await asyncio.sleep(0)


async def _connecting(tmp_path: Path, machines: int) -> tuple[Connector, tuple[Node, ...], dict[str, tuple[str, ...]]]:
    """A connector over a compute whose machines all have an address, and nothing up yet.

    The dict it comes back with is the one thing any of this is about: the seeds each
    worker would have been started with, by node id.
    """
    await database(tmp_path / "skyward.sqlite")
    blobs = BlobStore()
    image = msgspec.structs.replace(SPEC.image, includes_sha256=await blobs.store(b"the code the caller sent from its own machine"))
    computes = ComputeStore(EventStore(), NodeStore())
    compute, _ = await computes.create(ComputeCreate(spec=msgspec.structs.replace(SPEC, image=image)), idempotency_key="cluster")
    await computes.bind(compute.id, Infrastructure(offer=OFFER, private_key="key", binding={"skyward_cluster": True}))

    nodes = NodeStore()
    for rank in range(machines):
        requested = await nodes.request(compute.id, generation=1)
        address = f"10.0.0.{rank + 1}"
        await nodes.reachable(requested.id, Machine(id=f"m-{rank}", state="running", host=address, private_host=address))

    started: dict[str, tuple[str, ...]] = {}
    return Connector(computes, nodes, _Recording(started), blobs), await nodes.of(compute.id), started


async def _dialling(monkeypatch: pytest.MonkeyPatch, *clusters: Sequence[str]) -> tuple[Runtime, list[_View]]:
    """A runtime holding two ready nodes, seeing a different cluster on each dial.

    The list that comes back holds the clients it actually built, in the order it
    built them — the last cluster answers every dial after the ones listed.
    """
    views = iter([_View(members) for members in clusters])
    dialled: list[_View] = []

    def client(**_: object) -> _View:
        match next(views, None):
            case None:
                dialled.append(dialled[-1])
            case view:
                dialled.append(view)
        return dialled[-1]

    monkeypatch.setattr(casty, "Client", client)
    monkeypatch.setattr(runtimes_module, "MEMBERSHIP", 0.05)

    runtime = _runtime()
    for index, address in enumerate(("10.0.0.1", "10.0.0.2")):
        runtime.track(f"nod_{index}", machinery(address, tunnel=40000 + index))
    return runtime, dialled

