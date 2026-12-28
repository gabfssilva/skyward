"""What the feature tests run against: containers on this machine, and nothing else.

The daemon is a real one — uvicorn in a process of its own, one per xdist worker —
because that is the deployment where everything can reach it: the pools in this
process, and the ``sky`` command run as a shell would run it. An embedded daemon
would tie the compute's SSH connections to this process, and a CLI subprocess
could never reach them.

The pool is the expensive thing — a container, an sshd, a bootstrap and a wheel per
node — so :func:`pool` builds two of them once for the whole session and every
feature that fits two CPU nodes shares them. The files that share it are pinned to
one xdist worker (``xdist_group("pool")``), because a session fixture is per worker
and an unpinned group would buy a pool per core.

A feature that is *about* the pool — an image, a plugin, an elastic range, an
attachment — asks :func:`compute` for its own and pays for it.
"""

import asyncio
import json
import socket
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import casty
import httpx
import msgspec
import pytest

import skyward as sky
from skyward.api.v1 import ComputeResource, NodeResource
from skyward.core.client import Client
from skyward.server.application.mock import SPEC
from skyward.server.application.node import Node as Machinery
from skyward.server.application.runtimes import Runtime
from skyward.server.application.source import Source
from skyward.server.application.ssh import SshChannel, SshUnavailableError
from skyward.server.persistence.computes import ComputeStore
from skyward.server.persistence.db import connect
from skyward.server.persistence.events import EventStore
from skyward.server.persistence.nodes import NodeStore
from skyward.shared.frames import Done, Unknown
from skyward.shared.observability import LogFile, logger
from skyward.shared.provider import Machine
from skyward.shared.schemas import Compute, ComputeCreate, Image, PluginRef
from skyward.worker import worker

PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
"""The node's interpreter is the one running the tests.

A task crosses the wire as cloudpickle, which is bytecode, and bytecode does not
survive a change of minor version. A 3.12 client against a 3.13 node does not
fail on the payload — the worker dies unpickling it, and the client sees the
connection drop. Any test that builds an image of its own pins this too.
"""

IMAGE = sky.Image(python=PYTHON, skyward="local")
"""The wheel comes from this checkout, so a test runs against the code under it."""

DEFAULT_EXECUTOR = sky.Executor()
DEFAULT_OPTIONS = sky.Options()


SKY = Path(sys.executable).parent / "sky"


@dataclass(frozen=True, slots=True)
class Ran:
    """What the shell would have seen."""

    code: int
    out: str
    err: str


def cli(*tokens: str, stdin: str | None = None) -> Ran:
    """Run the ``sky`` command in a process of its own, as a shell does."""
    done = subprocess.run([str(SKY), *tokens], input=stdin, capture_output=True, text=True, timeout=180, check=False)
    return Ran(done.returncode, done.stdout, done.stderr)


def rows(*tokens: str) -> Any:
    """The same, asking for json so the answer can be read rather than matched."""
    ran = cli(*tokens, "--output", "json")
    assert ran.code == 0, f"sky {' '.join(tokens)} left with {ran.code}: {ran.err.strip()}"
    return json.loads(ran.out)


class Build(Protocol):
    """A pool built to order — the knobs a feature test is allowed to turn."""

    def __call__(
        self,
        *,
        nodes: int | tuple[int, int] | sky.Nodes = 1,
        image: sky.Image = ...,
        plugins: Sequence[sky.plugins.Plugin] = (),
        executor: sky.Executor = ...,
        options: sky.Options = ...,
        ports: Sequence[sky.Port] = (),
        name: str | None = None,
        delete_on_exit: bool = True,
        callbacks: Sequence[sky.EventCallback] = (),
    ) -> sky.Compute: ...


@pytest.fixture(scope="session")
def shared_database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Where this worker's daemon keeps its state."""
    return tmp_path_factory.mktemp("shared") / "skyward.sqlite"


@contextmanager
def serving(database: Path, log: Path, port: int | None = None) -> Iterator[str]:
    """A daemon on ``port``, or a free one, for as long as the block lasts.

    The CLI has no embedded transport, so every command in a test needs one of
    these — there is no database a test can hand ``sky`` instead of a daemon.
    """
    if port is None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

    url = f"http://127.0.0.1:{port}"
    sink = log.open("wb")
    process = subprocess.Popen(
        [str(SKY), "server", "start", "--foreground", "--port", str(port), "--database", str(database)],
        stdout=sink,
        stderr=sink,
    )

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/v1/health/ready", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        process.terminate()
        raise RuntimeError("the daemon never answered /health")

    try:
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="session")
def daemon(shared_database: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A real daemon on a port of its own, serving this worker's computes."""
    with serving(shared_database, tmp_path_factory.mktemp("daemon") / "daemon.log") as url:
        yield url


@pytest.fixture(scope="session")
def pool(daemon: str) -> Iterator[sky.Compute]:
    with sky.Compute(
        provider=sky.Container(),
        nodes=2,
        cpus=1,
        memory_gb=1,
        image=IMAGE,
        name="shared",
        url=daemon,
    ) as pool:
        yield pool


@pytest.fixture
def alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A daemon of this test's own, never one somebody else started."""
    monkeypatch.delenv("SKYWARD_URL", raising=False)
    with serving(tmp_path / "skyward.sqlite", tmp_path / "daemon.log") as url:
        yield url


@pytest.fixture
def compute(daemon: str) -> Build:
    """Built-to-order pools live on the same daemon the session pool does."""

    def build(
        *,
        nodes: int | tuple[int, int] | sky.Nodes = 1,
        image: sky.Image = IMAGE,
        plugins: Sequence[sky.plugins.Plugin] = (),
        executor: sky.Executor = DEFAULT_EXECUTOR,
        options: sky.Options = DEFAULT_OPTIONS,
        ports: Sequence[sky.Port] = (),
        name: str | None = None,
        delete_on_exit: bool = True,
        callbacks: Sequence[sky.EventCallback] = (),
    ) -> sky.Compute:
        return sky.Compute(
            provider=sky.Container(),
            nodes=nodes,
            cpus=1,
            memory_gb=1,
            image=image,
            plugins=list(plugins),
            executor=executor,
            options=options,
            ports=list(ports),
            name=name,
            delete_on_exit=delete_on_exit,
            callbacks=callbacks,
            url=daemon,
        )

    return build


async def given(database: Path, *plugins: str, events: EventStore | None = None) -> tuple[ComputeStore, Compute]:
    """A compute in a database of this test's own, carrying the plugins named."""
    await connect(database)
    store = ComputeStore(events or EventStore(), NodeStore())
    spec = msgspec.structs.replace(SPEC, plugins=tuple(PluginRef(kind=kind) for kind in plugins))
    compute, _ = await store.create(ComputeCreate(spec=spec), idempotency_key="given")
    return store, compute


@asynccontextmanager
async def hosting() -> AsyncIterator[casty.ActorSystem]:
    """A node on its own, hosting the worker's actors. A pinned key needs a cluster, so it binds a loopback port."""
    async with casty.ActorSystem(cluster=casty.Cluster(bind="127.0.0.1:0")) as system:
        yield system


def execution(system: casty.ActorSystem, id: str) -> casty.Ref[worker.ExecutionMessage]:
    """The key one attempt lives at, on that node."""
    return system.ref(worker.execution, id, at=system.node)


class Link(SshChannel):
    """An SSH link to a machine nobody dials: up from the start, down while it is dropped, gone once closed."""

    def __init__(self) -> None:
        super().__init__("127.0.0.1")
        self._up.set()

    @property
    def connected(self) -> bool:
        return self._up.is_set() and not self.closed

    async def ready(self) -> None:
        await self._up.wait()
        if self.closed:
            raise SshUnavailableError("channel closed")

    def drop(self) -> None:
        self._up.clear()

    def restore(self) -> None:
        self._up.set()


class Workers:
    """The workers of a standalone compute, each behind the tunnel to its node, and the casty clients that dial them.

    The clients behave as casty's do where it matters to whoever dials: entering one
    waits for its worker, stopping one that never started raises, one that was stopped
    refuses whatever is asked through it afterwards, and an ask already on its way is
    unavailable.
    """

    def __init__(self) -> None:
        self.links: dict[str, Link] = {}
        self.dials: list[str] = []
        """The node each dial went to, in order. An address that is no node's tunnel is recorded as it is."""
        self.clients: list[WorkerClient] = []
        self.runs: list[tuple[str, str]] = []
        """Every handing over a worker took, as (node, execution)."""
        self.asked: list[tuple[str, str]] = []
        """Every wait for an outcome a worker took, as (node, execution)."""
        self.stuck: set[str] = set()
        """Nodes whose worker never answers a dial."""
        self.landing: set[str] = set()
        """Nodes whose handshake is done, and whose dial is cancelled before it hears so."""
        self.missing: Counter[str] = Counter()
        """How many more dials of a node find a view its worker is not in."""
        self.running: set[str] = set()
        """Nodes whose worker has not finished what it was handed."""
        self.expiring: set[int] = set()
        """Which dials end at their deadline, by their place in :attr:`dials`, the first being 0."""
        self.latency = 0.0
        self.closing = 0.0
        """How long a client takes to stop."""
        self.dialling = 0
        self.peak = 0
        """The most dials that were in flight at once."""
        self._tunnels: dict[str, str] = {}

    def join(self, runtime: Runtime, node_id: str) -> None:
        """Put one ready node, with its worker up, into a runtime."""
        index = len(self.links)
        node = machinery(f"10.0.0.{index + 1}", tunnel=40000 + index)
        self.links[node_id] = node._ssh = Link()
        self._tunnels[f"127.0.0.1:{node.tunnel}"] = node_id
        runtime.track(node_id, node)

    def client(self, *, seeds: tuple[str, ...], address_map: Callable[[str], str], **_: object) -> "WorkerClient":
        """What stands in for ``casty.Client``."""
        dialled = address_map(seeds[0])
        self.clients.append(WorkerClient(self, seeds[0], self._tunnels.get(dialled, dialled)))
        return self.clients[-1]

    def linked(self, node_id: str) -> bool:
        return self.links[node_id].connected


class WorkerClient:
    """A client of one standalone worker."""

    def __init__(self, workers: Workers, seed: str, node_id: str) -> None:
        self._workers, self._seed, self.node_id = workers, seed, node_id
        self._sees = True
        self.started = False
        self.stopped = False
        """Refusing everything, which casty's does as soon as it is told to stop."""
        self.gone = False
        """Done stopping, with nothing of it left running."""

    async def __aenter__(self) -> "WorkerClient":
        workers = self._workers
        workers.dials.append(self.node_id)
        if len(workers.dials) - 1 in workers.expiring:
            raise TimeoutError
        workers.dialling += 1
        workers.peak = max(workers.peak, workers.dialling)
        try:
            self.started = self.node_id in workers.landing
            if self.started or self.node_id in workers.stuck or self.node_id not in workers.links:
                await asyncio.Event().wait()
            await asyncio.sleep(workers.latency)
        finally:
            workers.dialling -= 1
        self._sees = workers.missing[self.node_id] == 0
        workers.missing[self.node_id] -= not self._sees
        self.started = True
        return self

    async def __aexit__(self, *_: object) -> None:
        if not self.started:
            raise RuntimeError("the system has not started")
        self.stopped = True
        await asyncio.sleep(self._workers.closing)
        self.gone = True

    def refuse_stopped(self) -> None:
        if self.stopped:
            raise RuntimeError("the system has stopped")

    @property
    def members(self) -> tuple[casty.Member, ...]:
        self.refuse_stopped()
        member = casty.Member(node=casty.NodeId(address=self._seed, incarnation=uuid.uuid4()), status="alive", types=frozenset())
        return (member,) if self._sees else ()

    def ref(self, _: object, key: str, *, at: casty.Member) -> "WorkerKey":
        self.refuse_stopped()
        return WorkerKey(self._workers, self, key)


class WorkerKey:
    """One attempt's key on a standalone worker, as one client reaches it."""

    def __init__(self, workers: Workers, client: WorkerClient, id: str) -> None:
        self._workers, self._client, self._id = workers, client, id

    async def ask(self, message: worker.ExecutionMessage) -> bytes | None:
        node_id = self._client.node_id
        self._client.refuse_stopped()
        self._deliver()
        match message:
            case worker.Run():
                self._workers.runs.append((node_id, self._id))
                return None
            case worker.Result():
                self._workers.asked.append((node_id, self._id))
                while node_id in self._workers.running:
                    await asyncio.sleep(0.005)
                    self._deliver()
                return worker.encode(Done(value=b"42") if (node_id, self._id) in self._workers.runs else Unknown())
            case _:
                return None

    def _deliver(self) -> None:
        if self._client.stopped or not self._workers.linked(self._client.node_id):
            raise casty.Unavailable("the link dropped")


def machinery(address: str, tunnel: int | None = None) -> Machinery:
    """What the daemon holds of one machine, with nothing behind it."""

    async def quiet(*_: object) -> None:
        pass

    node = Machinery(
        Machine(id=f"m-{address}", state="running", host=address, private_host=address),
        compute="cmp_test",
        private_key="key",
        image=Image(),
        source=Source(arguments=("skyward",)),
        listener=lambda *_: None,
        output=quiet,
        sample=quiet,
        phase=quiet,
    )
    node.tunnel = tunnel
    return node


@contextmanager
def logfile(path: Path, size: int = 1 << 20) -> Iterator[LogFile]:
    """A log file at ``path`` taking every record logged in the block, all of it written once the block ends."""
    logger.enable()
    file = LogFile(path, size=size, keep=3)
    sink = logger.add(file)
    try:
        yield file
    finally:
        logger.remove(sink)
        file.close()


async def held(client: Client, name: str) -> ComputeResource:
    """A compute the daemon holds under ``name``, on the mock spec: no account behind it, so no machine either."""
    return await client.call(
        "POST",
        "/v1/computes",
        ComputeResource,
        body=msgspec.json.encode(ComputeCreate(spec=SPEC, name=name)),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )


def cancel_once_started(daemon: str, function: str) -> str:
    """Cancel the call of ``function`` once a machine has started it, as ``DELETE /v1/tasks/{id}`` does; its id."""
    task = once_started(daemon, function)
    httpx.delete(f"{daemon}/v1/tasks/{task}", headers={"Idempotency-Key": uuid.uuid4().hex}, timeout=10).raise_for_status()
    return task


def once_started(daemon: str, function: str) -> str:
    """The id of a call of ``function``, once a machine has started it."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        page = httpx.get(f"{daemon}/v1/tasks", params={"function": function, "state": "running"}, timeout=10).json()
        if started := [task["id"] for task in page["items"] if any(attempt["state"] == "started" for attempt in task["executions"])]:
            return started[0]
        time.sleep(0.2)
    raise TimeoutError(f"no call of {function} started within a minute")


def ended(daemon: str, function: str, timeout: float = 30) -> str:
    """The state a call of ``function`` ended in, once one has — for a function called once."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        tasks = httpx.get(f"{daemon}/v1/tasks", params={"function": function}, timeout=10).json()["items"]
        if finished := [task["state"] for task in tasks if task["finished_at"] is not None]:
            return finished[0]
        time.sleep(0.2)
    raise TimeoutError(f"no call of {function} ended within {timeout:.0f}s")


def machine(node_id: str, rank: int, now: datetime, state: str = "ready", **fields: object) -> NodeResource:
    """One node as the API tells it, launched half an hour before ``now``; ``fields`` replace what it says."""
    return msgspec.convert(
        {
            "id": node_id,
            "rank": rank,
            "generation": 1,
            "created_at": now - timedelta(minutes=30),
            "state": state,
            "desired": "present",
            "machine": None,
            "address": None,
            "ssh": None,
            "accelerator": None,
            "market": None,
            "price_per_hour": None,
            "billing_unit": None,
            "launched_at": now - timedelta(minutes=30),
            "terminated_at": None,
            "last_error": None,
            "progress": None,
            "busy": 0,
            **fields,
        },
        NodeResource,
    )
