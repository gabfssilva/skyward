from __future__ import annotations

import asyncio
import hashlib
import shlex
from collections.abc import Awaitable, Callable, Iterator
from contextlib import aclosing
from time import monotonic

import msgspec

from skyward.server.application.events import ROTATE_BYTES, ROTATE_SECONDS, events, truncate
from skyward.server.application.source import Source
from skyward.server.application.ssh import SshChannel, SshUnavailableError
from skyward.shared.observability import logger
from skyward.shared.provider import Machine
from skyward.shared.schemas import Executor, Image, NodeState, Options, PhaseMark, PluginRef
from skyward.shared.tls import Identity
from skyward.worker import bootstrap, plugins, worker
from skyward.worker.journal import SKYWARD_DIR, Console, Emitted, Health, Metric, NodeEvent, Phase

logger = logger.bind(component="node")

DEFAULT_OPTIONS = Options()

BATCH = 256
"""Console lines and emitted events handed to the store in one write, at most."""

type Listener = Callable[[NodeState, str | None, str | None], None]
type Output = Callable[[tuple[Console | Emitted, ...]], Awaitable[None]]
type Sample = Callable[[Metric], Awaitable[None]]
type Phased = Callable[[PhaseMark, str, str | None], Awaitable[None]]


class BootstrapFailedError(RuntimeError):
    """The machine came up and could not be made into a worker."""


class Node:
    """One machine, from reachable to usable.

    A linear lifecycle written as a linear coroutine: connect, bootstrap, start
    the worker, be ready. It is the only part of the system where a sequence is
    honestly a sequence, and the only part that holds something a database cannot
    — a live connection and the tunnel through it.

    It decides nothing. A node that fails says so and stops; whether a lost node
    is worth replacing is a question about what the compute was asked for, and the
    reconciler is the one holding that. This is why there is no retry policy here:
    a dead node is a deficit, and a deficit is already something the reconciler
    knows how to close.
    """

    def __init__(
        self,
        machine: Machine,
        compute: str,
        private_key: str,
        image: Image,
        source: Source,
        listener: Listener,
        output: Output,
        sample: Sample,
        phase: Phased,
        rank: int = 0,
        peers: tuple[str, ...] = (),
        seeds: tuple[str, ...] = (),
        concurrency: int = 1,
        buffer: int = 0,
        executor: Executor = "thread",
        reuse: bool = True,
        options: Options = DEFAULT_OPTIONS,
        plugins: tuple[PluginRef, ...] = (),
        user_code: bytes | None = None,
        volumes: tuple[str, ...] = (),
        instance_timeout: int | None = None,
        tls: Identity | None = None,
        applied: str | None = None,
    ) -> None:
        if machine.host is None:
            raise ValueError(f"machine {machine.id} has no address to connect to")

        self._machine = machine
        self._log = logger.bind(compute_id=compute, instance_id=machine.id)
        self._compute = compute
        self._image = image
        self._source = source
        self._listener = listener
        self._output = output
        self._sample = sample
        self._phase = phase
        self._rank = rank
        self.peers = peers
        self._seeds = seeds
        self._concurrency = concurrency
        self._buffer = buffer
        self._executor = executor
        self._reuse = reuse
        self._plugins = plugins
        self._user_code = user_code
        self._volumes = volumes
        self._instance_timeout = instance_timeout
        self._tls = tls
        self._applied: str | None = applied
        """The digest of the spec image this machine is being built to, reported with ready so the row says which image the node materialized."""
        self._worker_timeout = options.worker_timeout
        self._health_command = options.health_command
        self._health_interval = options.health_interval
        self._health_failures = options.health_failures
        self._health_function = options.health_function
        self._health_timeout = options.health_timeout
        self._health_initial_delay = options.health_initial_delay
        self._cluster = options.cluster is not False
        self._ssh = SshChannel(
            machine.host,
            port=machine.port,
            user=machine.user,
            private_key=private_key,
            password=machine.password,
            connect_timeout=options.ssh_connect_timeout,
            reconnect_attempts=options.ssh_reconnect_attempts,
            retry_delay=options.ssh_retry_delay,
        )
        self._lifecycle: asyncio.Task[None] | None = None
        self._monitor: asyncio.Task[None] | None = None
        self._probe: asyncio.Task[None] | None = None
        self._refreshing: asyncio.Task[None] | None = None
        self._reached: dict[str, asyncio.Future[str | None]] = {}
        self._failure: str | None = None
        self._said: asyncio.Queue[Console | Emitted | Metric | Phase | None] = asyncio.Queue()
        self.tunnel: int | None = None
        """The local port the daemon's casty client dials to reach this worker."""

    async def start(self) -> None:
        self._lifecycle = asyncio.create_task(self._run())

    async def close(self) -> None:
        for task in (self._lifecycle, self._monitor, self._probe, self._refreshing):
            if task:
                task.cancel()
        await self._ssh.close()

    @property
    def _sudo(self) -> str:
        """A machine reached as a non-root user needs a lift to write under ``/opt``, and to run the venv's python, which lives under ``/root``."""
        return "" if self._machine.user == "root" else "sudo "

    @property
    def linked(self) -> bool:
        """Whether the channel to the machine is up right now."""
        return self._ssh.connected

    @property
    def held(self) -> bool:
        """Whether this daemon still has a channel to the machine.

        Up, healing, or dialling one that has not finished booting — all of them a
        machine somebody can be let into. False once the channel was let go or gave
        up, which is the one case where sending anybody here is sending them nowhere.
        """
        return not self._ssh.closed

    @property
    def peer(self) -> str:
        """Where the other machines reach this one."""
        return self._machine.private_host or self._machine.host or ""

    @property
    def seed(self) -> str:
        """Where this node would be reached, if it were the one others joined."""
        return f"{self.peer}:{worker.PORT}"

    async def _run(self) -> None:
        try:
            self._listener("connecting", None, None)
            self._log.debug("dialling {}@{}:{}", self._machine.user, self._machine.host, self._machine.port)
            await self._ssh.connect()
            self._log.debug("logged in")
            self._monitor = asyncio.create_task(self._watch())

            if await self._serving():
                self._log.info("a worker is already running here; adopting it")
                self.tunnel = await self._ssh.forward(worker.PORT)
                self._applied = None
                self._ready()
                return

            await self._arm_timeout()
            self._listener("bootstrapping", None, None)
            await self._bootstrap()
            await self._sync_user_code()
            await self._launch()

            self._ready()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log.warning("node failed: {}", exc)
            self._listener("failed", str(exc), None)

    async def _arm_timeout(self) -> None:
        if not self._instance_timeout:
            return
        shutdown = f"{self._sudo}shutdown -h now"
        await self._ssh.run(
            f"nohup sh -c 'sleep {self._instance_timeout}; {shutdown}' > /dev/null 2>&1 &",
        )

    def _ready(self) -> None:
        """Say the machine is usable, and start asking whether it stays that way.

        The probe starts here rather than beside the event tail: a machine halfway
        through installing its dependencies would fail a check written against the
        worker, and how long a bootstrap may take is already its own timeout's
        question.
        """
        self._log.info("ready on rank {}, reached through 127.0.0.1:{}", self._rank, self.tunnel)
        self._listener("ready", None, self._applied)
        if command := self._health_command:
            self._probe = asyncio.create_task(self._health(command))

    async def _serving(self) -> bool:
        """Whether this machine is already a worker.

        The machine outlives the process that made it one, so arriving at a machine
        that is already working is the normal case, not the exception: another
        process attached to the compute, or this daemon came back up. Bootstrapping
        it again would reinstall a venv that is fine and then start a second worker
        onto a port the first one holds.

        Adopting it is also what makes the tasks in flight survive: the worker never
        stopped, so neither did they.
        """
        result = await self._ssh.run(f"pgrep -f {shlex.quote(bootstrap.WORKER)}")
        return result.exit_code == 0

    async def _bootstrap(self) -> None:
        self._log.debug("bootstrapping from {} with {} wheel(s)", self._source.argument, len(self._source.wheels))
        await self._ssh.run(f"{self._sudo}mkdir -p {SKYWARD_DIR} && {self._sudo}chown {self._machine.user} {SKYWARD_DIR}")
        for wheel in self._source.wheels:
            await self._ssh.put(f"{SKYWARD_DIR}/{wheel.name}", wheel.data)

        resolved = plugins.resolve(self._plugins)
        await self._ssh.put(
            bootstrap.SCRIPT,
            bootstrap.script(self._image, self._source.argument, resolved, self._concurrency, self._volumes).encode(),
        )
        await self._ssh.run(f"chmod +x {bootstrap.SCRIPT} && nohup {self._sudo}{bootstrap.SCRIPT} > /dev/null 2>&1 &")

        await self._reach("bootstrap", float(self._image.bootstrap_timeout))

    async def _sync_user_code(self) -> None:
        """Make the client's local code importable on the worker, and keep no other copy of it.

        The tarball was built where the files are — the client — and carried here as
        bytes. Each digest gets a directory of its own under the includes, and a
        ``.pth`` in the venv's ``site-packages`` names the one that is current: a
        refresh is a swap of that line, and the copy it replaced is removed. The line
        inserts at the front of ``sys.path``, so a package the user shipped wins over an
        installed one of the same name.
        """
        query = await self._ssh.run(f"{self._sudo}{bootstrap.PYTHON} -c \"import sysconfig; print(sysconfig.get_path('purelib'))\"")
        target = query.stdout.strip()
        if not target:
            raise BootstrapFailedError(f"could not locate site-packages: {query.stderr}")
        pointer = f"{target}/{bootstrap.PTH}"

        if not self._user_code:
            await self._ssh.run(f"{self._sudo}rm -f {pointer} && {self._sudo}rm -rf {bootstrap.INCLUDES}")
            return

        digest = hashlib.sha256(self._user_code).hexdigest()
        directory = f"{bootstrap.INCLUDES}/{digest}"
        remote = "/tmp/_user_code.tar.gz"
        await self._ssh.put(remote, self._user_code)

        result = await self._ssh.run(
            f"{self._sudo}mkdir -p {directory} && {self._sudo}tar xzf {remote} -C {directory} && rm -f {remote}",
            timeout=60.0,
        )
        if result.exit_code != 0:
            raise BootstrapFailedError(f"user code: {result.stderr or result.stdout}")

        point = await self._ssh.run(f"printf %s {shlex.quote(bootstrap.pth(directory))} | {self._sudo}tee {pointer} > /dev/null")
        if point.exit_code != 0:
            raise BootstrapFailedError(f"user code: {point.stderr or point.stdout}")

        await self._ssh.run(f"{self._sudo}find {bootstrap.INCLUDES} -mindepth 1 -maxdepth 1 -type d ! -name {digest} -exec rm -rf {{}} +")

    async def _launch(self) -> None:
        """Start the worker, and open the way to it."""
        await self._start_worker()
        self.tunnel = await self._ssh.forward(worker.PORT)

    async def _start_worker(self) -> None:
        """Start the worker, and wait for it to say it is up.

        The seeds arrive from above, and so do the rank and the peers. What a node
        is among the others is a fact about the compute — the one class of thing
        here a node cannot know about itself, and is not asked to.
        """
        health = await self._health_environment()
        material = await self._tls_environment()
        environment = " ".join(
            f"{name}={shlex.quote(value)}"
            for name, value in (
                ("SKYWARD_NODE", self._machine.id),
                ("SKYWARD_COMPUTE", self._compute),
                ("SKYWARD_PEER", self.peer),
                ("SKYWARD_RANK", str(self._rank)),
                ("SKYWARD_PEERS", ",".join(self.peers)),
                ("SKYWARD_SEEDS", ",".join(self._seeds)),
                ("SKYWARD_PEER_URL", self._machine.peer_url or ""),
                ("SKYWARD_SLOTS", str(self._concurrency)),
                ("SKYWARD_BUFFER", str(self._buffer)),
                ("SKYWARD_EXECUTOR", self._executor),
                ("SKYWARD_REUSE", "1" if self._reuse else "0"),
                ("SKYWARD_CLUSTER", "1" if self._cluster else "0"),
                ("SKYWARD_PLUGINS", msgspec.json.encode(self._plugins).decode()),
                *material.items(),
                *health.items(),
            )
        )
        self._log.debug("starting the worker: rank {} of {} peers, {} slots on {}", self._rank, len(self.peers), self._concurrency, self._executor)
        supervisor = bootstrap.supervised(bootstrap.WORKER)
        await self._ssh.run(f"nohup {self._sudo}env {environment} bash -c {shlex.quote(supervisor)} >> {SKYWARD_DIR}/worker.log 2>&1 &")

        await self._reach("worker", self._worker_timeout)

    def refresh(self, image: Image, user_code: bytes | None, applied: str) -> bool:
        """Bring a ready node up to ``image`` in place, and say whether this call is the one that started it.

        The waiters are reset here, synchronously rather than in the task: the caller
        asks the worker to shut down right after this returns, and the shutdown phase
        may land before the task's first await. A request that arrives while one runs
        is dropped and answered ``False``, and the running one keeps the digest it
        started with — the caller must then ask nothing of the worker, because the
        worker it would reach may already be the new one.
        """
        if self._refreshing and not self._refreshing.done():
            return False
        self._image = image
        self._user_code = user_code
        self._applied = applied
        self._failure = None
        for phase in ("shutdown", "refresh", "worker"):
            self._reached.pop(phase, None)
        self._refreshing = asyncio.create_task(self._refresh())
        return True

    async def _refresh(self) -> None:
        """The bootstrap's sequence again, on a machine that already has its venv.

        The worker is asked to shut down and that phase awaited; the refresh script
        installs what the image adds and reports ``refresh``; the code is swapped and a
        new worker started, which reports ``worker`` as the first one did. The tunnel is
        not rebuilt: it forwards to the remote port, and the new worker opens that same
        port. ``bootstrapping`` is not reported from here — the reconciler wrote it when
        it decided on the refresh, and that is what sent the node here. Any failure is
        reported as ``failed``.
        """
        try:
            if self._probe:
                self._probe.cancel()
                self._probe = None
            await self._reach("shutdown", self._worker_timeout)
            await self._ssh.put(bootstrap.REFRESH, bootstrap.refresh(self._image).encode())
            await self._ssh.run(f"chmod +x {bootstrap.REFRESH} && nohup {self._sudo}{bootstrap.REFRESH} > /dev/null 2>&1 &")
            await self._reach("refresh", float(self._image.bootstrap_timeout))
            await self._sync_user_code()
            await self._start_worker()
            self._ready()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log.warning("refresh failed: {}", exc)
            self._listener("failed", str(exc), None)

    async def _tls_environment(self) -> dict[str, str]:
        """Put this node's certificate on the machine, and say where it left it.

        Without it the worker opens its port to anyone who can route to it, and what
        that port does is run code. With it, the only callers it will speak to are the
        ones this compute's authority signed: its peers, and the daemon.

        Written here rather than in the bootstrap because it is per node — the
        bootstrap script is the same for every machine in the compute, and a private
        key that is the same for every machine is one machine's compromise becoming
        the fleet's.
        """
        if self._tls is None:
            return {}

        directory = f"{SKYWARD_DIR}/tls"
        await self._ssh.run(f"mkdir -p {directory}")
        for name, content in (("node.crt", self._tls.certificate), ("node.key", self._tls.key), ("ca.crt", self._tls.authority)):
            await self._ssh.put(f"{directory}/{name}", content.encode())
        await self._ssh.run(f"chmod 600 {directory}/node.key")

        return {
            "SKYWARD_TLS_CERT": f"{directory}/node.crt",
            "SKYWARD_TLS_KEY": f"{directory}/node.key",
            "SKYWARD_TLS_CA": f"{directory}/ca.crt",
        }

    async def _health_environment(self) -> dict[str, str]:
        if self._health_function is None:
            return {}
        path = f"{SKYWARD_DIR}/health.bin"
        await self._ssh.put(path, self._health_function)
        return {
            "SKYWARD_HEALTH": path,
            "SKYWARD_HEALTH_INTERVAL": str(self._health_interval),
            "SKYWARD_HEALTH_TIMEOUT": str(self._health_timeout),
            "SKYWARD_HEALTH_FAILURES": str(self._health_failures),
            "SKYWARD_HEALTH_INITIAL_DELAY": str(self._health_initial_delay),
        }

    async def _reach(self, phase: str, timeout: float) -> None:
        """Wait for the machine to say a phase is over, and name the phase if it never does.

        A ``TimeoutError`` carries no message — ``str()`` of one is empty — and the
        node's failure is recorded from that string. Left alone, a machine that ran
        out of time is a row that says it failed and will not say at what.
        """
        self._log.debug("waiting for {}, up to {:.0f}s", phase, timeout)
        try:
            async with asyncio.timeout(timeout):
                if error := await self._waiter(phase):
                    raise BootstrapFailedError(error)
        except TimeoutError:
            raise BootstrapFailedError(f"{phase} did not finish within {timeout:.0f}s") from None
        self._log.debug("{} finished", phase)

    def _waiter(self, phase: str) -> asyncio.Future[str | None]:
        if phase not in self._reached:
            waiter: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
            if self._failure:
                waiter.set_result(self._failure)
            self._reached[phase] = waiter
        return self._reached[phase]

    async def _watch(self) -> None:
        """Follow the node's event log for as long as the node lives.

        What the log says is reported through the callbacks by one task per node, in
        the order it was read: each callback is a write to the daemon's store, and
        writes started concurrently commit in whichever order the database gets to
        them, which is how ``completed`` once landed before ``started``. The tail
        itself never waits on a write — the queue between them is what keeps a
        slow store from holding the link.

        It survives the bootstrap ending and the worker starting, because it
        follows the file and not the process. A dropped link ends the tail; the
        loop resumes from the byte it had reached, and nothing said in between is
        lost — it is on the machine's disk, not in flight. Once the file holds
        more than :data:`ROTATE_BYTES` and nothing unread, it is emptied and the
        tail starts again from byte 0.

        It is also where the node learns that the machine is gone, because it is
        the one coroutine that lives as long as the node does: the lifecycle has
        returned by then and the probe is optional. Two things say so. A channel
        that gave up reconnecting will never carry another line. And a channel that
        reconnected onto a machine without the worker — a container rescheduled
        onto another host, a preempted VM restarted from its image — is a machine
        the provider still lists as running and this daemon never bootstrapped;
        so a ready node whose tail ended asks, before following again, whether the
        worker is still there.
        """
        reporter = asyncio.create_task(self._report())
        try:
            await self._follow()
            self._said.put_nowait(None)
            await reporter
        finally:
            reporter.cancel()

    async def _follow(self) -> None:
        offset = 0
        tried = monotonic()
        try:
            while True:
                async with aclosing(events(self._ssh, offset)) as lines:
                    async for reached, event in lines:
                        offset = reached
                        self._observe(event)
                        if offset >= ROTATE_BYTES and monotonic() - tried >= ROTATE_SECONDS:
                            tried = monotonic()
                            if await truncate(self._ssh, offset, self._sudo):
                                offset = 0
                                break
                    else:
                        await asyncio.sleep(1.0)
                        if self.tunnel is not None and not await self._serving():
                            self._listener("lost", "the machine came back without its worker", None)
                            return
        except SshUnavailableError as exc:
            self._listener("lost", str(exc), None)

    async def _health(self, command: str) -> None:
        """Ask the machine whether it is still usable, and give up on it when it is not.

        Consecutive failures rather than a total: a probe that failed once has as
        likely met a machine that was busy as one that is broken, and a node taken away
        on that is a node bought again for nothing. Giving up says ``lost``, which is
        the same thing said about a machine the provider no longer has — the node stops
        counting as capacity, and the reconciler closes the deficit with a replacement.

        Once it has said it, there is nothing left to watch: the node is on its way out
        and a second opinion about a machine already being deleted helps nobody. The
        same goes for a channel that has given up: the tail reports that loss, and the
        probe has nothing left to run on.
        """
        failures = 0
        while True:
            await asyncio.sleep(self._health_interval)
            try:
                result = await self._ssh.run(command)
            except SshUnavailableError as exc:
                self._log.debug("health probe stopped: {}", exc)
                return

            if result.exit_code == 0:
                failures = 0
                continue

            failures += 1
            self._log.warning("health check failed {} of {} times: {}", failures, self._health_failures, result.stderr.strip() or command)
            if failures >= self._health_failures:
                self._listener("lost", f"health check failed {failures} times: {result.stderr.strip() or command}", None)
                return

    def _observe(self, event: NodeEvent) -> None:
        match event:
            case Health(reason=reason):
                self._listener("lost", reason, None)
            case Phase() as reached:
                self._log.debug("phase {} {}{}", reached.phase, reached.event, f": {reached.error}" if reached.error else "")
                match reached:
                    case Phase(event="completed", phase=phase):
                        self._settle(phase, None)
                    case Phase(event="failed", phase=phase, error=error):
                        self._abort(f"{phase}: {error or 'failed'}")
                    case Phase():
                        pass
                self._said.put_nowait(reached)
            case Console() | Emitted() | Metric():
                self._said.put_nowait(event)

    async def _report(self) -> None:
        """Hand the log over, the lines already waiting in one write, until told there are no more."""
        while True:
            said = [await self._said.get()]
            while len(said) < BATCH and not self._said.empty():
                said.append(self._said.get_nowait())

            for run in _runs(said):
                if run is None:
                    return
                try:
                    match run:
                        case tuple():
                            await self._output(run)
                        case Metric() as reading:
                            await self._sample(reading)
                        case Phase(event=mark, phase=phase, error=error):
                            await self._phase(mark, phase, error)
                except Exception:
                    self._log.exception("could not report {}", run)

    def _settle(self, phase: str, error: str | None) -> None:
        waiter = self._waiter(phase)
        if not waiter.done():
            waiter.set_result(error)

    def _abort(self, error: str) -> None:
        """One failed phase fails everything still being waited on.

        A bootstrap that died in `deps` will never emit `bootstrap completed`, and
        a caller waiting for it would learn nothing until its timeout — which is
        the difference between a node that reports a broken package and a node that
        hangs for fifteen minutes.
        """
        self._failure = error
        for phase in self._reached:
            self._settle(phase, error)


def _runs(said: list[Console | Emitted | Metric | Phase | None]) -> Iterator[tuple[Console | Emitted, ...] | Metric | Phase | None]:
    lines: list[Console | Emitted] = []
    for event in said:
        match event:
            case Console() | Emitted():
                lines.append(event)
            case _:
                if lines:
                    yield tuple(lines)
                    lines = []
                yield event
                if event is None:
                    return
    if lines:
        yield tuple(lines)
