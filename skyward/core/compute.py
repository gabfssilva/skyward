"""The pool, and the thread it stands on.

The public API is synchronous because the code that uses it is: a training
script is a script. Underneath, one event loop in a daemon thread serves every
call, which is also what makes ``task() > pool`` a real future and ``a & b`` a
real overlap rather than two round trips in a row.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable, Iterator, Sequence
from concurrent.futures import Future, as_completed
from contextlib import ExitStack, aclosing, suppress
from contextvars import Token
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Self

import httpx
import msgspec
from msgspec import UNSET, UnsetType

from skyward.api.v1 import ComputeResource, Error, FunctionResource, LeaseResource, LogEntryResource, Page, ProviderResource, TaskResource
from skyward.core import context, usercode, writes
from skyward.core.accelerators import Accelerator
from skyward.core.client import Client, connect
from skyward.core.console import Observer, Watcher, watcher
from skyward.core.endings import Endings
from skyward.core.errors import SkywardError, TaskFailedError, UnexpectedResponseError
from skyward.core.excerpt import defined, excerpt
from skyward.core.forward import TcpProxy
from skyward.core.function import Group, Pending, Streaming
from skyward.core.provider import Provider
from skyward.core.provider import resolve as resolve_provider
from skyward.core.spec import Executor, NodeSpec, Options, Port, Spec, Volume, bounds, canonical
from skyward.core.view import EventCallback, decoded
from skyward.shared import codec, lifecycle, retry
from skyward.shared.events import Event
from skyward.shared.frames import Chunk, Failed, Frame
from skyward.shared.observability import notice
from skyward.shared.schemas import (
    Allocation,
    ComputeCreate,
    ComputeSpec,
    ComputeSpecPatch,
    ComputeState,
    Dispatch,
    Endpoint,
    FunctionExcerpt,
    Image,
    LeaseClaim,
    ProviderCreate,
    ProviderRef,
    Selection,
    TaskCreate,
    Worker,
)
from skyward.shared.schemas import (
    Options as OptionsRef,
)
from skyward.shared.schemas import (
    Spec as SpecRef,
)
from skyward.shared.schemas import (
    Volume as VolumeRef,
)
from skyward.worker.plugins import Plugin

if TYPE_CHECKING:
    from skyward.worker.storage import Credential

DEFAULT_IMAGE = Image()
DEFAULT_EXECUTOR = Executor()
DEFAULT_OPTIONS = Options()
INLINE = 256 * 1024
LEASE_SECONDS = 60
"""How long the compute stays held by this process after its last renewal.

The claim is the client's heartbeat: while this process is alive the lease never
lapses, and once it dies the reconciler is free to find the compute held by nobody.
Short enough that a killed script is noticed in a minute; long enough that no renewal
ever races its own expiry.
"""
MOVES: tuple[str, ...] = tuple(str(kind.__struct_config__.tag) for kind in lifecycle.COMPUTE)
"""The frames of the events that move a compute's state.

``lifecycle.COMPUTE`` is the only way a compute's state moves, so a stream narrowed
to these frames misses no change of state and carries nothing else.
"""


class Handoff[T](Future[T]):
    """A future whose done-callbacks run on the callbacks thread, never the loop's.

    ``run_coroutine_threadsafe`` settles its future on the loop thread, and a
    callback runs where the future is settled. A callback that dispatches again
    synchronously — joblib pulling the next batch, ``task() >> pool`` — would then
    block the loop on a result only the loop can produce. The handoff settles
    where the loop is, and queues each callback for a thread of its own, which
    runs them one at a time.
    """

    def __init__(self, inner: Future[T], handoffs: queue.SimpleQueue[Callable[[], object] | None]) -> None:
        super().__init__()
        self._inner = inner
        self._handoffs = handoffs

    def add_done_callback(self, fn: Callable[[Future[T]], object]) -> None:
        super().add_done_callback(lambda done: self._handoffs.put(partial(fn, done)))

    def cancel(self) -> bool:
        if not super().cancel():
            return False
        self._inner.cancel()
        return True


def _relay[T](outer: Future[T], done: Future[T]) -> None:
    if done.cancelled():
        outer.cancel()
    elif outer.set_running_or_notify_cancel():
        if (error := done.exception()) is not None:
            outer.set_exception(error)
        else:
            outer.set_result(done.result())


class Loop:
    """One event loop in a daemon thread; the whole synchronous API stands on it."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="skyward")
        self._thread.start()
        self._handoffs: queue.SimpleQueue[Callable[[], object] | None] = queue.SimpleQueue()
        threading.Thread(target=self._deliver, daemon=True, name="skyward-callbacks").start()

    def _deliver(self) -> None:
        while (handoff := self._handoffs.get()) is not None:
            handoff()

    def start[T](self, coro: Coroutine[None, None, T]) -> Future[T]:
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def future[T](self, coro: Coroutine[None, None, T]) -> Future[T]:
        inner = self.start(coro)
        outer = Handoff(inner, self._handoffs)
        inner.add_done_callback(partial(_relay, outer))
        return outer

    def run[T](self, coro: Coroutine[None, None, T]) -> T:
        return self.start(coro).result()

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()
        self._handoffs.put(None)


class Compute:
    """A pool of machines, for as long as the ``with`` block lasts.

    ``url`` decides where the control plane is, and nothing else changes: given
    one, the pool talks to that daemon; given none, it talks to the one at the
    default address, starting it if nobody has. A daemon it started is left
    running — the machines it bought outlive this block, and something has to be
    reconciling them. ``database`` is the exception: it runs the control plane in
    this process, over that file.

    ``retry`` is the pool's answer to an attempt that did not answer, a
    ``(reason, attempt) -> bool`` — see :func:`function`, whose ``retry`` overrides
    it per call. The default tries once more after a loss and never after an
    exception; ``None`` retries nothing.

    A ``name`` the daemon already holds for a compute that is up is adopted when that
    compute's image is mutable, and not refused: the pool attaches to it and sends it
    the ``nodes`` and ``image`` given here. The machines must be the same kind — a name
    is not a way to reach machines of another provider or accelerator, and that is an
    error. A compute whose image was not built mutable keeps the contract it always
    had, and the same name is refused by the daemon.

    ``attach`` is :meth:`attached`'s: the compute that already exists, in place of
    a definition. It is a constructor argument only so that the class has one
    constructor.
    """

    def __init__(
        self,
        *specs: Spec,
        provider: Provider | None = None,
        accelerator: str | Accelerator | None = None,
        cpus: int | None = None,
        memory_gb: int | None = None,
        region: str | None = None,
        nodes: NodeSpec = 1,
        allocation: Allocation = "spot_if_available",
        selection: Selection = "cheapest",
        image: Image = DEFAULT_IMAGE,
        plugins: Sequence[Plugin] = (),
        executor: Executor = DEFAULT_EXECUTOR,
        options: Options = DEFAULT_OPTIONS,
        ports: Sequence[Port] = (),
        volumes: Sequence[Volume] = (),
        ttl: int = 600,
        retry: retry.Retry | None = retry.default,
        name: str | None = None,
        url: str | None = None,
        database: Path | None = None,
        delete_on_exit: bool = True,
        console: bool = True,
        callbacks: Iterable[EventCallback] = (),
        attach: str | None = None,
    ) -> None:
        if specs and provider is not None:
            raise ValueError("a pool takes either specs or a provider, not both")
        if provider is None and any(value is not None for value in (accelerator, cpus, memory_gb, region)):
            raise ValueError("accelerator, cpus, memory_gb and region describe one provider's machine: pass them with provider=, or on a Spec")
        if attach and (specs or provider is not None):
            raise ValueError("attaching takes the compute that already exists; a spec would describe a different one")
        if provider is not None:
            specs = (Spec(provider, accelerator, cpus, memory_gb, region),)
        if not specs and not attach:
            raise ValueError("a pool needs a provider, or at least one spec")

        self._attach = attach
        self._providers = {spec.provider.name or spec.provider.kind: spec.provider for spec in specs}
        self._spec = definition(
            specs,
            nodes=nodes,
            allocation=allocation,
            selection=selection,
            image=image,
            plugins=plugins,
            executor=executor,
            options=options,
            delete_on_exit=delete_on_exit,
            ttl=ttl,
        )
        self._name = name
        self._retry = retry
        self._plugins = tuple(plugins)
        self._ports = tuple(ports)
        self._volumes = tuple(volumes)
        self._proxies: list[TcpProxy] = []
        self._client_stack = ExitStack()
        self._url = url
        self._database = database
        self._console = console
        self._callbacks = tuple(callbacks)
        self._ready_timeout = options.ready_timeout
        self._shutdown_timeout = options.shutdown_timeout
        self._strict_version = options.strict_version

        self._loop: Loop | None = None
        self._client: Client | None = None
        self._watching: Future[None] | None = None
        self._leasing: Future[None] | None = None
        self._endings: Endings | None = None
        self._following: Future[None] | None = None
        self._holder = f"sdk_{uuid.uuid4().hex[:12]}"
        self._id = ""
        self._active_token: Token[context.Pool | None] | None = None
        self._functions: dict[str, asyncio.Task[None]] = {}
        """The upload of each digest this pool has sent: in flight, or done. The daemon keeps a function once."""
        self._cancels: set[asyncio.Task[None]] = set()
        """The cancels of the calls whose futures were cancelled, still on their way to the daemon."""

    @classmethod
    def attached(
        cls,
        ref: str,
        url: str | None = None,
        database: Path | None = None,
        console: bool = True,
        callbacks: Iterable[EventCallback] = (),
        delete_on_exit: bool = False,
    ) -> Compute:
        """The compute that is already there, by name or by id.

            with sky.Compute(provider=sky.AWS(), nodes=8, name="training", delete_on_exit=False) as pool:
                ...

            with sky.Compute.attached("training") as pool:   # tomorrow, another process
                more(data) >> pool

        The machines outlive the process that asked for them, which is the whole
        reason the control plane is a daemon and not a library. This is how a second
        process says so — it takes no spec, because the compute it is joining already
        has one, and a spec here could only disagree with it.

        It does not delete on exit by default. A pool somebody else is using is not a
        pool to take down on the way out.
        """
        return cls(url=url, database=database, console=console, callbacks=callbacks, delete_on_exit=delete_on_exit, attach=ref)

    @property
    def id(self) -> str:
        return self._id

    def __enter__(self) -> Self:
        """Buy the machines and hand back the pool, or leave nothing behind trying.

        An entry that raises never runs the matching exit, and by then the compute
        exists and its machines are billing. So a failure here tears down what it
        was in the middle of building, on the same terms the exit would — the
        ``delete_on_exit`` the caller asked for — and the error that caused it is
        what the caller sees, not whatever the teardown ran into.
        """
        self._loop = Loop()
        self._client = self.loop.run(connect(self._url, self._database, strict=self._strict_version))
        try:
            self.loop.run(self._provision())
            for plugin in self._plugins:
                self._client_stack.enter_context(plugin.client(self))
            for port in self._ports:
                proxy = TcpProxy(self.client, self._id, port)
                self.loop.run(proxy.start())
                self._proxies.append(proxy)
        except BaseException:
            with suppress(Exception):
                self._teardown()
            raise
        self._active_token = context.enter(self)
        return self

    def __exit__(self, *_: object) -> None:
        if self._active_token is not None:
            context.reset(self._active_token)
            self._active_token = None
        self._teardown()

    @property
    def loop(self) -> Loop:
        if self._loop is None:
            raise RuntimeError("the pool is only usable inside its `with` block")
        return self._loop

    @property
    def client(self) -> Client:
        if self._client is None:
            raise RuntimeError("the pool is only usable inside its `with` block")
        return self._client

    def run[T](self, pending: Pending[T]) -> T:
        return self.loop.run(self._one(pending))

    def start[T](self, pending: Pending[T]) -> Future[T]:
        return self.loop.future(self._one(pending))

    def broadcast[T](self, pending: Pending[T]) -> list[T]:
        return self.loop.run(self._all(pending))

    def gather[T](self, group: Group[T]) -> list[T]:
        futures = [self.loop.start(self._one(pending)) for pending in group.pendings]
        return [future.result() for future in futures]

    def gather_stream[T](self, group: Group[T]) -> Iterator[T]:
        """Each answer as it lands, rather than all of them at the end.

        Every task is submitted up front, so they overlap; the yielding is what
        differs. ``ordered`` walks the futures as submitted and blocks on the next
        one due — a slow first call holds back the rest; the unordered path hands
        over whichever finishes first and never waits on a straggler out of turn.
        """
        futures = [self.loop.start(self._one(pending)) for pending in group.pendings]
        source = futures if group.ordered else as_completed(futures)
        for future in source:
            yield future.result()

    def stream[T](self, pending: Streaming[T]) -> Iterator[T]:
        """The items, as the machine produces them.

        The task is submitted here and dispatched by the request that reads it — the
        loop below pulls one frame at a time, and the pull reaches all the way to the
        generator on the node. A consumer that stops consuming stops it.

        The failure comes back as the last frame rather than as a status, because by
        the time a generator raises, the caller already has the items it yielded
        before it, and there is no other way to say so.
        """
        task = self.loop.run(self._submit(pending, dispatch="stream"))
        frames = self.client.frames(f"/v1/tasks/{task.id}/stream")

        try:
            while (frame := self.loop.run(_next(frames))) is not None:
                match msgspec.msgpack.decode(frame, type=Frame):
                    case Chunk(value=value):
                        yield codec.loads(value)
                    case Failed(error=error, traceback=trace):
                        raise TaskFailedError(
                            Error(code="task_failed", message=error, retryable=False, request_id=None, details={"traceback": trace}),
                        )
        finally:
            if self._loop is not None:
                self.loop.run(frames.aclose())

    def map[I, R](self, fn: Callable[[I], Pending[R]], items: Iterable[I]) -> list[R]:
        """One task per item, spread over the nodes, answers in the order asked."""
        return self.gather(Group(tuple(fn(item) for item in items)))

    def events(self) -> Iterator[Event]:
        """The compute's event log, replayed from the start and then followed.

        The primitive under ``callbacks=``: one decoded :class:`Event` at a
        time, for as long as the caller keeps reading. The stream has no end
        while the compute exists, so the consumer is what decides when to stop
        — a ``break`` closes it. An event this build does not know is skipped,
        not raised: a daemon may be newer than the client watching it.
        """
        stream = self.client.events(self._id)
        try:
            while (item := self.loop.run(_next(stream))) is not None:
                if (event := decoded(item[1])) is not None:
                    yield event
        finally:
            if self._loop is not None:
                self.loop.run(stream.aclose())

    def current_nodes(self) -> int:
        """How many machines are ready — counted off the compute, which carries its nodes."""
        compute = self.loop.run(self.client.call("GET", f"/v1/computes/{self._id}", ComputeResource))
        return sum(node.state == "ready" for node in compute.nodes)

    def resize(self, nodes: NodeSpec) -> None:
        """Ask for a different number of machines, in the spelling ``nodes=`` takes.

        A size is the one part of a definition that changes without replacing
        anything: the machines already up are kept, and the difference is bought or
        drained. Like every other write to the compute this records an intent and
        returns — :meth:`current_nodes` is what says how much of it is real.

        A compute running a collective is refused, because a resize cannot reach it:
        the process group is formed on the first task and never formed again, so a
        rank that arrives afterwards blocks in a rendezvous nobody else will attend.

        Parameters
        ----------
        nodes
            ``4`` for a fixed size, ``(2, 8)`` for an elastic range, or a
            :class:`~skyward.Nodes` for a floor that differs from the target.
        """
        self.loop.run(writes.conditional(self.client, self._id, "PATCH", body=msgspec.json.encode(ComputeSpecPatch(nodes=bounds(nodes)))))

    def update(self, image: Image) -> None:
        """Change the image a mutable compute runs from here on.

        Only the packages and the code change: ``pip``, ``pip_indexes`` and
        ``includes``. The base, the interpreter, the rest of the image and the
        machines themselves cannot. Every ready node goes through bootstrapping
        again and comes back ready with the new packages; a task submitted in the
        meantime waits for one.

        A compute whose image was not created with ``mutable=True`` refuses this
        with ``image_fixed``. Like every other write it records an intent and
        returns — the nodes are bootstrapping until they are not.

        Parameters
        ----------
        image
            The image to run from now on, as the whole image: a field left out is
            a field removed, not kept.
        """
        self.loop.run(self._update(image))

    async def _update(self, image: Image) -> None:
        packed = await self._packed(image)
        await writes.conditional(self.client, self._id, "PATCH", body=msgspec.json.encode(ComputeSpecPatch(image=packed)))

    async def _provision(self) -> None:
        if self._attach:
            found = await self.client.call("GET", f"/v1/computes/{self._attach}", ComputeResource)
            self._id = found.id
        else:
            await self._ensure_providers()
            await self._upload_includes()
            if not await self._adopt():
                await self._upload_volumes()
                await self._upload_retry()
                compute = await self.client.call(
                    "POST",
                    "/v1/computes",
                    ComputeResource,
                    body=msgspec.json.encode(ComputeCreate(spec=self._spec, name=self._name)),
                    headers={"Idempotency-Key": uuid.uuid4().hex},
                )
                self._id = compute.id

        await self._claim()
        self._leasing = self.loop.start(self._renew())
        head = await self._head()
        self._endings = Endings(self.client, self._id)
        self._following = self.loop.start(self._endings.follow(head))

        watchers: tuple[Watcher, ...] = ()
        if self._console:
            # Building the watcher imports the dashboard, which probes the terminal
            # for its background colour (OSC 11) and can wait ~250ms for the reply.
            watchers = (await asyncio.to_thread(watcher),)
        if watchers or self._callbacks:
            observer = Observer(self.client, self._id, watchers=watchers, callbacks=self._callbacks, after=head if self._attach else None)
            self._watching = self.loop.start(observer.follow())

        async with asyncio.timeout(self._ready_timeout):
            current = await self._reach("ready", "degraded")

        if current.status.state != "ready":
            raise RuntimeError(f"compute {self._id} is {current.status.state}: {current.status.last_error}")

    async def _ensure_providers(self) -> None:
        """The credentials live in the daemon, and this is how they get there.

        A provider is a row, not a value in the spec: the spec names a kind, and
        the row holds what it takes to log in. Registering it here is what makes
        ``Compute(provider=Container())`` enough on a store that has never seen one.
        """
        for provider in self._providers.values():
            await declare(self.client, provider)

    async def _upload_includes(self) -> None:
        self._spec = msgspec.structs.replace(self._spec, image=await self._packed(self._spec.image))

    async def _packed(self, image: Image) -> Image:
        """Pack the local code the image asks for, and store it where the node can reach it.

        The paths are the client's — the daemon may be somewhere else entirely — so the
        tarball is built here, uploaded as a blob, and the spec carries only its hash.
        The node reads the bytes back from the blob store when it comes up. An image
        with no includes has nothing to store and comes back as it was.
        """
        if not image.includes:
            return image

        blob = await asyncio.to_thread(usercode.tarball, image.includes, image.excludes)
        sha = await codec.digest(blob)
        await self.client.upload(f"/v1/blobs/{sha}", blob)
        return msgspec.structs.replace(image, includes_sha256=sha)

    async def _adopt(self) -> bool:
        """Take over the compute this name already holds, if its image is mutable; answer whether one was taken.

        Nothing is adopted under a name the daemon has no compute for, nor under one
        whose image is fixed or whose machines are on their way out: all of them fall
        through to the create, which answers as it always has. An adopted compute
        keeps its machines, so they must be the kind this definition asks for; its
        size and image are sent what this definition says, and only what differs is
        written.
        """
        if self._name is None:
            return False
        try:
            found = await self.client.call("GET", f"/v1/computes/{self._name}", ComputeResource)
        except SkywardError as error:
            if error.code != "not_found":
                raise
            return False
        if found.status.state in ("deleted", "deleting") or not found.spec.image.mutable:
            return False

        held = sorted((spec.provider.kind, spec.accelerator or "") for spec in found.spec.specs)
        asked = sorted((spec.provider.kind, spec.accelerator or "") for spec in self._spec.specs)
        if held != asked:
            raise RuntimeError(f"{self._name} names a compute on other machines: a different machine is a different compute, so give this one another name")

        wanted = self._spec.nodes
        current = found.spec.nodes
        image = msgspec.convert(msgspec.to_builtins(found.spec.image), Image)
        patch = ComputeSpecPatch(
            nodes=wanted if (wanted.initial, wanted.min, wanted.max) != (current.initial, current.min, current.max) else UNSET,
            image=self._spec.image if self._spec.image != image else UNSET,
        )
        if patch.nodes is not UNSET or patch.image is not UNSET:
            await writes.conditional(self.client, found.id, "PATCH", body=msgspec.json.encode(patch))
        self._id = found.id
        return True

    async def _upload_retry(self) -> None:
        """Put the pool's retry decision where the daemon and the nodes can ask it.

        A function, so it travels as a blob like the user's code does, and the spec
        carries its digest. ``None`` is written as no digest: a pool that retries
        nothing has nothing to upload.
        """
        if self._retry is not None:
            self._spec = msgspec.structs.replace(self._spec, retry=await self._store_decision(self._retry))

    async def _store_decision(self, decision: retry.Retry) -> str:
        blob = await codec.payload.encode(decision)
        sha = await codec.digest(blob)
        await self.client.upload(f"/v1/blobs/{sha}", blob)
        return sha

    async def _upload_volumes(self) -> None:
        """Put the volumes on the spec, and the credentials for them somewhere else.

        A volume with its own ``storage`` is one the daemon cannot reach on its
        own — an R2 bucket, a Wasabi bucket, anything belonging to an account no
        provider record describes. Its keys are resolved here, where the callables
        that produce them live, and uploaded as a blob; the spec carries the digest
        and nothing more, because the spec is written to the compute row and handed
        back by ``GET /v1/computes/{id}``.
        """
        if not self._volumes:
            return

        refs: list[VolumeRef] = []
        for volume in self._volumes:
            ref = VolumeRef(bucket=volume.bucket, mount=volume.mount, prefix=volume.prefix, read_only=volume.read_only, type=volume.type)
            match volume.storage:
                case None:
                    refs.append(ref)
                case storage:
                    resolved = await storage.resolve()
                    blob = msgspec.json.encode(
                        Endpoint(
                            url=resolved.endpoint,
                            access_key=_credential(resolved.access_key),
                            secret_key=_credential(resolved.secret_key),
                            path_style=resolved.path_style,
                            region=resolved.region,
                        ),
                    )
                    sha = await codec.digest(blob)
                    await self.client.upload(f"/v1/blobs/{sha}", blob)
                    refs.append(msgspec.structs.replace(ref, storage_sha256=sha))

        self._spec = msgspec.structs.replace(self._spec, volumes=tuple(refs))

    async def _claim(self) -> None:
        """Hold the compute, and say so out loud.

        The lease is the only thing standing between a killed script and machines
        that bill forever: while this process renews it, the compute is held; the
        moment renewals stop, and nothing else holds it, the reconciler is allowed to
        conclude nobody is coming back and — with ``delete_on_exit`` — tear it down.
        Other processes hold it beside this one, each under a lease of its own.
        """
        await self.client.call(
            "PUT",
            f"/v1/computes/{self._id}/leases/{self._holder}",
            LeaseResource,
            body=msgspec.json.encode(LeaseClaim(ttl_seconds=LEASE_SECONDS)),
            urgent=True,
        )

    async def _renew(self) -> None:
        """Renew the lease a third of its life apart, for as long as the pool is open.

        A renewal that found no daemon — one being restarted for longer than a request
        waits for it — is tried again at the next beat. A loop that ended with it would
        stop renewing for good, and the daemon, once back, would find a compute nobody
        holds and tear it down with its machines and whatever they were running.
        """
        while True:
            await asyncio.sleep(LEASE_SECONDS / 3)
            with suppress(httpx.TransportError):
                await self._claim()

    def _teardown(self) -> None:
        """Tear down, and stay torn down even when a ``Ctrl-C`` lands mid-teardown.

        The interrupt arrives on this thread, blocked on a result from the loop's;
        left to propagate it would skip closing the loop, and the daemon thread would
        go on running the destroy nobody is waiting for. The event loop is what has to
        be stopped last and unconditionally, because it is the thread that keeps the
        process alive.
        """
        for proxy in self._proxies:
            with suppress(Exception):
                self.loop.run(proxy.stop())
        self._proxies = []
        try:
            self.loop.run(self._cancelled())
            self._client_stack.close()
            if self._spec.delete_on_exit and self._id:
                self.loop.run(self._leave())
        finally:
            if self._leasing:
                self._leasing.cancel()
            if self._watching:
                self._watching.cancel()
            if self._following:
                self._following.cancel()
            try:
                if self._id:
                    self.loop.run(self.client.delete(f"/v1/computes/{self._id}/leases/{self._holder}", urgent=True))
            finally:
                try:
                    self.loop.run(self.client.close())
                finally:
                    self.loop.close()
                    self._loop, self._client, self._watching, self._leasing = None, None, None, None
                    self._endings, self._following = None, None

    async def _leave(self) -> None:
        """Delete the compute on the way out, unless something besides this pool holds it.

        Another process's lease, or a task that holds the compute, is somebody the
        delete would take the machines from. The compute is left to them, and to the
        reconciler, which deletes it once nothing holds it any more. It is asked while
        this pool's own lease is still on it, so that a compute this pool alone held is
        deleted here — ``requested``, and at once — rather than found unheld by a pass
        a moment later. A holder that arrives between the read and the delete loses
        its machines: the window is one request wide.
        """
        current = await self.client.call("GET", f"/v1/computes/{self._id}", ComputeResource)
        others = [lease.holder for lease in current.leases if lease.holder != self._holder]
        if not others and not current.holding:
            await self._destroy()
            return
        tasks = (f"{current.holding} task{'s' * (current.holding > 1)}",) if current.holding else ()
        notice("INFO", f"compute {current.name or current.id} stays up: still held by {', '.join((*others, *tasks))}")

    async def _destroy(self) -> None:
        """Delete the compute, and wait until the provider says the machines are gone.

        The idempotency key is the same across attempts — a rejected precondition
        created nothing.
        """
        await writes.conditional(self.client, self._id, "DELETE", headers={"Idempotency-Key": uuid.uuid4().hex})

        async with asyncio.timeout(self._shutdown_timeout):
            await self._reach("deleted")

    async def _reach(self, *states: ComputeState) -> ComputeResource:
        """Follow the compute's events; answer with the resource once it is in one of ``states``.

        The stream replays the log from the start before it follows, so a state reached
        before this subscription still arrives. The stream is narrowed to ``MOVES``, the
        frames that move the state, so every frame prompts a read — one read per change
        instead of a poll every half second — and the resource, not the event, is what
        says where the compute is: by the time the read lands it may be further on.

        ``ready`` is ready as the compute is defined now. A resize moves the generation
        on and leaves the state where it was until the reconciler has looked, so a pool
        attached right after one would otherwise open on the size it had before.
        """
        async with aclosing(self.client.events(self._id, types=MOVES)) as events:
            async for _ in events:
                current = await self.client.call("GET", f"/v1/computes/{self._id}", ComputeResource)
                caught_up = current.status.state != "ready" or current.status.observed_generation == current.generation
                if current.status.state in states and caught_up:
                    return current
        raise RuntimeError(f"the event stream for {self._id} ended before it reached {', '.join(states)}")

    async def _one[T](self, pending: Pending[T]) -> T:
        """One call's value. A future cancelled meanwhile cancels the task on the daemon as well.

        The submission is shielded from the cancel: one that lands on the POST cannot
        tell whether the daemon has the task, so the submission goes through, and the
        task it made is the one :meth:`_cancel` cancels.
        """
        submitting = asyncio.create_task(self._submit(pending, dispatch="one"))
        try:
            task = await asyncio.shield(submitting)
            blob = await self._settled(task.id)
        except asyncio.CancelledError:
            cancelling = asyncio.create_task(self._cancel(submitting))
            self._cancels.add(cancelling)
            cancelling.add_done_callback(self._cancels.discard)
            raise
        return await codec.Pickle[T]().decode(blob)

    async def _cancel(self, submitting: asyncio.Task[TaskResource]) -> None:
        """Cancel the task a cancelled call submitted, once its submission is through.

        Nobody waits on this — the future was cancelled the moment it was asked to be
        — so a cancel the daemon did not take is said on stderr: the task it was for
        goes on running. A submission that failed made no task to cancel.
        """
        await asyncio.wait((submitting,))
        if submitting.exception() is not None:
            return
        task = submitting.result()
        try:
            await writes.cancel(self.client, task.id)
        except (SkywardError, UnexpectedResponseError, httpx.TransportError) as error:
            notice("WARNING", f"task {task.id} goes on running: the daemon did not take its cancel ({error})")

    async def _cancelled(self) -> None:
        """Let every cancel still on its way reach the daemon, before the client closes under it."""
        if self._cancels:
            await asyncio.wait(self._cancels)

    async def _all[T](self, pending: Pending[T]) -> list[T]:
        """Every node's answer, in rank order.

        The result endpoint settles the task and raises what there is to raise —
        a broadcast where one node failed is a failed broadcast. It hands back
        one node's value, so the rest are collected from the executions.
        """
        task = await self._submit(pending, dispatch="all")
        await self._settled(task.id)

        settled = await self.client.call("GET", f"/v1/tasks/{task.id}", TaskResource)
        blobs = [
            await self.client.blob(f"/v1/blobs/{execution.result_sha256}")
            for execution in sorted(settled.executions, key=lambda execution: execution.rank)
            if execution.result_sha256
        ]
        return [await codec.Pickle[T]().decode(blob) for blob in blobs if blob is not None]

    async def _submit[T](self, pending: Pending[T] | Streaming[T], dispatch: Dispatch) -> TaskResource:
        code = await codec.payload.encode(pending.fn)
        function = await codec.digest(code)
        await self._register(function, pending.fn, code)

        args = await codec.payload.encode((pending.args, pending.kwargs))
        inline, stored = await self._args(args)

        match pending:
            case Streaming():
                chosen, wait = None, None
            case Pending(retry=chosen, queue_timeout=wait):
                pass

        decision: str | None | UnsetType
        match chosen:
            case None:
                decision = None
            case UnsetType():
                decision = UNSET
            case _:
                decision = await self._store_decision(chosen)

        return await self.client.call(
            "POST",
            "/v1/tasks",
            TaskResource,
            body=msgspec.json.encode(
                TaskCreate(
                    compute=self._id,
                    function=function,
                    dispatch=dispatch,
                    args_inline=inline,
                    args_sha256=stored,
                    queue_timeout_seconds=wait,
                    run_timeout_seconds=pending.timeout,
                    retry=decision,
                ),
            ),
            headers={"Idempotency-Key": uuid.uuid4().hex},
        )

    async def _register(self, function: str, fn: Callable[..., object], code: bytes) -> None:
        """Put one function's code on the daemon once, however many calls name it.

        The membership test and the upload that answers it are several awaits apart,
        which is a test that every one of six thousand submissions passes before the
        first of them has registered anything: one upload becomes six thousand, each
        with an excerpt of its own queued onto the thread pool behind it and a POST
        waiting on the connection pool they all share. A driver that asks for its whole
        campaign at once — which is how a campaign is written — spends a quarter of an
        hour there without a single task reaching the daemon.

        So the first submission starts the registration and the rest wait on the one it
        started, shielded: a caller that gives up on its own call must not cancel the
        upload the other five thousand are waiting behind. One that failed is forgotten
        rather than remembered as done, and the next call does it again.
        """

        def forget(done: asyncio.Task[None]) -> None:
            if done.cancelled() or done.exception() is not None:
                self._functions.pop(function, None)

        if function not in self._functions:
            self._functions[function] = asyncio.create_task(self._upload(function, fn, code))
            self._functions[function].add_done_callback(forget)

        await asyncio.shield(self._functions[function])

    async def _upload(self, function: str, fn: Callable[..., object], code: bytes) -> None:
        written = defined(fn)
        await self.client.upload(
            f"/v1/functions/{function}",
            code,
            headers={"X-Skyward-Function-Name": written.__name__},
        )
        if (text := await asyncio.to_thread(excerpt, written)) is not None:
            await self.client.call("PUT", f"/v1/functions/{function}/excerpt", FunctionResource, body=msgspec.json.encode(FunctionExcerpt(text=text)))

    async def _args(self, args: bytes) -> tuple[bytes | None, str | None]:
        """Small arguments ride along; big ones are uploaded and referenced."""
        if len(args) <= INLINE:
            return args, None

        sha = await codec.digest(args)
        await self.client.upload(f"/v1/blobs/{sha}", args)
        return None, sha

    async def _settled(self, task_id: str) -> bytes:
        """Wait for the outcome, however long the function takes.

        Nothing is held open while the function runs: the compute's endings are
        heard on one stream (:class:`~skyward.core.endings.Endings`), and the result
        is asked for once an attempt at this task has ended, when it answers at once.
        A 204 then is a broadcast with nodes still to finish, and the wait goes on
        until the next ending. A failure arrives as an exception from the client,
        which is why nothing here checks for one.
        """
        if self._endings is None:
            raise RuntimeError("the pool is only usable inside its `with` block")
        async with self._endings.watching(task_id) as ended:
            while True:
                await ended()
                if (blob := await self.client.blob(f"/v1/tasks/{task_id}/result")) is not None:
                    return blob

    async def _head(self) -> int | None:
        """The newest event the compute has, which its endings are followed from rather than replayed up to."""
        page = await self.client.call("GET", "/v1/events/log", Page[LogEntryResource], compute=self._id, limit=1)
        return page.items[0].sequence if page.items else None


def definition(
    specs: Sequence[Spec],
    *,
    nodes: NodeSpec = 1,
    allocation: Allocation = "spot_if_available",
    selection: Selection = "cheapest",
    image: Image = DEFAULT_IMAGE,
    plugins: Sequence[Plugin] = (),
    executor: Executor = DEFAULT_EXECUTOR,
    options: Options = DEFAULT_OPTIONS,
    delete_on_exit: bool = True,
    ttl: int = 600,
) -> ComputeSpec:
    """The compute a :class:`Compute` asks the daemon for, from the same arguments, for a caller that posts it without holding a pool."""
    return ComputeSpec(
        specs=tuple(_wire(spec) for spec in specs),
        nodes=bounds(nodes),
        allocation=allocation,
        selection=selection,
        image=image,
        worker=Worker(
            concurrency=executor.concurrency,
            executor=executor.type,
            reuse=executor.reuse,
            buffer=executor.buffer,
        ),
        options=_options(options),
        plugins=tuple(plugin.ref() for plugin in plugins),
        delete_on_exit=delete_on_exit,
        ttl=ttl,
    )


async def declare(client: Client, provider: Provider) -> None:
    """Make the daemon's account by this provider's name the one it declares, settings and credentials both.

    The account is written whole, and only when its settings are not already the
    declared ones: rewriting it drops the offers the daemon cached for it.
    """
    name = provider.name or provider.kind
    credentials, config = resolve_provider(provider)
    body = msgspec.json.encode(ProviderCreate(name=name, kind=provider.kind, credentials=credentials, config=config))
    try:
        existing = await client.call("GET", f"/v1/providers/{name}", ProviderResource)
    except SkywardError as error:
        if error.code != "not_found":
            raise
        await client.call("POST", "/v1/providers", dict[str, object], body=body)
    else:
        stored = msgspec.json.decode(msgspec.json.encode(config), type=dict[str, object])
        if existing.kind != provider.kind or existing.config != stored:
            await client.call("PUT", f"/v1/providers/{name}", dict[str, object], body=body)


async def _next[T](source: AsyncIterator[T]) -> T | None:
    """One item, or nothing left. The pull the consumer's ``for`` loop turns into."""
    return await anext(source, None)


def _options(options: Options) -> OptionsRef:
    """The operational knobs as the daemon takes them; a health checker, when there is one, overrides the plain probe."""
    wire = OptionsRef(
        ssh_connect_timeout=options.ssh_timeout,
        ssh_reconnect_attempts=options.max_provision_attempts,
        ssh_retry_delay=options.provision_retry_delay,
        provision_timeout=options.provision_timeout,
        worker_timeout=options.worker_timeout,
        autoscale_idle_timeout=options.autoscale_idle_timeout,
        autoscale_cooldown=options.autoscale_cooldown,
        task_queue_timeout=options.task_queue_timeout,
        task_run_timeout=options.task_run_timeout,
        health_command=options.health_command,
        health_interval=options.health_interval,
        health_failures=options.health_failures,
        cluster=options.cluster,
    )
    if (checker := options.health_checker) is None:
        return wire
    return msgspec.structs.replace(
        wire,
        health_interval=checker.interval,
        health_failures=checker.consecutive_failures,
        health_function=codec.dumps(checker.fn),
        health_timeout=checker.timeout,
        health_initial_delay=checker.initial_delay,
    )


def _wire(spec: Spec) -> SpecRef:
    accelerator, count, vram = canonical(spec.accelerator)
    return SpecRef(
        provider=ProviderRef(kind=spec.provider.kind, name=spec.provider.name or spec.provider.kind),
        accelerator=accelerator,
        accelerator_count=count,
        vram=vram,
        cpus=spec.cpus,
        memory_gb=spec.memory_gb,
        region=spec.region,
        disk_gb=spec.disk_gb,
        architecture=spec.architecture,
        max_hourly_cost=spec.max_hourly_cost,
    )


def _credential(value: Credential | None) -> str | None:
    """The key itself, once ``Storage.resolve`` has run every callable that produced one."""
    match value:
        case str() as key:
            return key
        case _:
            return None


