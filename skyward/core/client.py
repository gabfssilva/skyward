"""The one way the SDK reaches the control plane.

Every call is an HTTP call. Only the transport knows whether it left the
process: ``embedded`` runs the daemon here and reaches it through ASGI — no
socket, no port, no server — while ``remote`` dials one. Nothing above this
module can tell the difference, which is the point: there is a single client,
and running locally is a transport, not a second product.

:func:`connect` is what a pool actually calls, and what it usually ends up with is
``remote``: a daemon at the default address, started here if there was none. The
embedded transport is for the caller who named a database, which is the one thing
a daemon on that address cannot serve.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine, Mapping, MutableMapping
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast
from urllib.parse import urlsplit

import httpx
import msgspec

from skyward.api.v1 import LivenessResource
from skyward.core.errors import DaemonError, SkywardError, UnexpectedResponseError, refused
from skyward.shared.observability import logger, notice
from skyward.shared.version import current

if TYPE_CHECKING:
    import subprocess

    from litestar import Litestar

logger = logger.bind(component="client")

BLOB = "application/vnd.skyward.blob"
JSON = "application/json"

HOST = "127.0.0.1"
PORT = 17590
DEFAULT_URL = f"http://{HOST}:{PORT}"
"""Where ``sky server start`` binds, and so where a pool looks for one already up."""

PROBE = httpx.Timeout(None, connect=2.0)
"""How long finding out whether there is a daemon waits to be let in.

A daemon opening its database holds its address and does not listen on it yet. Linux
refuses a connection to it on the spot, and macOS leaves one hanging for over a minute,
which is as long as the probe would miss that the daemon has died, or has come up.
"""

START_TIMEOUT = 120.0
"""How long a pool waits for a daemon somebody else is starting, whose process it cannot watch."""

STARTING_SECONDS = 10.0
"""How long between one word and the next about a daemon that is up and has not answered."""

POLL_SECONDS = 0.2

RETRY_SECONDS = 30.0
"""How long a request outlives the daemon it was talking to.

A daemon bounce is seconds, and every mutating route was built to be re-asked —
submits and cancels carry an ``Idempotency-Key``, blobs are addressed by their
content, a lease renew renews. A daemon that is actually gone is a different
thing, and past this the error is the answer.
"""

NOT_A_DAEMON = (httpx.HTTPError, OSError, msgspec.DecodeError, SkywardError, UnexpectedResponseError)
"""What asking an address whether it holds a daemon can fail with.

None of it is a bug here. A closed port, a hung connection, something else
listening and answering in a shape of its own — each one means the same thing,
which is that there is no daemon of ours there to talk to.
"""

SILENCE_SECONDS = 45.0
"""How long a stream may go without a line before it is taken for dead.

The daemon says something on every stream at least every fifteen seconds — an
event, or a ``: ping`` when there is none — so three times that without a word
is a connection that died without closing: a daemon across a network that went
away, and a read that would otherwise wait on it forever.
"""

SENDS = 50
"""The requests a client has in flight at once, and the connections a remote one keeps for them.

httpcore looks over every request queued on its pool, against every connection it
holds, whenever a request comes or goes. Two thousand submissions queued there cost
some forty seconds of this process's CPU, and a compute of two hundred slots was fed
at a seventh of what it could run. So a request waits for its turn here, where
waiting costs nothing, and reaches the pool with a connection free for it. The pool
keeps every one of them when idle: with its default of twenty kept, it closes any
connection that goes idle while it holds more than twenty.

Fifty, because a daemon on this machine takes no more submissions a second past
twenty-five in flight, and the more it is handed at once the slower it places the
tasks it already has; fifty is what keeps one a hundred milliseconds away as busy.
"""

FAILURES = (SkywardError, UnexpectedResponseError, httpx.TransportError, msgspec.DecodeError)
"""What a call ends in when it is not its answer.

The daemon refused, something in between answered for it, the link stayed down
past the retries, or the answer is in a shape this build cannot read. A screen
that stays open catches these and says so; anything else is a bug and is left
to surface.
"""

CONTROL_CONNECTIONS = 2
"""The connections a remote client keeps for its lease, apart from everything else.

A burst of submissions waits its turn behind :data:`SENDS` and every port
forward holds a connection for its lifetime, so the shared connections can be
taken for longer than a lease lives. A renewal that waits behind them is a
compute the reconciler deletes as abandoned while its holder is busy using it.
"""

type Message = MutableMapping[str, Any]
type Asgi = Callable[
    [Message, Callable[[], Awaitable[Message]], Callable[[Message], Awaitable[None]]],
    Coroutine[None, None, None],
]


class Client:
    def __init__(self, http: httpx.AsyncClient, control: httpx.AsyncClient, stack: AsyncExitStack) -> None:
        self._http = http
        self._control = control
        self._stack = stack
        self._sending = asyncio.Semaphore(SENDS)

    @classmethod
    async def embedded(cls, database: Path) -> Self:
        """The whole control plane, in this process, behind the same HTTP surface.

        The imports are here rather than at module scope because the daemon's
        dependencies are an extra: a program that only talks to a remote Skyward
        should not need a web framework to do it.
        """
        from skyward.server.http.app import create_app, services
        from skyward.server.persistence.db import connect

        await connect(database)
        app = create_app(services(), logging=False)

        stack = AsyncExitStack()
        await stack.enter_async_context(app.lifespan())
        http = httpx.AsyncClient(
            transport=Embedded(asgi(app)),
            base_url="http://skyward",
            timeout=None,
        )
        await stack.enter_async_context(http)
        return cls(http, http, stack)

    @classmethod
    async def remote(cls, url: str) -> Self:
        stack = AsyncExitStack()
        http = await stack.enter_async_context(
            httpx.AsyncClient(base_url=url, timeout=None, limits=httpx.Limits(max_connections=SENDS, max_keepalive_connections=SENDS))
        )
        control = await stack.enter_async_context(
            httpx.AsyncClient(base_url=url, timeout=None, limits=httpx.Limits(max_connections=CONTROL_CONNECTIONS))
        )
        return cls(http, control, stack)

    async def liveness(self) -> LivenessResource | None:
        """What the daemon says about itself, or nothing when none answers.

        No patience here: this is the probe :func:`connect` uses to decide whether
        to start a daemon, and a probe that retries for half a minute is a daemon
        that takes half a minute to be found missing.
        """
        try:
            response = await self._http.get("/v1/health/live", timeout=PROBE)
            response.raise_for_status()
            return msgspec.json.decode(response.content, type=LivenessResource)
        except NOT_A_DAEMON:
            return None

    async def close(self) -> None:
        await self._stack.aclose()

    async def call[T](
        self,
        method: str,
        path: str,
        kind: type[T],
        /,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        urgent: bool = False,
        **query: object,
    ) -> T:
        """The route is positional, so a query of its own may be called ``path``.

        ``urgent`` rides the connections kept for the requests that keep a compute
        owned (:data:`CONTROL_CONNECTIONS`), which no long poll can occupy.
        """
        response = await self._send(method, path, body, JSON, headers, query, urgent=urgent)
        return msgspec.json.decode(response.content, type=kind)

    async def blob(self, path: str, **query: object) -> bytes | None:
        """The bytes, or None if the server had nothing to give yet (204)."""
        response = await self._send("GET", path, None, JSON, None, query)
        return response.content if response.status_code == 200 else None

    async def upload(self, path: str, body: bytes, headers: dict[str, str] | None = None) -> None:
        await self._send("PUT", path, body, BLOB, headers, {})

    async def delete(self, path: str, *, urgent: bool = False) -> None:
        """For the endpoints that answer 204 — nothing to decode, so not ``call``."""
        await self._send("DELETE", path, None, JSON, None, {}, urgent=urgent)

    async def download(self, path: str, /, **query: object) -> AsyncGenerator[bytes]:
        """A response body as raw bytes, as it arrives.

        :meth:`blob` for a body that has no length to wait for. A file on a node is
        as large as the user made it, and reading it into memory here to hand back
        one ``bytes`` would size the client to the file. Pulled a chunk at a time
        and only as the caller writes them onward, so the machine's own read is
        what the caller's disk paces.
        """
        params = {key: str(value) for key, value in query.items() if value is not None}
        async with self._http.stream("GET", path, params=params) as response:
            if response.status_code >= 400:
                await response.aread()
                raise refused(response.status_code, response.content)
            async for chunk in response.aiter_bytes():
                yield chunk

    async def frames(self, path: str) -> AsyncGenerator[bytes]:
        """The frames of a stream, as they arrive.

        The response is pulled one chunk at a time and only as the caller asks for a
        frame, which is what carries the backpressure the whole way: a consumer that
        stops reading stops the generator on the machine. Buffering the response here
        to hand back a list would throw that away and call it convenience.
        """
        async with self._http.stream("GET", path) as response:
            if response.status_code >= 400:
                await response.aread()
                raise refused(response.status_code, response.content)

            buffer = bytearray()
            async for chunk in response.aiter_bytes():
                buffer += chunk
                while len(buffer) >= 4 and len(buffer) >= 4 + int.from_bytes(buffer[:4], "big"):
                    size = int.from_bytes(buffer[:4], "big")
                    yield bytes(buffer[4 : 4 + size])
                    del buffer[: 4 + size]

    async def events(self, compute: str | None = None, *, types: tuple[str, ...] = (), after: int | None = None) -> AsyncGenerator[tuple[str, bytes]]:
        """One compute's event log, replayed and then followed, across reconnects.

        Without a compute it is the daemon's whole log, which is only reasonable
        narrowed by ``types`` — the frame names to keep, such as ``compute.created``.

        The replay is what makes subscribing late harmless: the log is in the store,
        and the stream starts at the beginning of it. Nothing said before anybody was
        listening is lost — which is the only reason the pool can print a bootstrap
        it did not subscribe to in time. ``after`` starts it past a sequence instead,
        for a reader that wants what happens next and not the history of a compute
        that has been running for a week.

        The connection is one, and it is nursed: every frame's ``id:`` is the global
        sequence, so when the transport drops — a daemon bounce, a flaky network —
        the stream reconnects with ``Last-Event-ID`` and resumes after the last event
        it delivered, never repeating one. What it cannot resume are the published
        gauges (cost, metrics, progress) that fell in the gap, which is what they are
        for. A stream that goes :data:`SILENCE_SECONDS` without a line is taken for
        dropped too. One the daemon has not answered for ``RETRY_SECONDS`` since it
        broke is a different thing, and past that the error is the answer.
        """
        cursor = str(after) if after is not None else None
        broken: float | None = None
        params: dict[str, str | tuple[str, ...]] = {**({"compute": compute} if compute else {}), **({"types": types} if types else {})}
        while True:
            headers = {"Last-Event-ID": cursor} if cursor is not None else {}
            try:
                silence = httpx.Timeout(None, read=SILENCE_SECONDS)
                async with self._http.stream("GET", "/v1/events", params=params, headers=headers, timeout=silence) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        raise refused(response.status_code, response.content)
                    event = ""
                    async for line in response.aiter_lines():
                        broken = None
                        match line.split(": ", 1):
                            case ["id", sequence]:
                                cursor = sequence
                            case ["event", name]:
                                event = name
                            case ["data", payload]:
                                yield event, payload.encode()
                            case _:
                                continue
            except (httpx.HTTPError, OSError):
                broken = time.monotonic() if broken is None else broken
                if time.monotonic() - broken >= RETRY_SECONDS:
                    raise
            else:
                broken = time.monotonic() if broken is None else broken
                if time.monotonic() - broken >= RETRY_SECONDS:
                    raise RuntimeError(f"the event stream for {compute or 'the daemon'} kept closing for {RETRY_SECONDS:.0f}s without a word")
            await asyncio.sleep(1)

    async def forward_up(self, compute: str, cid: str, port: int, route: str, chunks: AsyncIterator[bytes]) -> None:
        """Send one connection's bytes up to a node, as a streaming request body.

        The request stands open for the life of the connection: its body is the
        socket, and it ends when the socket does. The daemon opens the channel on
        the id this shares with :meth:`forward_down` and pumps the rest into the
        node. Backpressure is the body itself — the next chunk is pulled only once
        the node has taken the last.
        """
        response = await self._http.request(
            "POST",
            f"/v1/computes/{compute}/forward/up",
            content=chunks,
            params={"cid": cid, "port": str(port), "route": route},
            headers={"Content-Type": "application/octet-stream"},
        )
        if response.status_code >= 400:
            raise refused(response.status_code, response.content)

    async def forward_down(self, compute: str, cid: str) -> AsyncGenerator[bytes]:
        """The node's bytes for this connection, raw and as they arrive.

        No framing: a byte proxy has no frames to find. The stream is pulled one
        chunk at a time and only as the caller writes them onward, which is what
        carries the node's backpressure the whole way to the local socket.
        """
        async with self._http.stream("GET", f"/v1/computes/{compute}/forward/down", params={"cid": cid}) as response:
            if response.status_code >= 400:
                await response.aread()
                raise refused(response.status_code, response.content)
            async for chunk in response.aiter_bytes():
                yield chunk

    async def shell_up(
        self,
        compute: str,
        cid: str,
        rank: int | None,
        command: str | None,
        term: str,
        size: tuple[int, int],
        chunks: AsyncIterator[bytes],
    ) -> None:
        """Send one session's keystrokes up to a machine's terminal, as a streaming body.

        :meth:`forward_up` with a terminal on the far end: the request stands open for
        the life of the session, and the daemon opens the pseudo-terminal on the id
        this shares with :meth:`shell_down`.

        The machine at ``rank`` need not be ready — a terminal is offered on every
        machine the daemon has a link to — so one still booting leaves this waiting
        until it answers.
        """
        columns, rows = size
        node_at = {"node": str(rank)} if rank is not None else {}
        running = {"command": command} if command else {}
        response = await self._http.request(
            "POST",
            f"/v1/computes/{compute}/shell/up",
            content=chunks,
            params={"cid": cid, "term": term, "columns": str(columns), "rows": str(rows), **node_at, **running},
            headers={"Content-Type": "application/octet-stream"},
        )
        if response.status_code >= 400:
            raise refused(response.status_code, response.content)

    async def shell_down(self, compute: str, cid: str) -> AsyncGenerator[bytes]:
        """What the terminal paints, raw and as it arrives."""
        async with self._http.stream("GET", f"/v1/computes/{compute}/shell/down", params={"cid": cid}) as response:
            if response.status_code >= 400:
                await response.aread()
                raise refused(response.status_code, response.content)
            async for chunk in response.aiter_bytes():
                yield chunk

    async def _send(
        self,
        method: str,
        path: str,
        body: bytes | None,
        content_type: str,
        headers: dict[str, str] | None,
        query: dict[str, object],
        *,
        urgent: bool = False,
    ) -> httpx.Response:
        """One request, re-sent through a daemon bounce.

        Only transport failures are retried — a connection refused or reset is the
        daemon being restarted under us, and every route is safe to re-ask (see
        :data:`RETRY_SECONDS`). An HTTP refusal is an answer, and it stands.
        """
        deadline = asyncio.get_running_loop().time() + RETRY_SECONDS
        delay = POLL_SECONDS
        http, turn = (self._control, nullcontext()) if urgent else (self._http, self._sending)
        while True:
            try:
                async with turn:
                    response = await http.request(
                        method,
                        located(path, query),
                        content=body,
                        headers={"Content-Type": content_type, **(headers or {})},
                    )
            except httpx.TransportError:
                if asyncio.get_running_loop().time() >= deadline:
                    raise
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)
                continue
            if response.status_code >= 400:
                raise refused(response.status_code, response.content)
            return response


class Embedded(httpx.AsyncBaseTransport):
    """The in-process control plane, reached as if it were across a network.

    httpx ships an ASGI transport already, and it runs the application to completion
    and hands back the body as a list. For a request that is not a stream that is
    merely eager; for one that is, it is the whole thing gone — the generator on the
    machine would be pulled as fast as it produced, into a buffer nobody had asked
    to fill.

    So the application runs as a task and its body chunks go through a queue of one.
    The queue is the backpressure: the app cannot send a chunk until the reader has
    taken the last, and the reader is the user's ``for`` loop, six frames and one SSH
    tunnel away. Closing the response cancels the task, which closes the generator on
    the node — the same thing a dropped connection does to a real daemon.
    """

    def __init__(self, app: Asgi) -> None:
        self._app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        chunks: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=1)
        start: asyncio.Future[Message] = asyncio.get_running_loop().create_future()

        scope: Message = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.1"},
            "http_version": "1.1",
            "method": request.method,
            "headers": [(key.lower(), value) for key, value in request.headers.raw],
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path.split(b"?")[0],
            "query_string": request.url.query,
            "server": (request.url.host, request.url.port),
            "client": ("127.0.0.1", 123),
            "root_path": "",
        }

        match request.stream:
            case httpx.AsyncByteStream() as source:
                body = aiter(source)
            case _:
                raise TypeError("the embedded transport carries async requests only")
        drained = False
        disconnected = asyncio.Event()

        async def receive() -> Message:
            """The request body a chunk at a time, then nothing until the caller leaves.

            Reading the whole body up front and handing it over in one message is the
            eager case, and for a request that streams — a forwarded socket, an upload
            with no end in sight — it is the wrong one: it would wait for a body that
            closes only when the caller does. So the chunks are pulled as the app asks
            and the body is declared over only when the iterator is.

            Once it is, answering ``http.request`` again is what a server would never
            do, and what a streaming response takes as an invitation to ask once more:
            it is listening for the disconnect this is now waiting to deliver.
            """
            nonlocal drained
            if drained:
                await disconnected.wait()
                return {"type": "http.disconnect"}
            try:
                return {"type": "http.request", "body": await anext(body), "more_body": True}
            except StopAsyncIteration:
                drained = True
                return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: Message) -> None:
            match message["type"]:
                case "http.response.start" if not start.done():
                    start.set_result(message)
                case "http.response.body":
                    await chunks.put(message.get("body", b""))
                    if not message.get("more_body", False):
                        await chunks.put(None)

        async def run() -> None:
            """The application, as a task, because the response is read while it runs.

            A failure after the headers have gone out cannot become a status code, and
            it must not become silence either: nothing is awaiting this task, so an
            exception here would be swallowed and the body would simply stop.

            The end of the body is said after the application is over, and not on the
            way out of a cancellation: a cancelled request has no reader left, and a
            put into the queue it stopped draining would hold the task open for good.
            """
            try:
                await self._app(scope, receive, send)
            except Exception as exc:
                if not start.done():
                    start.set_exception(exc)
                    return
                logger.exception("the control plane failed while streaming a response")
            if not disconnected.is_set():
                await chunks.put(None)

        task = asyncio.get_running_loop().create_task(run())

        async def stream() -> AsyncGenerator[bytes]:
            """The body, and the hang-up when the reader stops reading.

            A reader that walks away is a disconnected client, and that is what the
            application is told — the same message a real server would deliver, which
            is what makes the response generator on the other side close its own
            resources instead of being killed holding them.
            """
            try:
                while (chunk := await chunks.get()) is not None:
                    if chunk:
                        yield chunk
            finally:
                disconnected.set()

        try:
            started: Message = await start
        except asyncio.CancelledError:
            disconnected.set()
            task.cancel()
            raise
        return httpx.Response(
            started["status"],
            headers=started.get("headers", []),
            stream=Body(stream(), task),
        )


class Body(httpx.AsyncByteStream):
    """The response body, and the request that is still producing it."""

    def __init__(self, chunks: AsyncGenerator[bytes], request: asyncio.Task[None]) -> None:
        self._chunks = chunks
        self._request = request

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        """Hang up, then make sure the request is really over.

        The hang-up is the polite half and does the useful work — the application
        sees a disconnected client and unwinds. The cancel is the backstop: nothing
        is awaiting the request task, so one that decided to ignore the disconnect
        would go on producing into a queue nobody is draining.
        """
        await self._chunks.aclose()
        self._request.cancel()


def asgi(app: Litestar) -> Asgi:
    """The same object, spelled the way httpx spells one.

    Litestar types the ASGI scope and messages as TypedDicts; httpx types them as
    plain mappings. They are the same dicts — the ASGI spec's — and a Litestar
    app is an ASGI app. The two vocabularies meet here and nowhere else.
    """
    return cast(Asgi, app)


async def connect(url: str | None, database: Path | None, *, strict: bool) -> Client:
    """The daemon a pool speaks to: one it was named, one already up, or one it starts.

    A pool that names no daemon looks where ``sky server start`` binds, and starts
    a daemon there when nothing answers. It does not embed one: an embedded plane
    would open the database that daemon owns the moment somebody starts one, and
    two control planes over one database are two reconcilers buying the same
    machine. The daemon it starts outlives it, which is the point of a daemon — the
    machines it bought are still running when the script ends.

    Naming a database is the one way to be the plane instead of reaching one. That
    argument says which file to serve, and a daemon holding a different one has no
    answer to it.

    ``strict`` is what a daemon on another version of skyward gets: refused, or
    warned about — see :func:`dial`.
    """
    if target := url or os.environ.get("SKYWARD_URL"):
        return await dial(target, start=False, strict=strict)

    if database is not None:
        return await Client.embedded(database)

    return await dial(DEFAULT_URL, start=True, strict=strict)


async def dial(url: str, *, start: bool, strict: bool) -> Client:
    """A client on the daemon at ``url``, once it has answered for itself.

    The handshake is the liveness call, and what it is really asking is the version:
    a daemon of another skyward serves other wire types behind the same routes, and
    what that becomes is a decode error somewhere in the middle of a provision, long
    after machines are billing. ``strict`` refuses it here, for the cost of a round
    trip. Without it the skew is only said: the version is the whole build string,
    so a daemon one commit behind differs as much as one a release behind, and
    msgspec reads past the fields it does not know — most of the time the two agree
    on every type they exchange.

    ``start`` is for the address nobody named — a daemon may be started there
    because that is where one belongs. A named url is somewhere the caller says a
    daemon already is, and binding a port over that answer would be inventing one.
    """
    client = await Client.remote(url)
    try:
        if (live := await client.liveness()) is None:
            if not start:
                raise DaemonError(f"no daemon answers at {url}")
            notice("INFO", "no server is running, starting it now")
            live = await started(client, url)
            notice("INFO", f"the daemon at {url} stays up after this run — `sky server stop` ends it")

        if live.version != (here := current()):
            theirs = f"skyward {live.version}" if live.version else "a skyward too old to say which"
            skew = f"the daemon at {url} runs {theirs}, this process runs skyward {here}"
            if strict:
                raise DaemonError(f"{skew} — stop it with `sky server stop` and run again, or point at a daemon on this version")
            notice(
                "WARNING",
                f"the daemon runs on a different skyward version ({live.version or 'unknown'} vs {here}). "
                "since it may affect usage, you may want to set Options(strict_version=True).",
            )
    except BaseException:
        await client.close()
        raise
    return client


async def started(client: Client, url: str) -> LivenessResource:
    """Start a daemon at ``url`` and wait for it to answer.

    Two pools starting at the same instant both spawn, one takes the port and the
    other dies of it. The one whose daemon died has lost nothing: the daemon it
    wanted is the other's, and it waits for that one.
    """
    from skyward.server import daemon

    host, port = address(url)
    process = daemon.spawn(host, port)
    try:
        return await answered(client, process)
    except DaemonError:
        if process.returncode != daemon.ADDRESS_TAKEN:
            raise

    notice("INFO", f"another process holds {url}, waiting for it to answer")
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if (live := await client.liveness()) is not None:
            return live
        await asyncio.sleep(POLL_SECONDS)
    raise DaemonError(f"the process that holds {url} did not answer within {START_TIMEOUT:.0f}s")


async def answered(client: Client, process: subprocess.Popen[bytes]) -> LivenessResource:
    """Wait for the daemon just started as ``process`` to answer, for as long as it is alive.

    There is no moment past which a daemon that is alive has failed. It opens its
    database before it answers, and on a file with old rows to rewrite that takes as
    long as the file is big; ending it there only means starting over. So it is said
    that it is still starting, and waited for, and only a process that ended is an error.
    Breaking the wait off leaves the daemon starting, for ``sky server stop`` to end.
    """
    from skyward.server import daemon

    began = said = time.monotonic()
    while True:
        ended = process.poll() is not None
        if (live := await client.liveness()) is not None:
            return live
        if ended:
            raise DaemonError(f"the daemon exited without answering — see {daemon.LOG_FILE}")
        if (now := time.monotonic()) - said >= STARTING_SECONDS:
            said = now
            notice("INFO", f"the daemon (pid {process.pid}) is still starting after {now - began:.0f}s — `sky server stop` ends it")
        await asyncio.sleep(POLL_SECONDS)


def located(path: str, query: Mapping[str, object]) -> httpx.URL:
    """A route and its query, as the one URL that is asked.

    A value that is ``None`` is left out and a tuple is its key repeated, which is
    how a route takes more than one of something. The query a path already
    carries is kept: httpx drops it as soon as it is handed ``params``, empty or
    not, so the two are merged here instead.
    """

    def each(value: object) -> tuple[object, ...]:
        match value:
            case None:
                return ()
            case tuple():
                return value
            case _:
                return (value,)

    return httpx.URL(path).copy_merge_params([(key, str(item)) for key, value in query.items() for item in each(value)])


def address(url: str) -> tuple[str, int]:
    """Where a daemon has to bind for ``url`` to reach it."""
    parsed = urlsplit(url)
    return parsed.hostname or HOST, parsed.port or PORT
