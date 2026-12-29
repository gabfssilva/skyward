"""Which control plane a pool ends up talking to.

A pool that names nothing does not merely look for a daemon, it starts one and
leaves it behind: the machines it bought outlive the block, and something has to
be reconciling them afterwards. So the questions here are whether it finds the
daemon already up, whether it starts one when none answers, whether it leaves
that one running, and whether it refuses one that is running another skyward.
"""

import asyncio
import os
import signal
import socket
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path

import httpx
import msgspec
import pytest

import skyward as sky
from skyward.api.v1 import ComputeResource, ComputeSpec, ComputeStatus, LeaseResource, NodeBounds, Page, ProviderResource, TaskCounts
from skyward.core import client as transport
from skyward.core.client import Client, connect, located
from skyward.core.compute import MOVES
from skyward.core.errors import DaemonError
from skyward.server import daemon
from skyward.server.persistence.db import connect as opened
from skyward.shared.schemas import ProviderCreate

pytestmark = pytest.mark.local


async def _register(url: str, name: str) -> None:
    """Write a provider row through the daemon at ``url``, so it can be looked for."""
    client = await Client.remote(url)
    try:
        body = ProviderCreate(name=name, kind="container", credentials={}, config={})
        await client.call("POST", "/v1/providers", ProviderResource, body=msgspec.json.encode(body))
    finally:
        await client.close()


async def _accounts(client: Client) -> list[str]:
    """What that client can see, and then let it go."""
    try:
        page = await client.call("GET", "/v1/providers", Page[ProviderResource])
        return [provider.name for provider in page.items]
    finally:
        await client.close()


async def _answers(url: str) -> bool:
    client = await Client.remote(url)
    try:
        return await client.liveness() is not None
    finally:
        await client.close()


def _local(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.delenv("SKYWARD_URL", raising=False)
    monkeypatch.setattr("skyward.core.client.DEFAULT_URL", url)


@pytest.fixture
def nowhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A free address with nothing at it, and somewhere of its own to put a daemon.

    The home, the pidfile, the log and the database are this test's, so a daemon
    started here is one the test can end, one that never touches ``~/.skyward``, and
    one that listens on no interface this machine's owner chose for theirs.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    _local(monkeypatch, f"http://127.0.0.1:{port}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SKYWARD_DATABASE", str(tmp_path / "started.sqlite"))
    monkeypatch.setattr(daemon, "PID_FILE", tmp_path / "server.pid")
    monkeypatch.setattr(daemon, "LOG_FILE", tmp_path / "server.log")

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        if (process := daemon.pid()) and daemon.alive(process):
            os.kill(process, signal.SIGTERM)


def describe_a_pool_that_names_no_daemon() -> None:
    def it_reaches_the_one_already_running(alone: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _local(monkeypatch, alone)

        async def resolved() -> list[str]:
            await _register(alone, "written-through-the-daemon")
            return await _accounts(await connect(None, None, strict=True))

        assert "written-through-the-daemon" in asyncio.run(resolved()), "the pool hosted its own plane instead of using the daemon"

    def it_starts_one_when_nothing_answers(nowhere: str, capsys: pytest.CaptureFixture[str]) -> None:
        async def started() -> bool:
            await (await connect(None, None, strict=True)).close()
            return await _answers(nowhere)

        assert asyncio.run(started()), "nothing was serving where the pool had just started a daemon"
        assert "no server is running, starting it now" in capsys.readouterr().err
        assert daemon.pid() is not None, "the daemon was started without a pid to stop it by"

    def it_leaves_the_daemon_it_started_running(nowhere: str) -> None:
        async def start_and_leave() -> bool:
            await (await connect(None, None, strict=True)).close()
            return await _answers(nowhere)

        assert asyncio.run(start_and_leave()), "the pool took the daemon with it"


    @pytest.mark.timeout(60)
    def it_shares_the_daemon_of_a_pool_starting_at_the_same_instant(nowhere: str, tmp_path: Path) -> None:
        """Both spawn one, and the one that loses the port dies of it before the other has answered."""

        async def together() -> bool:
            await opened(tmp_path / "started.sqlite")
            for client in await asyncio.gather(connect(None, None, strict=True), connect(None, None, strict=True)):
                await client.close()
            return await _answers(nowhere)

        assert asyncio.run(together())
        assert (process := daemon.pid()) and daemon.alive(process)

    @pytest.mark.timeout(60)
    def it_gives_up_on_an_address_that_something_else_holds(nowhere: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(transport, "START_TIMEOUT", 0.5)
        with socket.socket() as other:
            other.bind(("127.0.0.1", int(nowhere.rpartition(":")[2])))

            with pytest.raises(DaemonError, match="the process that holds"):
                asyncio.run(connect(None, None, strict=True))

        assert daemon.pid() is None, "a daemon that never had the address is not the one to stop"

    @pytest.mark.timeout(60)
    def it_starts_one_that_can_be_stopped_before_it_answers(nowhere: str, tmp_path: Path) -> None:
        """A script interrupted while the daemon opens its database leaves it behind, and `sky server stop` has to reach it."""
        held = sqlite3.connect(tmp_path / "started.sqlite")
        held.execute("PRAGMA journal_mode=WAL")
        held.execute("BEGIN IMMEDIATE")

        async def interrupted() -> bool:
            opening = asyncio.create_task(connect(None, None, strict=True))
            while daemon.pid() is None and not opening.done():
                await asyncio.sleep(0.05)
            opening.cancel()
            await asyncio.wait([opening])
            return opening.cancelled()

        try:
            assert asyncio.run(interrupted()), "the pid was there while the pool was still waiting"
            assert (process := daemon.pid()) and daemon.alive(process)
        finally:
            held.close()


def describe_a_pool_that_names_a_daemon() -> None:
    def it_starts_none_when_that_one_is_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(daemon, "PID_FILE", tmp_path / "server.pid")

        with pytest.raises(DaemonError, match="no daemon answers"):
            asyncio.run(connect("http://127.0.0.1:1", None, strict=True))

        assert not (tmp_path / "server.pid").exists(), "a named daemon that is not there is an error, not an address to bind"


def describe_a_pool_that_names_a_database() -> None:
    def it_stays_embedded_even_with_a_daemon_up(alone: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _local(monkeypatch, alone)

        async def resolved() -> list[str]:
            await _register(alone, "only-in-the-daemon")
            return await _accounts(await connect(None, tmp_path / "own.sqlite", strict=True))

        assert asyncio.run(resolved()) == [], "a named database is the file to be the plane for, not a hint"


def describe_a_daemon_running_another_skyward() -> None:
    def it_is_warned_about_and_used(alone: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        _local(monkeypatch, alone)
        monkeypatch.setattr("skyward.core.client.current", lambda: "0.0.0+other")

        async def reached() -> list[str]:
            await _register(alone, "on-another-version")
            return await _accounts(await connect(None, None, strict=False))

        assert asyncio.run(reached()) == ["on-another-version"], "a skew that is only warned about still reaches the daemon"
        warned = capsys.readouterr().err
        assert "0.0.0+other" in warned
        assert "strict_version=True" in warned, "the warning has to say how to refuse instead"

    def it_is_refused_before_a_single_machine_is_bought_when_the_pool_is_strict(alone: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _local(monkeypatch, alone)
        monkeypatch.setattr("skyward.core.client.current", lambda: "0.0.0+other")

        with pytest.raises(DaemonError, match="0.0.0\\+other") as refusal:
            asyncio.run(connect(None, None, strict=True))

        assert "sky server stop" in str(refusal.value), "the refusal has to say what to do about it"


def describe_a_daemon_that_bounces_mid_request() -> None:
    def it_is_asked_again_until_it_comes_back() -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, content=msgspec.json.encode(Page(items=(), next_cursor=None, total=None)))

        async def survive_the_bounce() -> Page[ProviderResource]:
            client = _mocked(handler)
            try:
                return await client.call("GET", "/v1/providers", Page[ProviderResource])
            finally:
                await client.close()

        page = asyncio.run(survive_the_bounce())

        assert attempts == 3, "the request must outlive the bounce, not fail on the first refused connection"
        assert page.items == ()

    def it_probes_liveness_without_waiting_for_one() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        async def probe() -> object:
            client = _mocked(handler)
            try:
                return await client.liveness()
            finally:
                await client.close()

        started = time.monotonic()

        assert asyncio.run(probe()) is None
        assert time.monotonic() - started < 1.0, "the probe decides whether to start a daemon; it must not wait for one"


def _mocked(handler: Callable[[httpx.Request], httpx.Response]) -> Client:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://skyward")
    return Client(http, http, AsyncExitStack())


def describe_a_burst_of_requests() -> None:
    def it_waits_in_the_client_for_a_connection_and_not_on_the_pool() -> None:
        """httpcore looks over every request queued on its pool whenever one comes or goes: a burst queued there costs the square of its size."""

        async def burst() -> int:
            answered = asyncio.Event()
            in_flight = most = 0

            async def held(request: httpx.Request) -> httpx.Response:
                nonlocal in_flight, most
                in_flight += 1
                most = max(most, in_flight)
                await answered.wait()
                in_flight -= 1
                return httpx.Response(200, content=b"{}")

            http = httpx.AsyncClient(transport=httpx.MockTransport(held), base_url="http://skyward")
            client = Client(http, http, AsyncExitStack())
            calls = [asyncio.create_task(client.call("POST", "/v1/tasks", dict)) for _ in range(2 * transport.SENDS)]
            try:
                await asyncio.sleep(0.1)
                answered.set()
                await asyncio.gather(*calls)
                return most
            finally:
                await client.close()

        assert asyncio.run(burst()) == transport.SENDS


def describe_leaving_a_pool_that_borrowed_a_daemon() -> None:
    def it_does_not_take_the_daemon_with_it(alone: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _local(monkeypatch, alone)

        async def borrow_and_return() -> bool:
            await (await connect(None, None, strict=True)).close()
            return await _answers(alone)

        assert asyncio.run(borrow_and_return()), "closing a borrowed client must not end the daemon it borrowed"


async def _hanging_server() -> tuple[asyncio.Server, str, list[asyncio.StreamWriter]]:
    """A daemon that answers every route but ``/hang``, which it holds open forever."""
    held: list[asyncio.StreamWriter] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        held.append(writer)
        while request := await reader.readuntil(b"\r\n\r\n"):
            if request.split(b" ", 2)[1].startswith(b"/hang"):
                await asyncio.Event().wait()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}")
            await writer.drain()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"http://127.0.0.1:{port}", held


def describe_an_urgent_call() -> None:
    def it_completes_while_every_ordinary_connection_is_held() -> None:
        async def through_a_full_pool() -> tuple[bool, dict[str, object]]:
            server, url, held = await _hanging_server()
            client = await Client.remote(url)
            hangers = [asyncio.create_task(client.call("GET", f"/hang/{index}", dict)) for index in range(transport.SENDS)]
            try:
                await asyncio.sleep(0.3)
                ordinary = asyncio.create_task(client.call("GET", "/v1/ordinary", dict))
                done, _ = await asyncio.wait({ordinary}, timeout=0.5)
                starved = not done
                ordinary.cancel()
                answer = await asyncio.wait_for(client.call("GET", "/v1/urgent", dict, urgent=True), timeout=2.0)
                return starved, answer
            finally:
                for task in hangers:
                    task.cancel()
                await asyncio.gather(*hangers, return_exceptions=True)
                await client.close()
                for writer in held:
                    writer.close()
                server.close()

        starved, answer = asyncio.run(through_a_full_pool())

        assert starved, "the ordinary connections were not all held, so the urgent call proved nothing"
        assert answer == {}, "an urgent call must not queue behind requests holding every ordinary connection"


def describe_a_route_and_its_query() -> None:
    def the_query_a_path_already_carries_is_kept() -> None:
        assert str(located("/v1/computes/cmp_1?include=nodes.replaced", {})) == "/v1/computes/cmp_1?include=nodes.replaced"

    def a_tuple_is_its_key_repeated_and_none_is_left_out() -> None:
        url = located("/v1/computes/cmp_1/metrics", {"name": ("cpu", "gpu_util"), "since": 5, "cursor": None})

        assert str(url) == "/v1/computes/cmp_1/metrics?name=cpu&name=gpu_util&since=5"

    def the_two_are_merged() -> None:
        assert str(located("/v1/tasks?compute=cmp_1", {"limit": 1})) == "/v1/tasks?compute=cmp_1&limit=1"


def describe_an_embedded_call_that_is_cancelled() -> None:
    async def it_leaves_no_request_running_behind(tmp_path: Path) -> None:
        client = await Client.embedded(tmp_path / "skyward.sqlite")
        try:
            for pause in (0.0, 0.001, 0.003, 0.01):
                calls = [asyncio.create_task(client.call("GET", "/v1/computes", Page[ComputeResource])) for _ in range(4)]
                await asyncio.sleep(pause)
                for call in calls:
                    call.cancel()
                await asyncio.gather(*calls, return_exceptions=True)
            await asyncio.sleep(0.3)

            assert [task for task in asyncio.all_tasks() if "handle_async_request" in repr(task.get_coro())] == []
        finally:
            await client.close()


type Script = Callable[[asyncio.StreamWriter], Awaitable[None]]

ENDED = b'id: 7\r\nevent: task.succeeded\r\ndata: {"type":"task.state","compute":"cmp_a","task":"tsk_a","state":"succeeded"}\r\n\r\n'


async def _silent(writer: asyncio.StreamWriter) -> None:
    await asyncio.Event().wait()


async def _ended(writer: asyncio.StreamWriter) -> None:
    writer.write(ENDED)
    await writer.drain()
    await asyncio.Event().wait()


async def _pinging(writer: asyncio.StreamWriter) -> None:
    for _ in range(12):
        writer.write(b": ping\r\n\r\n")
        await writer.drain()
        await asyncio.sleep(0.05)


async def _streaming_server(scripts: Sequence[Script]) -> tuple[asyncio.Server, str, list[str | None], list[asyncio.StreamWriter]]:
    """A daemon whose event stream plays one script per connection, remembering the ``Last-Event-ID`` each one asked from."""
    asked: list[str | None] = []
    held: list[asyncio.StreamWriter] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        held.append(writer)
        request = (await reader.readuntil(b"\r\n\r\n")).decode()
        headers = {name.lower(): value for name, _, value in (line.partition(": ") for line in request.split("\r\n")[1:]) if value}
        asked.append(headers.get("last-event-id"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        await writer.drain()
        await scripts[len(asked) - 1](writer)
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"http://127.0.0.1:{port}", asked, held


async def _first_event(scripts: Sequence[Script], after: int | None) -> tuple[tuple[str, bytes], list[str | None]]:
    server, url, asked, held = await _streaming_server(scripts)
    client = await Client.remote(url)
    events = client.events("cmp_a", after=after)
    try:
        return await asyncio.wait_for(anext(events), timeout=10), asked
    finally:
        await events.aclose()
        await client.close()
        for writer in held:
            writer.close()
        server.close()


def describe_following_the_event_stream() -> None:
    def it_starts_past_the_sequence_it_was_given_and_drops_a_connection_that_went_silent(monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(transport, "SILENCE_SECONDS", 0.2)

        (event, _), asked = asyncio.run(_first_event((_silent, _ended), after=5))

        assert event == "task.succeeded"
        assert asked == ["5", "5"], "the first connection asked from where it was told, and the second from where the first got to"

    def it_keeps_through_a_quiet_spell_longer_than_it_would_wait_for_a_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
        """A ping is the daemon speaking: a stream that heard one a moment ago and then closed is reconnected, not given up on."""
        monkeypatch.setattr(transport, "RETRY_SECONDS", 0.3)

        (event, _), asked = asyncio.run(_first_event((_pinging, _ended), after=None))

        assert event == "task.succeeded"
        assert asked == [None, None]


def describe_the_lease_of_a_pool() -> None:
    def it_is_renewed_and_released_over_the_control_connections(monkeypatch: pytest.MonkeyPatch) -> None:
        ordinary, control = _held(monkeypatch, seconds=0.8)
        claims = [path for method, path in control if method == "PUT"]

        assert not [call for call in ordinary if "/leases/" in call[1]], "a lease request went over the ordinary connections"
        assert len(claims) >= 2, "the claim and at least one renewal must go over the control connections"
        assert len(set(claims)) == 1 and claims[0].startswith("/v1/computes/c1/leases/sdk_"), "one holder, renewing its own lease"
        assert control[-1] == ("DELETE", claims[0]), "the release must go over the control connections"

    def it_goes_on_renewing_after_a_renewal_found_no_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
        claim = sky.Compute._claim
        claims = 0

        async def away_once(pool: sky.Compute) -> None:
            nonlocal claims
            claims += 1
            if claims == 2:
                raise httpx.ConnectError("the daemon is being restarted")
            await claim(pool)

        monkeypatch.setattr(sky.Compute, "_claim", away_once)

        _, control = _held(monkeypatch, seconds=1.2)

        assert len([method for method, _ in control if method == "PUT"]) >= 3, "a daemon away for longer than a request's patience must not end the renewals"


def describe_leaving_a_pool_that_deletes_on_exit() -> None:
    def held_by_nothing_else_it_deletes_the_compute(monkeypatch: pytest.MonkeyPatch) -> None:
        ordinary, _ = _held(monkeypatch, seconds=0, delete_on_exit=True)

        assert ("DELETE", "/v1/computes/c1") in ordinary

    def beside_another_process_holding_it_it_leaves_the_compute_up(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        ordinary, control = _held(monkeypatch, seconds=0, delete_on_exit=True, holders=("sdk_other",))

        assert ("DELETE", "/v1/computes/c1") not in ordinary, "the other process's machines are not this pool's to take"
        assert control[-1][0] == "DELETE", "its own lease is let go of all the same"
        assert "still held by sdk_other" in capsys.readouterr().err

    def beside_a_task_holding_it_it_leaves_the_compute_up(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        ordinary, _ = _held(monkeypatch, seconds=0, delete_on_exit=True, holding=2)

        assert ("DELETE", "/v1/computes/c1") not in ordinary
        assert "still held by 2 tasks" in capsys.readouterr().err


def _held(
    monkeypatch: pytest.MonkeyPatch,
    seconds: float,
    *,
    delete_on_exit: bool = False,
    holders: Sequence[str] = (),
    holding: int = 0,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Hold an attached pool for ``seconds``, renewing every third of a second; the calls on the ordinary and the control connections.

    ``holders`` are the other processes holding the compute, beside the pool's own lease, and ``holding`` the tasks that
    hold it. A delete moves the compute to ``deleted`` on the next read, which is what the pool waits for.
    """
    ordinary: list[tuple[str, str]] = []
    control: list[tuple[str, str]] = []
    resource = ComputeResource(
        id="c1",
        name="attached",
        revision=1,
        generation=1,
        created_at=datetime.now(UTC),
        status=ComputeStatus(state="ready", observed_generation=1, last_error=None),
        spec=ComputeSpec(specs=(), nodes=NodeBounds(initial=1)),
        provider=None,
        offer=None,
        leases=tuple(LeaseResource(holder=holder, expires_at=datetime.now(UTC)) for holder in holders),
        holding=holding,
        cost=0.0,
        rate=0.0,
        tasks=TaskCounts(queued=0, running=0, succeeded=0, failed=0, cancelled=0, timed_out=0, indeterminate=0),
        placement=None,
        ended=None,
        nodes=(),
    )

    def main(request: httpx.Request) -> httpx.Response:
        ordinary.append((request.method, request.url.path))
        match request.url.path:
            case "/v1/events/log":
                return httpx.Response(200, content=msgspec.json.encode(Page(items=(), next_cursor=None, total=None)))
            case "/v1/events" if "task.succeeded" in request.url.params.get_list("types"):
                return httpx.Response(200, text="")
            case "/v1/events":
                return httpx.Response(200, text=f"id: 1\nevent: {MOVES[0]}\ndata: {{}}\n\n")
            case "/v1/computes/c1" if ("DELETE", "/v1/computes/c1") in ordinary:
                gone = msgspec.structs.replace(resource, status=ComputeStatus(state="deleted", observed_generation=1, last_error=None))
                return httpx.Response(200, content=msgspec.json.encode(gone))
            case "/v1/computes/c1":
                return httpx.Response(200, content=msgspec.json.encode(resource))
            case _:
                return httpx.Response(200, content=b"{}")

    def lease(request: httpx.Request) -> httpx.Response:
        control.append((request.method, request.url.path))
        held = LeaseResource(holder=request.url.path.rsplit("/", 1)[-1], expires_at=datetime.now(UTC))
        return httpx.Response(204) if request.method == "DELETE" else httpx.Response(200, content=msgspec.json.encode(held))

    async def fake_connect(url: str | None, database: Path | None, *, strict: bool) -> Client:
        http = httpx.AsyncClient(transport=httpx.MockTransport(main), base_url="http://skyward")
        kept = httpx.AsyncClient(transport=httpx.MockTransport(lease), base_url="http://skyward")
        return Client(http, kept, AsyncExitStack())

    monkeypatch.setattr("skyward.core.compute.connect", fake_connect)
    monkeypatch.setattr("skyward.core.compute.LEASE_SECONDS", 1)

    with sky.Compute.attached("c1", console=False, delete_on_exit=delete_on_exit):
        time.sleep(seconds)

    return ordinary, control
