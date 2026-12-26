"""How a worker dials the peers it shares no network with: a loopback listener per peer, relaying to its URL.

The websocat here is a stand-in that listens where it is told and answers every connection with the URL it would
have opened, which is what a dial through it reaches.
"""

import socket
import sys
import time
from pathlib import Path

import pytest

from skyward.worker.relay import Relays

pytestmark = pytest.mark.unit

WEBSOCAT = f"""#!{sys.executable}
import socket, sys
port = int(sys.argv[3].rpartition(":")[2])
server = socket.create_server(("127.0.0.1", port))
while True:
    connection, _ = server.accept()
    connection.sendall(sys.argv[4].encode())
    connection.close()
"""


@pytest.fixture
def websocat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "websocat"
    path.write_text(WEBSOCAT)
    path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def reached(address: str) -> str:
    """What answers at ``address``, once something listens there."""
    host, _, port = address.rpartition(":")
    deadline = time.monotonic() + 10
    while True:
        try:
            with socket.create_connection((host, int(port)), timeout=1) as connection:
                return connection.recv(256).decode()
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def describe_dialling_a_peer() -> None:
    @pytest.mark.usefixtures("websocat")
    def it_reaches_the_peers_url() -> None:
        with Relays("wss://{host}/casty", "me.salad.cloud:25520", 25520) as relays:
            assert reached(relays.dial("peer-a.salad.cloud:25520")) == "wss://peer-a.salad.cloud/casty"

    @pytest.mark.usefixtures("websocat")
    def it_keeps_one_listener_per_peer() -> None:
        with Relays("wss://{host}/casty", "me.salad.cloud:25520", 25520) as relays:
            first = relays.dial("peer-a.salad.cloud:25520")

            assert relays.dial("peer-a.salad.cloud:25520") == first, "every dial to a peer goes through the same port"
            assert relays.dial("peer-b.salad.cloud:25520") != first, "and another peer has its own"

    @pytest.mark.usefixtures("websocat")
    def it_starts_a_listener_again_once_it_died() -> None:
        with Relays("wss://{host}/casty", "me.salad.cloud:25520", 25520) as relays:
            first = relays.dial("peer-a.salad.cloud:25520")
            reached(first)
            for _, process in relays._listeners.values():
                process.kill()
                process.wait()

            again = relays.dial("peer-a.salad.cloud:25520")

            assert again != first
            assert reached(again) == "wss://peer-a.salad.cloud/casty"

    @pytest.mark.usefixtures("websocat")
    def it_dials_itself_on_loopback() -> None:
        with Relays("wss://{host}/casty", "me.salad.cloud:25520", 25520) as relays:
            assert relays.dial("me.salad.cloud:25520") == "127.0.0.1:25520"
            assert relays._listeners == {}, "its own address is never relayed"

    @pytest.mark.usefixtures("websocat")
    def it_stops_its_listeners_when_it_ends() -> None:
        with Relays("wss://{host}/casty", "me.salad.cloud:25520", 25520) as relays:
            relays.dial("peer-a.salad.cloud:25520")
            processes = [process for _, process in relays._listeners.values()]

        assert all(process.poll() is not None for process in processes)


def describe_a_machine_without_websocat() -> None:
    def it_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("PATH", str(tmp_path))

        with pytest.raises(RuntimeError, match="no websocat"):
            Relays("wss://{host}/casty", "me.salad.cloud:25520", 25520)
