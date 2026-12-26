"""How a worker reaches the peers it shares no network with.

Some providers give their machines no network between them, only a way in from the outside: Salad's container
gateway, a WebSocket per connection. There the node is handed a peer URL, with ``{host}`` where a peer's advertised
host goes, and casty's ``address_map`` turns each peer's address into a loopback port. Behind each port is a websocat
listening on it, which opens a WebSocket to the peer's URL for every connection casty makes over it. A link the
gateway cuts is then a connection casty sees close, and the next dial is a new WebSocket.

A peer's listener is started on the first dial to it, and again once it has died. The dial that started it can find
nobody listening yet, and casty dials again.

What websocat says goes to the worker's stderr: a gateway that refuses one peer while the daemon still reaches the node
leaves two clusters and nothing else to tell why.
"""

import contextlib
import shutil
import socket
import subprocess
from types import TracebackType
from typing import Self


class Relays:
    """The listeners of one worker, one per peer it has dialled.

    Parameters
    ----------
    url
        The URL a peer is reached at, with ``{host}`` for its advertised host.
    advertised
        This worker's own advertised address, which is dialled on loopback and never relayed.
    port
        The port this worker's cluster listens on.
    """

    def __init__(self, url: str, advertised: str, port: int) -> None:
        websocat = shutil.which("websocat")
        if websocat is None:
            raise RuntimeError(f"peers are reached at {url}, and this machine has no websocat to open it with")
        self._websocat = websocat
        self._url = url
        self._advertised = advertised
        self._port = port
        self._listeners: dict[str, tuple[int, subprocess.Popen[bytes]]] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        for _, process in self._listeners.values():
            process.terminate()
        for _, process in self._listeners.values():
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)

    def dial(self, address: str) -> str:
        """The loopback address casty dials for ``address``: its own port, or the listener relaying to that peer."""
        if address == self._advertised:
            return f"127.0.0.1:{self._port}"
        host = address.rpartition(":")[0]
        match self._listeners.get(host):
            case (port, process) if process.poll() is None:
                return f"127.0.0.1:{port}"
            case _:
                port = _free_port()
                command = [self._websocat, "--binary", "--exit-on-eof", f"tcp-l:127.0.0.1:{port}", self._url.format(host=host)]
                self._listeners[host] = (port, subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL))
                return f"127.0.0.1:{port}"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
