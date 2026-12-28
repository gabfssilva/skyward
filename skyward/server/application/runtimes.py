"""The half of a compute that cannot be written down.

A row survives the daemon; an SSH connection does not. Everything here is the
live counterpart of what the store remembers — the open channels, the forwarded
ports, the casty client that dials them — and all of it is rebuilt from the store
when a daemon comes up, never recovered from it.

There is exactly one of these per compute per process, and a compute is meant to be
reconciled by one daemon: two daemons holding SSH connections to the same machines
would both believe they were the one bootstrapping it. A compute's leases are its
clients' and say nothing about which daemon holds these.
"""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp

import asyncssh
import casty

from skyward.server.application.node import DEFAULT_OPTIONS, Node
from skyward.server.application.ports import Route, Target
from skyward.server.application.source import Source, resolve
from skyward.server.application.ssh import CHUNK, Channel, Pty, Result, SshUnavailableError
from skyward.shared.errors import ComputeNotConnectedError
from skyward.shared.observability import logger
from skyward.shared.provider import Machine
from skyward.shared.schemas import Executor, Image, NodeState, Options, PhaseMark, PluginRef, SkywardSource
from skyward.shared.tls import Authority, identity
from skyward.worker import worker
from skyward.worker.journal import Console, Emitted, Metric

logger = logger.bind(component="runtimes")

type Listener = Callable[[str, str, NodeState, str | None, str | None], None]
"""(compute, node, state, error, image)"""

type Output = Callable[[str, str, tuple[Console | Emitted, ...]], Awaitable[None]]
"""(compute, node, lines)"""

type Sample = Callable[[str, str, Metric], Awaitable[None]]
"""(compute, node, reading)"""

type Phased = Callable[[str, str, PhaseMark, str, str | None], Awaitable[None]]
"""(compute, node, event, phase, error)"""

THREADS = 2
"""The threads casty's transport runs on, shared by every client this daemon holds — one per compute, or per node."""

DIAL = 30.0
"""How long a new client may take to reach a worker before the dial is given up on.

casty keeps dialling until a seed answers, and a seed behind a tunnel that is down
answers nobody: without a bound, whatever needed the client would wait for as long
as the tunnel does.
"""

UP = ("alive", "suspect")

MEMBERSHIP = 30.0
"""How long a worker that is up may be missing from the client's view before it is not merely late.

Joining a formed cluster is the slow side of membership — measured at over a minute on
RunPod — but this is not that wait: by the time anything asks for a member, the node has
answered the daemon, and a worker that answers is a worker that joined.
"""

STOPPED = "the system has stopped"
"""What casty says, in a bare ``RuntimeError``, to whoever uses a client after it was stopped."""


class ClientStoppedError(casty.Unavailable):
    """The client was stopped before it was used, so nothing was sent through it.

    A client is shared, and whoever dials again stops it under everybody else holding
    it. An ask already on its way then dies as ``casty.Unavailable``, and may have
    arrived; this one never left.
    """


UNREACHED = (casty.Unavailable, TimeoutError, ComputeNotConnectedError, SshUnavailableError)
"""What asking a worker raises when the worker was not reached, or its answer was not."""


@contextmanager
def stopped_as_unavailable() -> Iterator[None]:
    """Raise casty's ``RuntimeError`` for a stopped client as :class:`ClientStoppedError`, and leave every other one alone."""
    try:
        yield
    except RuntimeError as exc:
        if exc.args != (STOPPED,):
            raise
        raise ClientStoppedError(STOPPED) from exc


def keypair() -> tuple[str, str]:
    """A key for one compute, and only for it.

    Per compute rather than per installation: a machine rented from a marketplace
    is a machine somebody else administers, and a key that opens every compute the
    user has ever run is a key that should not be on it.
    """
    key = asyncssh.generate_private_key("ssh-ed25519")
    return key.export_private_key().decode(), key.export_public_key().decode()


def public_key(private: str) -> str:
    """The public half of a compute's private key, to re-import it into another region.

    A region-fallback launch binds the same compute into a second region, which has
    to carry the same key: the private half is what the store kept, so the public half
    is recovered from it rather than minting a new pair the running machines reject.
    """
    return asyncssh.import_private_key(private).export_public_key().decode()


class Runtime:
    """One compute's live machinery.

    Nodes are held by node id — the store's name for them — because that is what
    the reconciler and the task manager both speak. The casty client is built
    lazily, on the first thing that needs to talk to a worker, because there is
    nothing to connect to until a node says it is ready.
    """

    def __init__(
        self,
        compute: str,
        skyward: SkywardSource,
        private_key: str,
        cluster: bool = True,
        authority: Authority | None = None,
        transport: casty.Runtime | None = None,
    ) -> None:
        self.compute = compute
        self.private_key = private_key
        self.cluster = cluster
        self.authority = authority
        """What signed every member of this compute, and refuses everybody else.

        Null on a compute bound before there was one. The workers on it were started
        without material and would not understand a client that presented any.
        """
        self.nodes: dict[str, Node] = {}
        self.dispatched: set[str] = set()
        """Executions already in flight. Two coalesced reconciles must not both send one."""
        self.recorded: dict[str, set[str]] = {}
        """Executions whose outcome the store holds, by node id, that the node's worker has not been told of.

        A worker keeps every outcome until somebody says it is safe to drop, since a
        daemon that lost the call carrying one asks for it again. The telling rides on
        the next attempt sent to that node.
        """

        self._claims: set[str] = set()
        """Machines a connect is mid-flight for, before there is a node to hold."""

        self._absent: set[str] = set()
        """Nodes this client has already been dialled again over, for as long as it lasts."""

        self._door: str | None = None
        """The machine that was given the cluster to open, while there is no cluster yet."""

        self._skyward: SkywardSource = skyward
        self._source: asyncio.Task[Source] | None = None
        """The one resolution of what every node installs: in flight, done, or not yet asked for."""

        self._transport = transport
        """The threads this compute's clients run on, shared with the daemon's other computes. ``None`` is casty's
        default: threads of their own."""
        self._systems: dict[str | None, casty.Client] = {}
        self._tunnels: dict[str, str] = {}
        self._tls: casty.TLS | None = None
        self._directory: Path | None = None
        self._dialling: dict[str | None, asyncio.Task[casty.Client]] = {}
        """The dial in flight for each client, by the key it will be held under in ``_systems``.

        One per client and not one per compute: on a standalone compute a node nobody
        can reach spends the whole of :data:`DIAL`, and the others must not wait for it."""
        self._cursor = 0
        """Where the next forwarded connection lands in the round-robin."""
        self._closed = False
        """Whether :meth:`close` was called, after which nothing is dialled."""

    def track(self, node_id: str, node: Node) -> None:
        self.nodes[node_id] = node

    def forget(self, node_id: str) -> None:
        self.nodes.pop(node_id, None)

    def claim(self, node_id: str) -> bool:
        """Reserve one machine for the connect that is about to build its node.

        The reconciler re-offers ``node.connect`` on every tick, and membership in
        :attr:`nodes` only exists once the node is built — several awaits after the
        connector checked for it. Two offers a tick apart would both pass that
        check and hold two SSH channels, and two connect deadlines, to the same
        machine. The claim is synchronous, so the second offer stops here.
        """
        if node_id in self._claims or node_id in self.nodes:
            return False
        self._claims.add(node_id)
        return True

    def release(self, node_id: str) -> None:
        """Let a claim go, whether the node was built or the connect died trying.

        Harmless after :meth:`track` — a tracked node refuses the next claim by
        membership — and necessary after a failure, or the machine could never be
        picked up again.
        """
        self._claims.discard(node_id)

    def opens(self, node_id: str, formed: bool) -> bool:
        """Whether this machine starts the cluster rather than knocking on it.

        Somebody has to be the door, and which machine it is cannot be read off the
        rows: an address arrives when the provider hands the machine over, not in rank
        order, so two connects a second apart both find themselves the lowest-ranked
        node with an address and each opens a cluster of its own. What is left is a
        compute split in two, with this daemon inside whichever half it dialled first
        and the workers in the other one unreachable — alive, idle and paid for.

        So the door is *given* to the first machine that asks, and not worked out from
        who else is here: a compute opens all of its machines together, and every one
        of fifteen connects a moment apart finds fourteen others already claimed. An
        answer derived from that is no for all fifteen, and a compute where nobody
        opens the cluster is fifteen workers waiting out the seed timeout, dying, and
        being started again to wait it out once more.

        Nobody opens a second one: once a worker is up there is something to knock on.
        ``formed`` is that fact as the store has it, which is the half this process
        cannot see — a daemon that restarted onto a running compute holds nothing yet,
        and the machine it is about to take hold of must not be told to open a cluster
        beside the one its peers are already in.

        The door is given again only while there is no cluster at all and the machine
        holding it is gone — a connect that died on the way, and a door nobody is
        standing in. A compute with no cluster has no door: every worker on it is
        alone by design.
        """
        if not self.cluster:
            return True
        if formed or self.ready:
            return False
        if self._door not in self._claims | {held for held, node in self.nodes.items() if node.held}:
            self._door = node_id
        return self._door == node_id

    async def source(self) -> Source:
        """What every node of this compute installs, resolved once for all of them.

        The connector is offered every held machine on every pass, and a local skyward
        is a ``uv build``: resolved per connect, that is a build per node per tick. The
        first node that needs it starts the resolution, the ones arriving while it runs
        wait on the same one — shielded, so a connect cancelled while waiting does not
        cancel it for the rest — and one that failed is forgotten, so the next connect
        tries again.

        Once per compute and not once per daemon. Every node of a compute has to install
        the same bytes, but the checkout a local wheel is built from goes on being edited
        while the daemon runs — that is how unpublished code reaches a machine at all —
        so a later compute gets the checkout as it is then, not the first wheel this
        daemon happened to build.
        """

        def forget(done: asyncio.Task[Source]) -> None:
            if done.cancelled() or done.exception() is not None:
                self._source = None

        if self._source is None:
            self._source = asyncio.create_task(resolve(self._skyward))
            self._source.add_done_callback(forget)

        return await asyncio.shield(self._source)

    async def detach(self, node_id: str) -> None:
        """Let go of one machine on purpose, before it is terminated.

        A machine torn down under us drops its SSH link, and a channel that learns
        of the drop before it is told the teardown was deliberate warns and burns its
        reconnect budget chasing a machine that is not coming back. Closing the node
        here makes the drop expected: the channel is already down when the link goes.

        The node stays in the map, closed. It is what tells :meth:`Connector.connect`
        this machine is already in hand — dropping it would let a ``node.connect`` in
        flight from when the node was alive re-adopt a machine that is on its way out.
        Its tunnel is cleared so the live cluster stops routing to it at once. A dial
        still looking for a standalone node's worker is cancelled: nothing else would
        end it before its deadline.
        """
        if not self.cluster and (dial := self._dialling.get(node_id)):
            dial.cancel()
        if node := self.nodes.get(node_id):
            logger.bind(compute_id=self.compute, node_id=node_id).debug("letting go of the connection")
            await node.close()
            node.tunnel = None
            self._refresh()
        if not self.cluster and (system := self._systems.pop(node_id, None)):
            await system.__aexit__(None, None, None)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def ready(self) -> tuple[str, ...]:
        return tuple(node_id for node_id, node in self.nodes.items() if node.tunnel)

    @property
    def reachable(self) -> tuple[str, ...]:
        """The ready nodes whose link is up this instant.

        A ready node with its SSH channel mid-reconnect is a worker that is alive
        and cannot be dialled: the tunnel to it is a local port nobody is
        listening on until the channel is back. Some providers cut every link on
        a clock — Salad's gateway ends a connection after about two hundred
        seconds — so this is a state a node visits regularly, not a failure.
        """
        return tuple(node_id for node_id in self.ready if self.nodes[node_id].linked)

    @property
    def held(self) -> tuple[str, ...]:
        """The machines this daemon has a channel to, lowest rank first.

        Wider than :attr:`ready`, and deliberately so: the channel is dialled the
        moment a machine has an address, which is the whole bootstrap before it is
        ready — and those are the minutes somebody wants to be let into it, to watch
        a driver install or find out why it never finished.
        """
        return tuple(node_id for node_id, node in sorted(self.nodes.items(), key=lambda entry: entry[1]._rank) if node.held)

    async def system(self, node_id: str | None = None) -> casty.Client:
        """The client, dialling every worker through its own tunnel.

        The address map is the whole trick. Workers advertise themselves on the
        private network, where they can reach each other and the daemon cannot;
        every address they hand out is rewritten to the local port that tunnels to
        it. The dict is live — a node that becomes ready after the client
        connected is reachable through the same map, and casty asks the map on every
        dial, so a tunnel that comes back on another port is followed.

        Whoever needs a client that is being dialled waits on that one dial, and a
        waiter that gives up does not take it from the rest. On a standalone compute a
        node that was let go of raises :class:`SshUnavailableError`, whether it went
        before the dial or during it, and so does any compute whose runtime was closed.
        """
        self._refuse_gone(node_id)
        if self.cluster:
            key = None
            seeds = tuple(self.nodes[ready].seed for ready in self.ready)
            if len(set(seeds)) != len(seeds):
                raise RuntimeError(f"compute {self.compute} has nodes sharing an address — a cluster cannot tell their workers apart")
        else:
            if node_id is None:
                raise ValueError("a standalone runtime needs the node whose worker it should reach")
            key = node_id
            seeds = (self.nodes[node_id].seed,)

        self._refresh()
        if key in self._systems:
            return self._systems[key]
        if not seeds:
            raise RuntimeError(f"compute {self.compute} has no ready node to connect to")

        def forget(done: asyncio.Task[casty.Client]) -> None:
            self._dialling.pop(key, None)
            if not done.cancelled():
                done.exception()

        if key not in self._dialling:
            self._dialling[key] = asyncio.create_task(self._dial(key, seeds))
            self._dialling[key].add_done_callback(forget)

        dial = self._dialling[key]
        await asyncio.wait((dial,))
        if dial.cancelled():
            raise SshUnavailableError(f"compute {self.compute} let go of {node_id or 'its workers'} while it was being dialled")
        self._refuse_gone(node_id)
        return dial.result()

    def address_map(self, node_id: str | None) -> Callable[[str], str]:
        """How one client turns an advertised address into something it can dial.

        The cluster client resolves through the shared map, keyed by what each
        worker advertises — unique there, because a cluster only exists on a
        private network. A standalone client belongs to one node, and that node's
        advertised address is not its identity: two marketplace machines behind
        the same NAT advertise the same ``host:port``, and a map keyed by it would
        route both clients to whichever tunnel registered last. So the standalone
        client ignores the address entirely and dials its own node's tunnel, read
        live because an SSH reconnect moves it.
        """
        if node_id is None:
            return lambda addr: self._tunnels.get(addr, addr)

        def via(addr: str) -> str:
            node = self.nodes.get(node_id)
            return f"127.0.0.1:{node.tunnel}" if node and node.tunnel else addr

        return via

    async def retopology(self, node_id: str, peers: tuple[str, ...]) -> None:
        """Tell one running worker that the compute is a different size than it was.

        The worker's environment was written when it started, and a resize does not
        restart anybody — that is the point of a resize. So the new world is pushed
        to the nodes that were already here, and only when it actually changed: a
        node that has just come up was started with it.

        Offered on every tick, so a node whose link is down is left to a later one, and
        so is one that could not be reached: its peers stay as they were, which is what
        offers it again.
        """
        node = self.nodes.get(node_id)
        if node is None or not node.held or node.peers == peers or node_id not in self.reachable:
            return

        log = logger.bind(compute_id=self.compute, node_id=node_id)
        log.debug("telling the worker the world is now {} nodes", len(peers))
        try:
            with stopped_as_unavailable():
                await (await self.control(node_id)).ask(worker.Topology(peers))
        except UNREACHED as exc:
            log.debug("the worker was not told; the next pass tells it again: {}", exc)
            return
        node.peers = peers

    async def refresh(self, node_id: str, image: Image, user_code: bytes | None, applied: str) -> None:
        """Send one ready node through a refresh, and let the worker go so it can be started on the new image.

        The order matters. The node resets its phase waiters synchronously, before
        this asks the worker to shut down: the shutdown phase may land on the journal
        before the node's task reaches its first await, and a waiter reset after that
        would wait for a phase that already came and went.

        The ask's failure is not the refresh's. A worker that cannot be reached is a
        worker the node waits for through its own bootstrap phases, and the node fails
        the refresh at its timeout; raising here would fail it sooner for a reason it
        can recover from. Where the client is the only seed to the cluster, the next
        call dials it again, from whatever is ready then.

        The reconciler offers the refresh on every tick for as long as the row says
        the node is bootstrapping on another image, and the node takes only the
        first. The shutdown goes with that one alone: asked again while a refresh
        runs, it would reach whichever worker answers, which may already be the new
        one, and a new worker told to leave is a machine with no worker at all.
        """
        node = self.nodes.get(node_id)
        if node is None or not node.held or not node.refresh(image, user_code, applied):
            return

        try:
            with stopped_as_unavailable():
                await (await self.control(node_id)).ask(worker.Shutdown())
        except UNREACHED as exc:
            logger.bind(compute_id=self.compute, node_id=node_id).warning("the worker did not answer the shutdown: {}", exc)

        if self.cluster and len(self.ready) == 1 and (system := self._systems.get(None)):
            await self._redial(node_id, system)

    async def execution(self, node_id: str, execution_id: str) -> casty.Ref[worker.ExecutionMessage]:
        """The key one attempt lives at, on the worker of the node it was placed on."""
        system, member = await self._reach(node_id)
        return system.ref(worker.execution, execution_id, at=member)

    async def control(self, node_id: str) -> casty.Ref[worker.ControlMessage]:
        """The key the questions about one node go to."""
        system, member = await self._reach(node_id)
        return system.ref(worker.control, worker.CONTROL, at=member)

    async def member(self, node_id: str) -> casty.Member:
        """The cluster member that is one node's worker."""
        _, member = await self._reach(node_id)
        return member

    async def linked(self, node_id: str) -> None:
        """Until the SSH link to one node is up, which it may already be.

        A worker behind a link that is down is alive and cannot be dialled, so a
        caller that lost a call to it waits here for the link rather than asking
        again and again whether it is back. Raises :class:`SshUnavailableError` once
        the node's channel has given up or been closed, or this runtime no longer
        holds the node: either way that link is not coming back.
        """
        node = self.nodes.get(node_id)
        if node is None:
            raise SshUnavailableError(f"compute {self.compute} holds no node {node_id}")
        await node._ssh.ready()

    async def open_channel(self, remote_port: int, route: Route = "round_robin") -> Channel:
        """One TCP channel to a ready node's port, chosen by ``route``.

        Round-robin over the nodes ready right now — the same set the live cluster
        routes to — so a port served on every node is spread across them one
        connection at a time. The channel rides that node's existing SSH link,
        opened per connection rather than held open the way the worker tunnel is.
        """
        ready = self.ready
        if not ready:
            raise RuntimeError(f"compute {self.compute} has no ready node to reach")

        match route:
            case "round_robin":
                node = self.nodes[ready[self._cursor % len(ready)]]
                self._cursor += 1

        return await node._ssh.open_connection("127.0.0.1", remote_port)

    async def open_shell(
        self,
        rank: int | None = None,
        command: str | None = None,
        term: str = "xterm-256color",
        size: tuple[int, int] = (80, 24),
    ) -> Pty:
        """A pseudo-terminal on the machine at one rank, or on the lowest one held.

        Deliberately not round-robin, which is what a forward does: a forward is one
        connection among many to a service replicated across the compute, and a shell
        is a person. Somebody who opens a terminal, reads a file and opens another
        expects the same machine both times, so the choice is either the rank they
        named or the lowest one there is — never the next in a rotation.

        Held rather than ready, because a terminal is largely how a bootstrap that is
        going wrong gets watched: waiting for the worker would be waiting for the very
        thing the person is trying to find out about. The channel does the waiting — a
        machine still booting takes the session at the moment it answers, and one that
        gives up while it is waiting is refused here by name rather than raised through
        as whatever the ssh layer called it.
        """
        held = self.held
        if not held:
            raise ComputeNotConnectedError(f"compute {self.compute} has no machine this daemon holds a link to", compute=self.compute)

        seats = {self.nodes[node_id]._rank: node_id for node_id in held}
        match rank:
            case None:
                chosen = held[0]
            case named if named in seats:
                chosen = seats[named]
            case named:
                raise ComputeNotConnectedError(
                    f"compute {self.compute} has no machine at rank {named} this daemon holds a link to — "
                    f"it holds rank(s) {', '.join(str(seat) for seat in seats)}",
                    compute=self.compute,
                    rank=named,
                )

        try:
            return await self.nodes[chosen]._ssh.open_shell(command, term, size)
        except SshUnavailableError as gone:
            raise ComputeNotConnectedError(
                f"compute {self.compute} lost its link to the machine at rank {self.nodes[chosen]._rank} before the terminal opened",
                compute=self.compute,
                rank=self.nodes[chosen]._rank,
            ) from gone

    def _select(self, target: Target) -> tuple[str, ...]:
        """The ready nodes an operation lands on.

        ``all`` is every node ready right now, so an operation reaches the compute
        the caller can see and not the one it was asked for. A rank is the single
        node holding it, and a rank that is not ready is refused rather than
        skipped: a write nobody performed is not a write that succeeded everywhere.
        """
        ready = self.ready
        if not ready:
            raise ComputeNotConnectedError(f"compute {self.compute} has no ready node to reach", compute=self.compute)

        match target:
            case "all":
                return ready
            case rank:
                chosen = tuple(node_id for node_id in ready if self.nodes[node_id]._rank == rank)
                if not chosen:
                    raise ComputeNotConnectedError(f"compute {self.compute} has no ready node at rank {rank}", compute=self.compute)
                return chosen

    async def run(self, target: Target, command: str) -> tuple[tuple[str, Result], ...]:
        """One command on every targeted node at once, tagged with whose answer it is.

        A machine whose channel is gone — out of reconnects, or let go of — answers
        as ssh itself does for one it cannot reach: exit 255, the reason on stderr.
        One line of the answer rather than the end of it, for the reason :meth:`put`
        gives.
        """

        def said(outcome: Result | BaseException) -> Result:
            match outcome:
                case Result():
                    return outcome
                case SshUnavailableError():
                    return Result(exit_code=255, stdout="", stderr=str(outcome))
                case _:
                    raise outcome

        selected = self._select(target)
        outcomes = await asyncio.gather(*(self.nodes[node_id]._ssh.run(command) for node_id in selected), return_exceptions=True)
        return tuple((node_id, said(outcome)) for node_id, outcome in zip(selected, outcomes, strict=True))

    async def put(self, target: Target, path: str, content: bytes) -> tuple[tuple[str, str | None], ...]:
        """Write the same bytes to every targeted node, and report per node.

        A machine that refused the write is one line of the answer rather than the
        end of it. The caller asked for four copies and is owed which of the four
        exist — raising on the first refusal would leave them knowing neither.
        """
        selected = self._select(target)
        outcomes = await asyncio.gather(
            *(self.nodes[node_id]._ssh.put(path, content) for node_id in selected),
            return_exceptions=True,
        )
        return tuple(
            (node_id, None if outcome is None else str(outcome))
            for node_id, outcome in zip(selected, outcomes, strict=True)
        )

    def get(self, rank: int, path: str) -> AsyncIterator[bytes]:
        """One node's copy of a file.

        Not itself a generator, so a rank nobody is holding is refused now rather
        than at the first chunk — by which time a response has already been opened
        and the status code spent.
        """
        (node_id,) = self._select(rank)
        return self.nodes[node_id]._ssh.get(path)

    async def close(self) -> None:
        """Let go of every client and every machine, for good.

        Nothing is dialled once this begins: a client built while the ones before it
        are being stopped would be left running with nobody to stop it.
        """
        self._closed = True
        dials = tuple(self._dialling.values())
        for dial in dials:
            dial.cancel()
        if dials:
            await asyncio.wait(dials)

        systems = tuple(self._systems.values())
        self._systems.clear()
        outcomes = (
            *await asyncio.gather(*(_stop(system) for system in systems), return_exceptions=True),
            *await asyncio.gather(*(node.close() for node in self.nodes.values()), return_exceptions=True),
        )
        for failure in outcomes:
            if failure is not None:
                logger.bind(compute_id=self.compute).warning("a connection did not close cleanly: {!r}", failure)
        self.nodes.clear()

        if self._directory is not None:
            rmtree(self._directory, ignore_errors=True)
            self._directory, self._tls = None, None

    def _material(self) -> casty.TLS | None:
        """This daemon's own way into the compute, written where casty can read it.

        Once, and lazily: casty is given paths rather than bytes, so the material has
        to live in a directory for as long as this process holds the compute — and a
        compute nobody has dialled has no reason to have one on disk at all. Signed by
        the compute's authority like every node is, because to a worker the daemon is
        one more member: there is no second kind of credential and nothing that skips
        the check.
        """
        if self.authority is None:
            return None

        if self._tls is None:
            self._directory = Path(mkdtemp(prefix=f"skyward-{self.compute}-"))
            member = identity(self.authority, self.compute)
            certificate, key, authority = self._directory / "daemon.crt", self._directory / "daemon.key", self._directory / "ca.crt"
            certificate.write_text(member.certificate)
            key.write_text(member.key)
            key.chmod(0o600)
            authority.write_text(member.authority)
            self._tls = casty.TLS(cert=str(certificate), key=str(key), ca=str(authority))

        return self._tls

    def _refuse_gone(self, node_id: str | None) -> None:
        """Refuse everything once this runtime is closed, and a standalone node this daemon no longer has a way to.

        Without its tunnel the address map answers with the address the worker
        advertises, which this daemon cannot route to: a dial there only ends at its
        deadline. A cluster's client is not one node's, so no node is refused there.
        """
        if self._closed:
            raise SshUnavailableError(f"compute {self.compute} was let go of")
        if self.cluster or node_id is None:
            return
        self._refuse_node_gone(node_id)

    def _refuse_node_gone(self, node_id: str) -> None:
        """Refuse a node this daemon no longer has a way to, in either mode."""
        if self._closed:
            raise SshUnavailableError(f"compute {self.compute} was let go of")
        node = self.nodes.get(node_id)
        if node is None or not node.held or node.tunnel is None:
            raise SshUnavailableError(f"compute {self.compute} holds no link to node {node_id}")

    async def _dial(self, key: str | None, seeds: tuple[str, ...]) -> casty.Client:
        """Build one client and hold it, or leave nothing of it behind.

        A dial interrupted as its handshake lands leaves a client that is running, and
        that nobody holds, and so does one that lands after what it was for is gone. It
        is stopped behind a shield, because the node being let go of and then the compute
        cancel the same dial twice.
        """
        self._refuse_gone(key)
        log = logger.bind(compute_id=self.compute) if key is None else logger.bind(compute_id=self.compute, node_id=key)
        log.debug("dialling the workers through {} seed(s)", len(seeds))
        client = casty.Client(
            seeds=seeds,
            name=self.compute,
            tls=self._material(),
            compression=worker.COMPRESSION,
            address_map=self.address_map(key),
            limits=worker.LIMITS,
            runtime=self._transport,
        )
        try:
            async with asyncio.timeout(DIAL):
                await client.__aenter__()
            self._refuse_gone(key)
        except BaseException:
            await asyncio.shield(_stop(client))
            raise
        self._systems[key] = client
        return client

    async def _reach(self, node_id: str) -> tuple[casty.Client, casty.Member]:
        """The client that sees one node's worker, and the member that worker is in it.

        A worker started a moment ago is not in the client's view the instant it is
        asked for, so the wait is ordinary. A worker that never arrives in it is not:
        this client joined through whichever nodes were ready when it was built, and
        one that cannot see a worker the daemon has watched come up may be looking at
        a cluster that worker is not in — which is not something waiting longer fixes.

        So a miss is answered with another dial, and with exactly one per node: dropping
        the client takes every ask riding it down with it, which the dispatcher
        recovers from and does not enjoy, and a worker that is simply dead would
        otherwise cost the compute a dial on every attempt placed on it. The one is spent
        when the new client misses the worker too: a dial that ended at its deadline said
        nothing about whether the worker is in the cluster.

        The two are answered together because that dial replaces the client: a member
        found in the new one is addressed through the new one.
        """
        self._refuse_node_gone(node_id)
        system = await self.system(node_id)
        seed = self.nodes[node_id].seed
        if found := await self._seen(system, node_id, seed):
            self._absent.discard(node_id)
            return system, found

        if node_id in self._absent:
            raise ComputeNotConnectedError(f"the worker at {seed} is in no cluster this daemon can dial", compute=self.compute)

        self._refuse_node_gone(node_id)
        logger.bind(compute_id=self.compute, node_id=node_id).warning("the worker at {} is in no cluster this client can see; dialling again", seed)
        await self._redial(node_id, system)
        system = await self.system(node_id)
        if found := await self._seen(system, node_id, seed):
            self._absent.discard(node_id)
            return system, found

        self._absent.add(node_id)
        raise ComputeNotConnectedError(f"the worker at {seed} is in no cluster this daemon can dial", compute=self.compute)

    async def _seen(self, system: casty.Client, node_id: str, seed: str) -> casty.Member | None:
        """The member advertising that address, once it is up in the view or never.

        Up is ``alive`` or ``suspect``, which is what casty routes to: a worker whose
        heartbeats are late is still the one holding its attempts, and one ``dead`` or
        ``leaving`` is somewhere to send nothing.

        Raises :class:`ClientStoppedError` when somebody else dials again meanwhile: the
        view being watched is over, which is not a miss in the one that replaced it.
        """
        try:
            with stopped_as_unavailable():
                async with asyncio.timeout(MEMBERSHIP):
                    while True:
                        self._refuse_node_gone(node_id)
                        if found := next((member for member in system.members if member.node.address == seed and member.status in UP), None):
                            return found
                        await asyncio.sleep(0.2)
        except TimeoutError:
            return None

    async def _redial(self, node_id: str, stale: casty.Client) -> None:
        """Drop ``stale`` so the next call builds a client from every node that is ready now.

        Several callers can miss on one client, and each asks for it to be replaced.
        Whoever comes after it was finds another in its place, and leaves that one alone.

        The asks riding it die with it, which is the price of the dial and not a loss:
        a worker keeps its outcomes by execution id, and the dispatcher waits on them
        again the way it does for any dropped link. The client that replaces it owes
        nobody a dial — what was missing from the last one is a question about a
        cluster this daemon is no longer in. A standalone node's client is its own, and
        so is what was missing from it.
        """
        key = None if self.cluster else node_id
        if self._systems.get(key) is not stale:
            return

        del self._systems[key]
        if self.cluster:
            self._absent.clear()
        else:
            self._absent.discard(node_id)
        with suppress(Exception):
            await asyncio.shield(_stop(stale))

    def _refresh(self) -> None:
        self._tunnels = {
            node.seed: f"127.0.0.1:{node.tunnel}"
            for node in self.nodes.values()
            if node.tunnel
        }


async def _stop(client: casty.Client) -> None:
    """Stop a client, or do nothing to one that never started, which casty raises ``RuntimeError`` for."""
    with suppress(RuntimeError):
        await client.__aexit__(None, None, None)


class Runtimes:
    """Every live compute this daemon is holding."""

    def __init__(self, listener: Listener, output: Output, sample: Sample, phase: Phased, transport: casty.Runtime | None = None) -> None:
        self._listener = listener
        self._output = output
        self._sample = sample
        self._phase = phase
        self._transport = transport
        self._runtimes: dict[str, Runtime] = {}

    def of(self, compute: str) -> Runtime | None:
        return self._runtimes.get(compute)

    def holding(self, compute: str) -> Runtime:
        """The connections this daemon is holding for a compute, if it is holding any.

        A compute is a row anybody can read and a set of SSH links exactly one
        process holds. Asking a daemon that is not the one holding them is not a
        malformed request and not a missing compute — it is the wrong daemon, and
        the answer is worth saying rather than raising through as a 500.
        """
        runtime = self._runtimes.get(compute)
        if runtime is None:
            raise ComputeNotConnectedError(f"compute {compute} is not connected to this daemon", compute=compute)
        return runtime

    def open(
        self,
        compute: str,
        skyward: SkywardSource,
        private_key: str,
        cluster: bool = True,
        authority: Authority | None = None,
    ) -> Runtime:
        return self._runtimes.setdefault(compute, Runtime(compute, skyward, private_key, cluster, authority, self._transport))

    async def start(
        self,
        runtime: Runtime,
        node_id: str,
        machine: Machine,
        image: Image,
        rank: int,
        peers: tuple[str, ...],
        seeds: tuple[str, ...],
        concurrency: int,
        plugins: tuple[PluginRef, ...],
        buffer: int = 0,
        executor: Executor = "thread",
        reuse: bool = True,
        options: Options = DEFAULT_OPTIONS,
        user_code: bytes | None = None,
        volumes: tuple[str, ...] = (),
        instance_timeout: int | None = None,
        applied: str | None = None,
    ) -> None:
        """Bring a machine up, and wire what it learns back to the store.

        The callbacks are the only way anything the node knows reaches anybody
        else. The node itself has never heard of a compute, a task or a database,
        and is not going to.
        """
        source = await runtime.source()
        if runtime.closed:
            return
        node = Node(
            machine,
            compute=runtime.compute,
            private_key=runtime.private_key,
            image=image,
            source=source,
            rank=rank,
            peers=peers,
            seeds=seeds,
            concurrency=concurrency,
            buffer=buffer,
            executor=executor,
            reuse=reuse,
            options=options,
            plugins=plugins,
            user_code=user_code,
            volumes=volumes,
            instance_timeout=instance_timeout,
            tls=identity(runtime.authority, node_id) if runtime.authority else None,
            applied=applied,
            listener=lambda state, error, image: self._listener(runtime.compute, node_id, state, error, image),
            output=lambda lines: self._output(runtime.compute, node_id, lines),
            sample=lambda reading: self._sample(runtime.compute, node_id, reading),
            phase=lambda event, name, error: self._phase(runtime.compute, node_id, event, name, error),
        )
        runtime.track(node_id, node)
        await node.start()
        logger.bind(compute_id=runtime.compute, node_id=node_id, instance_id=machine.id).debug(
            "node started: rank {}, {} peers, {} seed(s)", rank, len(peers), len(seeds)
        )

    async def detach(self, compute: str, node_id: str) -> None:
        """Close this daemon's live connection to one node before it is terminated."""
        if runtime := self._runtimes.get(compute):
            await runtime.detach(node_id)

    async def close(self, compute: str) -> None:
        if runtime := self._runtimes.pop(compute, None):
            logger.bind(compute_id=compute).debug("closing {} live connection(s)", len(runtime.nodes))
            await runtime.close()

    async def shutdown(self) -> None:
        for compute in tuple(self._runtimes):
            await self.close(compute)


class Paired:
    """The two half-duplex streams of one channel to a node, tied by id.

    The transport is paired requests because HTTP/1.1 carries a body one way at a
    time: the caller's bytes ride up, the node's ride down, and the id the caller
    mints is what says the two are the same connection. The up half opens the
    channel and hands its far end to the down half waiting on that id — so either
    request may arrive first, and the one that does not open it simply waits.

    The channel is half-closed, not slammed shut: the caller reaching the end of
    what it has to send is not the node reaching the end of what it has to say. Up
    signals EOF and stops; the channel is not released until down sees the node
    close its side.

    What the channel is at the far end — a forwarded socket, a terminal — changes
    nothing here, which is why opening it is the subclass's business and pumping it
    is not.
    """

    def __init__(self, runtimes: Runtimes) -> None:
        self._runtimes = runtimes
        self._channels: dict[str, asyncio.Future[Channel]] = {}

    def _slot(self, cid: str) -> asyncio.Future[Channel]:
        return self._channels.setdefault(cid, asyncio.get_running_loop().create_future())

    async def _pump(self, cid: str, opening: Callable[[], Awaitable[Channel]], chunks: AsyncIterator[bytes]) -> None:
        slot = self._slot(cid)
        try:
            channel = await opening()
        except Exception as exc:
            if not slot.done():
                slot.set_exception(exc)
            raise

        slot.set_result(channel)
        _, writer = channel
        with suppress(OSError, asyncssh.Error):
            async for chunk in chunks:
                writer.write(chunk)
                await writer.drain()
            writer.write_eof()

    async def down(self, cid: str) -> AsyncIterator[bytes]:
        """The far end's bytes, once there is a far end.

        A coroutine that hands back the stream, rather than a stream that opens the
        channel as it is read: the waiting happens here, before a status line has
        gone out, so a channel that cannot be opened is an answer the caller can read
        rather than a response that stops mid-body. A refusal reached through a body
        the caller was already reading is a protocol error on their end and a
        sentence in the daemon's log, which is the wrong way round.
        """
        try:
            channel = await self._slot(cid)
        except Exception:
            self._channels.pop(cid, None)
            raise
        return self._follow(cid, channel)

    async def _follow(self, cid: str, channel: Channel) -> AsyncIterator[bytes]:
        reader, writer = channel
        try:
            with suppress(OSError, asyncssh.Error):
                while data := await reader.read(CHUNK):
                    yield data
        finally:
            self._channels.pop(cid, None)
            with suppress(OSError, asyncssh.Error):
                writer.close()


class Forward(Paired):
    """One local TCP connection carried to a node port."""

    async def up(self, compute_id: str, cid: str, remote_port: int, route: Route, chunks: AsyncIterator[bytes]) -> None:
        await self._pump(cid, lambda: self._runtimes.holding(compute_id).open_channel(remote_port, route), chunks)


class Files:
    """One compute's filesystem and shell, reached over the daemon's own SSH links.

    Not a :class:`Paired`. A file operation is one request with one answer, so
    there is no second half to rendezvous with and no per-connection state to hold
    between them. What it shares with a forward is only where it arrives: the SSH
    link the node already has, which the daemon holds and never hands out.

    ``ls`` and ``rm`` are shell commands with the path quoted, because a path is
    the user's and a shell will read ``;`` in one as an invitation.
    """

    def __init__(self, runtimes: Runtimes) -> None:
        self._runtimes = runtimes

    async def ls(self, compute_id: str, target: Target, path: str) -> tuple[tuple[str, Result], ...]:
        return await self._runtimes.holding(compute_id).run(target, f"ls -la {shlex.quote(path)}")

    async def rm(self, compute_id: str, target: Target, path: str) -> tuple[tuple[str, Result], ...]:
        return await self._runtimes.holding(compute_id).run(target, f"rm -rf {shlex.quote(path)}")

    async def put(self, compute_id: str, target: Target, path: str, content: bytes) -> tuple[tuple[str, str | None], ...]:
        return await self._runtimes.holding(compute_id).put(target, path, content)

    def get(self, compute_id: str, rank: int, path: str) -> AsyncIterator[bytes]:
        return self._runtimes.holding(compute_id).get(rank, path)

    async def run(self, compute_id: str, target: Target, command: str) -> tuple[tuple[str, Result], ...]:
        return await self._runtimes.holding(compute_id).run(target, command)


class Terminal(Paired):
    """One interactive session carried to a node's pseudo-terminal.

    The same pump as a forward, with a shell on the far end instead of a socket:
    keystrokes go up, everything the terminal paints comes down, and the daemon is
    the only side holding an SSH connection either way.
    """

    async def up(
        self,
        compute_id: str,
        cid: str,
        rank: int | None,
        command: str | None,
        term: str,
        size: tuple[int, int],
        chunks: AsyncIterator[bytes],
    ) -> None:
        async def opening() -> Channel:
            return (await self.open(compute_id, rank, command, term, size)).channel

        await self._pump(cid, opening, chunks)

    async def open(self, compute_id: str, rank: int | None, command: str | None, term: str, size: tuple[int, int]) -> Pty:
        """A terminal to drive directly, for a transport that carries both ways at once.

        The paired halves exist because HTTP/1.1 will not: a request body that is
        still being written cannot be read from the same response. A socket that is
        full-duplex needs none of that bookkeeping — no id to mint, nothing to hold
        until the other half arrives — so it takes the terminal itself.
        """
        return await self._runtimes.holding(compute_id).open_shell(rank, command, term, size)
