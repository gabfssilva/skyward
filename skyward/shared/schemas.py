import hashlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any, ClassVar, Literal

import msgspec
from msgspec import UNSET, Struct, UnsetType, field
from msgspec.structs import force_setattr

from skyward.shared.accelerators import resolve
from skyward.shared.architectures import Architecture, architecture

type ComputeState = Literal[
    "requested",
    "provisioning",
    "ready",
    "degraded",
    "deleting",
    "deleted",
]

type NodeState = Literal[
    "requested",
    "provisioning",
    "connecting",
    "bootstrapping",
    "ready",
    "draining",
    "lost",
    "deleting",
    "deleted",
    "failed",
]

type TaskState = Literal[
    "queued",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "timed_out",
    "indeterminate",
]

type TaskOrder = Literal["submitted", "state", "finished"]

type ExecutionState = Literal[
    "created",
    "assigned",
    "dispatching",
    "accepted",
    "started",
    "cancel_requested",
    "succeeded",
    "failed",
    "cancelled",
    "timed_out",
    "indeterminate",
]

type Dispatch = Literal["one", "all", "stream"]
"""One node, every node, or one node that answers in pieces.

A stream is a task like any other — it is admitted, written down and given an
execution — and it is dispatched by the request that reads it rather than by the
reconciler. Nobody can hold the far end of a stream but the caller who is consuming
it, so nobody else can start one on their behalf.
"""
type Desired = Literal["running", "deleted"]
type NodeDesired = Literal["present", "deleted"]
type Allocation = Literal["spot", "on_demand", "spot_if_available", "cheapest"]
type Market = Literal["spot", "on_demand"]
"""Which price an offer was taken at — what ``Allocation`` resolves to once an offer is in hand.

An allocation is a preference and may not be satisfiable; a market is a decision,
and it is what the machines are actually billed under.
"""
type OfferSort = Literal["price", "vram", "available"]
"""How a page of the catalog is ordered.

``price`` is per accelerator, which is the only way offers selling different
numbers of them compare, and a machine selling none is compared on its price
alone. The other two are what the market is read for when price is not the
constraint, and both run highest first.
"""

type BillingUnit = Literal["second", "minute", "hour"]
"""The granularity a provider bills at — prices are always per hour, this is the rounding.

A machine kept for 61 seconds costs 2 minutes on a per-minute provider and a full
hour on a per-hour one. Stamped by each adapter on its offers, because it is a fact
about the provider's billing, not a preference.
"""
type DeletionCause = Literal["requested", "abandoned", "finished"]
"""Why a compute was deleted.

``requested`` is a ``DELETE`` somebody sent — a ``with`` block exiting, ``sky compute
delete``, a button. The other two are the reconciler's, once nothing holds the compute
and ``delete_on_exit`` said that a compute nobody holds is torn down: ``finished`` when
tasks held it and every one of them has settled, ``abandoned`` when only leases did and
nobody renewed them.
"""
type Selection = Literal["cheapest", "first"]
type Executor = Literal["thread", "process", "loky"]
type SkywardSource = Literal["auto", "local", "github", "pypi"]
type VolumeType = Literal["mount", "sync"]
"""How a volume reaches the nodes.

``mount`` is the bucket itself behind a filesystem — geesefs, or a volume the host
attached — so a read fetches what it reads, and a machine that cannot mount (no FUSE,
no ``CAP_SYS_ADMIN``) cannot have one. ``sync`` is a copy: the prefix is copied in at
bootstrap, and from then on the two sides are copied into each other every few
seconds, the newer file winning. It needs nothing of the machine, so it is the one a
container that cannot mount still takes.
"""

type ErrorCode = Literal[
    "not_found",
    "revision_conflict",
    "idempotency_conflict",
    "name_taken",
    "compute_not_connected",
    "compute_not_accepting",
    "compute_not_resizable",
    "image_fixed",
    "unsupported_provider",
    "unsupported_plugin",
    "hash_mismatch",
    "task_failed",
    "task_indeterminate",
    "duplication_not_acknowledged",
    "capability_mismatch",
    "release_pending",
    "illegal_transition",
    "reconcile_failed",
    "source_rejected",
]


class Error(Struct, frozen=True):
    """Every failure, in one shape, whatever produced it.

    ``code`` is the closed set a client matches on, so nobody parses prose.
    ``retryable`` is a property of the failure rather than a guess left to the
    caller: a revision conflict is worth re-reading and re-sending, and a spec no
    provider can satisfy is not.
    """

    code: ErrorCode
    message: str
    retryable: bool
    request_id: str | None = None
    details: dict[str, Any] | None = None


class Resize(Struct, frozen=True):
    """A terminal's new shape, sent up a session already carrying keystrokes.

    Only a transport that is full-duplex has anywhere to put this: the paired
    half-duplex streams carry the size once, in the query that opens them, and a
    window dragged wider after that has no way back. On a socket it is the one
    thing said in words rather than in bytes, which is what tells the two apart.
    """

    columns: int
    rows: int


class ProviderRef(Struct, frozen=True):
    """Which account a spec wants to buy from.

    A kind and a name, and nothing else: how the account is configured belongs to
    the provider row, which is what the daemon builds its adapter from. A copy of
    the settings riding on the spec would be a second answer to the same question,
    and the one nobody reads — so a spec names the row, and ``sky providers set``
    or the SDK's own account object is what says what that row means here.

    ``name`` is the row's; two accounts of one kind are two rows with two names,
    and the market buys from the one named. Left out, any row of the kind will do.
    """

    kind: str
    name: str | None = None


class PluginRef(Struct, frozen=True):
    """A plugin as it travels: a name and its parameters, never an object.

    A plugin is rebuilt on the node from exactly this, which is why it cannot hold
    a closure or a live handle. Its behaviour is its class's methods; its identity
    is ``kind``.
    """

    kind: str
    params: dict[str, Any] = field(default_factory=dict)


class PipIndex(Struct, frozen=True):
    """A package index the resolver should reach for, and what it may serve.

    ``packages`` is the scope: only those names resolve from ``url`` (uv's
    ``explicit = true``), so a private index cannot silently answer for a public
    package. An empty scope makes it an ordinary extra index.
    """

    url: str
    packages: Sequence[str] = ()

    def __post_init__(self) -> None:
        force_setattr(self, "packages", (self.packages,) if isinstance(self.packages, str) else tuple(self.packages))


type Reading = Literal[
    "cpu",
    "mem_used_mb",
    "mem_total_mb",
    "gpu_util",
    "gpu_mem_mb",
    "gpu_mem_total_mb",
    "gpu_temp_c",
    "gpu_power_w",
    "net_rx_kbps",
    "net_tx_kbps",
    "disk_used_pct",
]
"""A gauge the node's own collector reads, named in ``Image.metrics`` by its name alone.

One loop serves whichever are named, reading ``/proc`` with shell builtins; only the
GPU readings cost an ``nvidia-smi`` and the disk a ``df``:

- ``cpu`` — percent busy since the previous reading, every 2s.
- ``mem_used_mb`` every 2s, ``mem_total_mb`` every 60s.
- ``gpu_util`` (percent, averaged across GPUs), ``gpu_mem_mb`` (summed), ``gpu_temp_c``
  (the hottest), ``gpu_power_w`` (summed) every 3s, ``gpu_mem_total_mb`` every 60s; none
  of them on a machine without ``nvidia-smi``.
- ``net_rx_kbps`` and ``net_tx_kbps`` — kilobits per second across every interface but
  ``lo``, every 2s.
- ``disk_used_pct`` — percent of ``/`` in use, every 30s.
"""

READINGS: tuple[Reading, ...] = (
    "cpu",
    "mem_used_mb",
    "mem_total_mb",
    "gpu_util",
    "gpu_mem_mb",
    "gpu_mem_total_mb",
    "gpu_temp_c",
    "gpu_power_w",
    "net_rx_kbps",
    "net_tx_kbps",
    "disk_used_pct",
)
"""Every :data:`Reading`: what a node reports when its image names no metrics."""


class MetricSpec(Struct, frozen=True):
    """One reading a node takes about itself: a shell command, sampled on a period.

    The command must print a bare number; anything else is dropped rather than
    reported. ``interval`` is in seconds.
    """

    name: str
    command: str
    interval: float


class Image(Struct, frozen=True):
    """The environment a node builds before it runs anything.

    The base, the interpreter, the packages and where they resolve from. What the
    user shipped from their own machine is not here — ``includes`` is packed into
    a blob client-side and only its hash travels, because a spec is written to the
    compute row and served back by the API.
    """

    base: str | None = None
    python: str | None = None
    pip: Sequence[str] = ()
    apt: Sequence[str] = ()
    pip_indexes: Sequence[PipIndex] = ()
    env: dict[str, str] = field(default_factory=dict)
    shell_vars: dict[str, str] = field(default_factory=dict)
    includes: Sequence[str] = ()
    excludes: Sequence[str] = ()
    includes_sha256: str | None = None
    """The user-code tarball, once the client has built it and put it in the blob
    store. ``includes``/``excludes`` are the client's inputs; this is what the node
    reads."""
    metrics: Sequence[Reading | MetricSpec] | None = None
    """What the node measures about itself: :data:`READINGS` when ``None``, exactly the list otherwise.

    A :data:`Reading` is served by the node's own collector, a :class:`MetricSpec` by a
    loop of its own. A name may appear once, whichever kind it is."""
    bootstrap_timeout: int = 900
    skyward: SkywardSource = "auto"
    warm: bool = False
    """Whether a machine that finished bootstrapping is kept as a boot image.

    Off because what it creates is never removed: an AMI holds a snapshot that bills
    for its storage until it is deregistered, and nothing here deregisters it. Turning
    it on is taking that on. What is created carries :meth:`content_hash` as a tag, on
    the image and on the snapshot behind it, so it can be found again and removed.
    Only providers that can snapshot a running machine honor it.
    """
    mutable: bool = False
    """Whether the image of a compute that is up may be changed, best-effort.

    Only :data:`MUTABLE` may change, and a node that is ``ready`` with another image is
    sent through bootstrapping again and comes back ready. A package removed from
    ``pip`` is not promised to leave the machine. A compute built without it keeps the
    contract it always had: a different image is a different compute.
    """

    MUTABLE: ClassVar[frozenset[str]] = frozenset({"pip", "pip_indexes", "includes", "excludes", "includes_sha256"})
    """The fields a PATCH may change on a mutable image."""

    def __post_init__(self) -> None:
        for name in ("pip", "apt", "pip_indexes", "includes", "excludes"):
            value = getattr(self, name)
            force_setattr(self, name, (value,) if isinstance(value, str) else tuple(value))
        if self.metrics is not None:
            force_setattr(self, "metrics", tuple(self.metrics))
            names = [metric if isinstance(metric, str) else metric.name for metric in self.metrics]
            if repeated := sorted({name for name in names if names.count(name) > 1}):
                raise ValueError(f"metrics named more than once: {', '.join(repeated)}")

    def content_hash(self, source: str) -> str:
        """Name the environment a bootstrapped machine ends up in.

        Covers what the bootstrap installs — the base, the interpreter, the packages
        and the indexes they are resolved from — together with ``source``, which is
        what stands in for a skyward version now that a node installs whatever the
        daemon is running.

        Left out is everything the bootstrap re-applies on every boot: the exports,
        the shell vars, the metric commands, and the user code, which is synced per
        run. Folding those in would split the images over changes that cost nothing
        to redo.

        Parameters
        ----------
        source : str
            :attr:`skyward.server.application.source.Source.argument` — what follows
            ``uv pip install``. Never a locally built wheel: its bytes change with
            every edit, so a name derived from it would outlive what it named.

        Returns
        -------
        str
            Twelve hex characters — long enough to name an image, short enough to read
            in one.
        """
        identity = (self.base, self.python, self.pip, self.apt, self.pip_indexes, source)
        return hashlib.sha256(msgspec.json.encode(identity)).hexdigest()[:12]

    def digest(self) -> str:
        """Name exactly this image, every field included.

        A node reports the digest of the image it materialized, and the reconciler compares
        it with the spec's to tell when the spec asks for another one. Unlike
        :meth:`content_hash` it is not about warm images, and it includes what the
        bootstrap re-applies: the exports, the shell vars, the metrics and the includes.

        Returns
        -------
        str
            The sha256 of the image's deterministic JSON encoding, in full.
        """
        return hashlib.sha256(msgspec.json.encode(self, order="deterministic")).hexdigest()


class Volume(Struct, frozen=True):
    """A bucket the nodes read and write as a directory.

    ``bucket`` names an object-storage bucket, except on providers that attach a
    volume of their own rather than mounting one — RunPod reads it as the id or
    name of a network volume.

    Where the credentials come from is what ``storage_sha256`` decides, and it is
    the only reason the field exists. ``None`` means the daemon resolves them from
    the provider record it already holds, and nothing about the bucket's access
    ever reaches this struct. A digest means the client brought its own, put them
    in the blob store, and left only the hash here — because a spec is written to
    the compute row and served back by the compute API, and a secret written there
    is a secret published.

    ``type`` is how the bucket reaches the node, and nothing else about the volume
    changes with it: ``mount`` is the same path for a mount and for a sync, and
    ``read_only`` on a sync means its copy is never sent back.
    """

    bucket: str
    mount: str
    prefix: str = ""
    read_only: bool = True
    storage_sha256: str | None = None
    type: VolumeType = "mount"


class Endpoint(Struct, frozen=True):
    """Where a bucket is reached and what signs for it.

    A blob, never a spec field: it carries the secret that :class:`Volume` refuses
    to. ``access_key`` unset means the machine signs with its own instance
    identity, which is how a bucket in the account that bought the machine is
    reached with no credential in flight at all.

    ``region`` is the one requests are signed for. SigV4 puts it in the signature,
    so a bucket on AWS refuses a request signed for any region but its own; the
    S3-compatible services that have no regions take ``us-east-1``.
    """

    url: str
    access_key: str | None = None
    secret_key: str | None = None
    path_style: bool = False
    region: str = "us-east-1"


class Worker(Struct, frozen=True):
    """How much work a node takes at once, and what runs it.

    ``concurrency`` unset lets the node decide from what it has. The executor is
    the backend the tasks run on: threads by default, processes or loky when the
    work holds the GIL.
    """

    concurrency: int | None = None
    executor: Executor = "thread"
    reuse: bool = True
    buffer: int = 0
    """How many tasks the worker accepts beyond ``concurrency``.

    ``concurrency`` is the executor's width — how many tasks run at once. ``buffer``
    is the slack the worker admits on top of it: the extra tasks arrive and wait at
    the executor's door, so a slot that frees has the next task in hand rather than a
    round trip away.
    """


class Spec(Struct, frozen=True):
    """One shape of machine that would do, from one account.

    A compute carries several of these as a preference list and buys exactly one:
    everything here is what the market filters offers on, and everything that must
    be true of the whole fleet — volumes, plugins, node counts — is on the compute
    instead.
    """

    provider: ProviderRef
    accelerator: str | None = None
    accelerator_count: int = 1
    vram: float | None = None
    """The least memory, in GB, each accelerator must carry, when one name is sold in several sizes.

    An offer that does not report its VRAM does not satisfy this, for the reason
    ``architecture`` gives.
    """
    cpus: int | None = None
    memory_gb: int | None = None
    region: str | None = None
    disk_gb: int | None = None
    """The least disk a machine must carry to satisfy this spec."""
    architecture: Architecture | None = None
    """The instruction set the machine must run, when the payload only has wheels for one.

    An offer that does not report its architecture does not satisfy this, because
    it cannot be shown to: shipping x86 wheels to an arm machine is not a slow
    node, it is a node that never runs a task.
    """
    max_hourly_cost: float | None = None
    """The most an hour of one machine may cost, at the price it is actually bought on."""


class NodeBounds(Struct, frozen=True):
    """How many machines to open with, and how much of that is negotiable.

    ``initial`` is the size the pool asks for once, when it starts. ``min`` is the
    count it is willing to live at: what lets a job of eight begin on four, and the
    only floor the pool is held to afterwards — a machine the opening request never
    got is not asked for again. ``max`` is the ceiling autoscaling may reach, and
    setting it is what makes the pool elastic at all. Both unset means the pool
    opens at ``initial`` and stays there.
    """

    initial: int
    min: int | None = None
    max: int | None = None


class Options(Struct, frozen=True):
    """Operational knobs the daemon reads off the spec.

    Each defaults to the value the runtime hard-coded before the knob existed, so a
    spec built without options behaves exactly as one built with ``Options()``. The
    client-side timeouts are not here: they govern how long the owning process waits
    for its own pool, never leave it, and so ride the SDK's ``Options`` rather than
    the wire.
    """

    ssh_connect_timeout: float = 240.0
    ssh_reconnect_attempts: int = 30
    ssh_retry_delay: float = 2.0
    worker_timeout: float = 180.0
    """Seconds the worker has to answer once it has been started.

    Measured on RunPod: the two nodes that *formed* a cluster answered ~25s after
    bootstrap; a third node *joining* the formed cluster took over 68s, every time.
    Founding is cheap and joining is not, so this covers the slower of the two.
    """
    provision_timeout: float = 300.0
    """Seconds a bought machine has to get closer to an address before it is given up on.

    The SSH timeouts start when there is somewhere to dial; this is the window
    before that, and nothing else measures it. A machine the provider reports as
    running and never gives an address to is a machine that bills for as long as
    the compute lives — so it becomes ``lost``, is terminated, and the deficit is
    closed with another one. ``0`` waits forever.

    Measured from the last thing the provider said the machine was doing rather
    than from the launch, where the provider says anything at all: a container
    host pulling a multi-gigabyte image is minutes from an address and is not
    stuck, and a window run against the clock would kill the pull and have the
    replacement start it over.
    """
    autoscale_idle_timeout: float = 120.0
    """Seconds a node must sit idle, counted from ``ready``, before an elastic pool may reclaim it.

    Booting a machine costs minutes and most providers bill the hour they started,
    so the patience is sized to the boot: a pool that shrank the instant a burst
    ended would kill the machines it had just paid to bring up, and buy them again
    on the next burst.
    """
    autoscale_cooldown: float = 0.0
    """Seconds between autoscaling decisions. ``0`` is no cooldown — today's behavior."""
    task_queue_timeout: float = 0.0
    """Seconds an attempt may wait for a machine before it starts, when its task names no limit of its own.

    Counted from when the attempt was written down, so a retry waits on a clock of its
    own. ``0`` is unbounded."""
    task_run_timeout: float = 0.0
    """Seconds an attempt may run once it has started, when its task names no limit of its own.

    Counted from the start, not from the submission: a task that waited a week in the
    queue has all of it. ``0`` is unbounded."""
    health_command: str | None = None
    """A shell command run on each node to ask whether the machine is still usable.

    A nonzero exit is one failure, and ``health_failures`` consecutive ones make the
    node ``lost`` — the same word a machine that went away gets, so the deficit it
    leaves is closed the way any other is. ``None`` probes nothing, which is what the
    runtime did before the knob existed.
    """
    health_interval: float = 30.0
    health_failures: int = 3
    health_function: bytes | None = None
    health_timeout: float = 15.0
    health_initial_delay: float = 0.0
    cluster: bool | None = None


class ComputeSpec(Struct, frozen=True):
    """Everything a compute was asked to be. Intent, never observation.

    Only a client writes it, and only through ``PATCH``. Of its fields ``nodes``
    is mutable in place — it resizes — and so is ``image`` when it was built
    :attr:`Image.mutable`, in the fields that can change on a machine that is up.
    The rest is fixed for the life of the compute: a different provider, or a
    different image on a compute that is not mutable, is a different compute.
    """

    specs: tuple[Spec, ...]
    nodes: NodeBounds
    selection: Selection = "cheapest"
    allocation: Allocation = "spot_if_available"
    image: Image = field(default_factory=Image)
    worker: Worker = Worker()
    options: Options = Options()
    plugins: tuple[PluginRef, ...] = ()
    retry: str | None = None
    """The digest of the blob holding the compute's retry decision, a pickled
    ``(reason, attempt) -> bool``. ``None`` is no retry at all. A task that names no
    decision of its own takes this one."""
    delete_on_exit: bool = False
    desired: Desired = "running"
    ttl: int = 600
    """Seconds a machine may go with no control-plane connection before it self-terminates.

    A safety net against a leaked machine that bills forever: the daemon holds an SSH
    connection to every node for the pool's whole life, so a node that has had none for
    ``ttl`` seconds is one no daemon is coming back for. ``0`` disables it. Only providers
    that boot the machine from a container entrypoint (RunPod) honor it today."""
    volumes: tuple[Volume, ...] = ()
    """Buckets every node of the compute mounts or syncs.

    On the compute and not on a :class:`Spec`, because the specs are a preference
    list and only one of them is ever bought: a volume named against the spec that
    lost would be a mount the fleet does not have.
    """


class ComputeSpecPatch(Struct, frozen=True):
    """The two parts of a spec that change without replacing the machines: the size, always; the image, when the compute's image is mutable."""

    nodes: NodeBounds | UnsetType = UNSET
    image: Image | UnsetType = UNSET


class ComputeCreate(Struct, frozen=True):
    """What it takes to ask for a compute: a definition, and optionally a name to find it by."""

    spec: ComputeSpec
    name: str | None = None


class ComputeStatus(Struct, frozen=True):
    """What the reconciler has observed. Never written by a client.

    ``observed_generation`` against the compute's ``generation`` is the progress:
    the gap between them *is* the pending work, which is why there is no operation
    resource to poll.
    """

    state: ComputeState
    observed_generation: int
    last_error: Error | None = None


class Refusal(Struct, frozen=True):
    """Why the last machine could not be bought, and when buying is tried again.

    Written when every market and region refuses a launch, and cleared by the next
    one that sells. A compute sitting in ``provisioning`` with no machines arriving
    has a reason, and this is where it is kept — the alternative is reading the
    daemon's log.
    """

    reason: str
    retry_at: datetime


class Lease(Struct, frozen=True):
    """One process holding the compute, and until when.

    A liveness signal the holder renews, not a lock: any number of processes hold
    one compute at once, each under a lease of its own, and none of them is turned
    away for another. Zero is legitimate and temporary — a daemon restarting, a
    script killed — and losing one destroys nothing by itself: the compute goes, with
    ``delete_on_exit``, once no lease and no holding task is left on it.
    """

    holder: str
    expires_at: datetime


class Ending(Struct, frozen=True):
    """How a compute ended: when its last machine was gone, why, and what the run came to.

    Only a deleted compute has one. ``cost`` is derived from the node rows each time
    the compute is read, the way the meter derives a live compute's cost.
    """

    at: datetime
    cause: DeletionCause
    cost: float


class TaskCounts(Struct, frozen=True):
    """How many of a compute's tasks are in each state, one field per :data:`TaskState`."""

    queued: int
    running: int
    succeeded: int
    failed: int
    cancelled: int
    timed_out: int
    indeterminate: int


class Compute(Struct, frozen=True):
    """A set of machines held under one intention, as the API serves it.

    ``spec`` is what was asked for and ``status`` is what was observed, written by
    different actors and kept in one resource so that reading both is one call.
    ``revision`` is the concurrency token behind ``ETag`` and ``If-Match``;
    ``generation`` counts definitions, not writes. ``offer`` is what the spec
    resolved to once the compute was bound, and ``ended`` is how a deleted one ended.
    ``tasks`` counts every task it was given, by state, from the task rows on each
    read — not the page of them a listing returns.

    ``leases`` and ``holding`` are what keeps it: the processes renewing a lease on
    it, and how many of its tasks that hold it have not settled. With neither, and
    ``delete_on_exit``, the reconciler deletes it.
    """

    id: str
    name: str | None
    revision: int
    generation: int
    spec: ComputeSpec
    status: ComputeStatus
    leases: tuple[Lease, ...]
    holding: int
    created_at: datetime
    cost: float
    """What its machines have cost so far: up to now while it is live, and up to its ending

    once it is deleted, where it is the same number ``ended.cost`` carries. Derived on
    every read from the node rows, by the rule the meter reads — nothing sums it on the
    way, so there is no total that can disagree with the rows it came from.
    """
    tasks: TaskCounts
    offer: "Offer | None" = None
    placement: Refusal | None = None
    ended: Ending | None = None


class LeaseClaim(Struct, frozen=True):
    """How long a lease lasts from this claim, unless it is claimed again first. The holder is named by the route."""

    ttl_seconds: int


class Node(Struct, frozen=True):
    """One machine, ranked, as the control plane knows it.

    The row exists before the provider is asked for a machine, which is what makes
    provisioning idempotent — ``machine`` is null until there is one to name. A
    node that died keeps its row and its ``provider_binding`` until the provider
    confirms the instance is gone, so nothing goes missing unnoticed.
    """

    id: str
    compute_id: str
    generation: int
    rank: int
    revision: int
    desired: NodeDesired
    state: NodeState
    provider_binding: dict[str, Any]
    created_at: datetime
    machine: str | None = None
    """The provider's name for the machine, once it has one. A ``requested`` node has none."""
    address: str | None = None
    accelerator: str | None = None
    price_per_hour: float | None = None
    market: Market | None = None
    billing_unit: BillingUnit | None = None
    launched_at: datetime | None = None
    last_error: Error | None = None
    terminated_at: datetime | None = None
    image: str | None = None
    """The digest of the image the machine materialized, null until it first reports ``ready``. The reconciler compares it with the spec's image digest."""


type Aggregate = Literal["avg", "min", "max", "last"]
"""How the samples that fall in one step become its one value."""


class MetricSample(Struct, frozen=True):
    """One reading off one node: what it measured, when, and the number.

    ``at`` is milliseconds since the epoch on the node's own clock — the moment the
    sample was taken, not the moment it reached the daemon, which a dropped link can
    put minutes later.
    """

    node: str
    name: str
    at: int
    value: float


class MetricSeries(Struct, frozen=True):
    """One metric of one node over time, as two columns of the same length."""

    node: str
    name: str
    at: tuple[int, ...]
    values: tuple[float, ...]


class MetricHistory(Struct, frozen=True):
    """A compute's metrics over a range, or since a cursor, and the cursor that continues them.

    ``cursor`` is opaque. Handed back as ``after``, it answers with what was recorded
    since this answer was read — including samples measured earlier and delivered late —
    and nothing this answer already held. ``reset`` says that some of what was recorded
    since has already been folded into the compacted history, where a cursor cannot
    reach: read the range again.
    """

    series: tuple[MetricSeries, ...]
    cursor: str
    reset: bool = False


class Function(Struct, frozen=True):
    """A registered piece of code, named by the hash of its serialized bytes.

    The metadata only. The code is a blob, fetched as one — which is what lets a
    task name its function without carrying it.

    One function is many uploads. ``lineage`` names the function — the same name
    and qualname in the same file — and ``version`` counts the changes to its code
    along that lineage, in order. An upload that differs only in where the function
    sits in its file, or in what a run captured, is the same version: a function
    that closes over a job id is uploaded once per job and edited far less often.

    The text comes one of two ways, because the pickle has none. ``source`` is a
    function written in the console, and it is what the function was built from.
    ``excerpt`` is one the SDK uploaded: the function and what it uses from its
    module, read off the file where it was defined — a transcript for reading,
    absent when there was no file to read.
    """

    sha256: str
    size_bytes: int
    codec: str
    created_at: datetime
    lineage: str
    version: int
    name: str | None = None
    qualname: str | None = None
    origin: str | None = None
    """The file the function was written in, as the machine that pickled it named it."""
    source: str | None = None
    excerpt: str | None = None


class FunctionExcerpt(Struct, frozen=True):
    """The text of a function the SDK uploaded, sent after the pickle it describes.

    The imports, constants, functions and classes of its module that it uses, then
    the function, in the order of the file. Nothing runs it: it is what the console
    shows where a pickle would otherwise show nothing.
    """

    text: str


class FunctionSource(Struct, frozen=True):
    """A function written out, for a caller with no interpreter to pickle one with.

    The module a node will run and the name in it to call. The text is not
    executed here — it is captured, so what is stored is the same pickled callable
    the SDK would have uploaded, and the machine is still the only place any of it
    runs.

    The name is checked against the source rather than trusted: a module that does
    not bind it is a function that cannot be called, and finding that out at
    registration costs a parse, where finding it out at dispatch costs a machine.
    """

    name: str
    source: str


class Call(Struct, frozen=True):
    """A call's arguments written as JSON, for a caller that cannot pickle them.

    A worker takes a pickle, and a browser has no Python to make one with — so the
    values are handed over as themselves and encoded at the edge. What fits is
    what JSON has: numbers, strings, booleans, null, lists and objects. An
    argument that is a dataframe or a model is an argument that has to be built
    where Python is.

    Both fields are untyped past their own shape, because what is inside them
    belongs to the callee: the only thing true of every function's arguments is
    that they are values.
    """

    args: tuple[object, ...] | None = None
    kwargs: dict[str, object] | None = None


class Execution(Struct, frozen=True):
    """One physical attempt at a task.

    ``ordinal`` counts the attempts and ``rank`` says which node took it. A retry
    is another execution pointing ``retry_of`` at the last one — never another
    task, because the task id is the handle the caller is holding.
    """

    id: str
    rank: int
    ordinal: int
    state: ExecutionState
    node_id: str | None = None
    retry_of: str | None = None
    result_sha256: str | None = None
    error: Error | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    deadline_at: datetime | None = None
    """When the phase the attempt is in runs out: waiting for a machine until it starts,
    running from then on. ``None`` is a phase without a limit."""
    stopping: bool = False
    """The attempt was answered for while a machine still held it — it ran past its time
    — and the machine was asked to stop. Its slot stays taken until the worker lets go."""


class TaskCreate(Struct, frozen=True):
    """One call to place: the code, its arguments, and how widely to run it.

    Arguments travel inline below a size threshold and as a blob above it, which
    is why there are fields for both and exactly one is set. ``call`` is the third
    way to say the same thing, for a caller with no interpreter: the values in
    JSON, encoded here into the pickle the other two already carry.
    """

    compute: str
    function: str
    dispatch: Dispatch
    args_inline: bytes | None = None
    args_sha256: str | None = None
    call: Call | None = None
    rank: int | None = None
    """The node to run on, for ``one`` and ``stream``. Omitted is any node with a slot
    going spare; given, the task waits for that one rather than settling for another."""
    queue_timeout_seconds: float | None = None
    """How long each attempt may wait to start. ``None`` takes the compute's
    ``task_queue_timeout``; ``0`` is no limit, whatever the compute says."""
    run_timeout_seconds: float | None = None
    """How long each attempt may run once started. ``None`` takes the compute's
    ``task_run_timeout``; ``0`` is no limit, whatever the compute says."""
    retry: str | None | UnsetType = UNSET
    """The digest of this task's retry decision. Unset takes the compute's; ``None``
    turns retrying off for this task alone."""
    correlation_id: str | None = None
    hold: bool = False
    """Keep the compute, with no lease, until this task settles. For work left to the
    daemon by a process that does not stay to renew a lease — ``sky run`` — and never
    for a pool's: a script that died must not leave its tasks keeping its machines."""


class Task(Struct, frozen=True):
    """One call — function plus arguments — and its one terminal outcome.

    Append-only. ``state`` is derived from the executions rather than written
    beside them, and is stored only so that listing by state is a query instead of
    a scan. ``correlation_id`` is how the tasks of one ``&``, ``gather`` or ``map``
    are found together: a field on each of them, not a resource of their own.
    """

    id: str
    compute_id: str
    generation: int
    function: str
    args_sha256: str
    dispatch: Dispatch
    state: TaskState
    retry: str | None
    executions: tuple[Execution, ...]
    submitted_at: datetime
    rank: int | None = None
    """The node this task named, when it named one. ``None`` is any node with a slot,
    which is what ``>>`` asks for."""
    correlation_id: str | None = None
    queue_timeout_seconds: float | None = None
    """The wait each attempt is allowed, settled at admission; ``None`` is no limit."""
    run_timeout_seconds: float | None = None
    """The run each attempt is allowed, settled at admission; ``None`` is no limit."""
    result_sha256: str | None = None
    finished_at: datetime | None = None
    hold: bool = False
    """Whether it keeps its compute until it settles."""


class ExecutionCreate(Struct, frozen=True):
    """A retry, and the admission that it may be a second run.

    ``acknowledge_duplication`` is required to retry an indeterminate outcome: the
    system does not know whether the previous attempt had side effects, and the
    caller is the only one in a position to say that running twice is acceptable.
    """

    acknowledge_duplication: bool = False
    ranks: tuple[int, ...] | None = None


class Generation(Struct, frozen=True):
    """One frozen definition of a compute, and whether the machines match it yet.

    History is kept rather than overwritten, because a rollback is a generation
    too — it is a new number carrying an old spec, not an erasure of what happened
    in between.
    """

    number: int
    spec: ComputeSpec
    hash: str
    created_at: datetime
    applied: bool


class GenerationCreate(Struct, frozen=True):
    """Make an earlier generation's definition current again, as a new generation.

    The machines already up are not replaced: a size that differs is reconciled
    as a resize would be, and a machine bought from now on is built to the
    definition now current.
    """

    source: int


class Page[T](Struct, frozen=True):
    """A slice of a listing, and the cursor that continues it.

    ``next_cursor`` is null on the last page. Cursors are opaque and are not
    offsets — a row inserted mid-walk does not shift what a held cursor returns.

    ``total`` is how many rows the filters match, counted for the listings where
    counting is one more read of an index: fifty of fifty is a different answer
    from fifty of nine thousand, and a reader cannot tell them apart from a page.
    It is null where nothing counted.
    """

    items: tuple[T, ...]
    next_cursor: str | None = None
    total: int | None = None


class ProviderKind(Struct, frozen=True):
    """A kind of cloud this build can talk to, and what registering one needs.

    Capability negotiation, before anything is created: a kind absent from this
    list cannot be registered, usually because its SDK is not installed.
    """

    kind: str
    credential_fields: tuple[str, ...]
    offers_ttl_seconds: int


class ProviderCreate(Struct, frozen=True):
    """An account to register: what to call it, which cloud it is, and what opens it.

    The kind's adapter is built from it before the row is written, so an account
    it could not be opened as is refused here; no read path returns
    ``credentials`` afterwards.
    """

    name: str
    kind: str
    credentials: dict[str, str] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)


class Provider(Struct, frozen=True):
    """A registered account, as the API serves it — which is to say, without its secrets.

    ``offers_fetched_at`` and ``offers_count`` describe the cached catalog behind
    it, and ``last_error`` is why the last refresh failed. A failed refresh leaves
    the stale offers in place: stale offers beat no offers.
    """

    id: str
    name: str
    kind: str
    config: dict[str, Any]
    offers_ttl_seconds: int
    created_at: datetime
    offers_fetched_at: datetime | None = None
    offers_count: int = 0
    last_error: Error | None = None


class Offer(Struct, frozen=True):
    """One buyable machine shape from one account, normalized.

    The accelerator name and its VRAM are parsed into the shared vocabulary here
    rather than in each adapter, which is what stops the same GPU from being two
    different accelerators depending on who is selling it. ``price`` is the
    cheapest the offer can be had for, and it is what ordering and budget filters
    compare on.
    """

    id: str
    provider_id: str
    provider_name: str
    kind: str
    instance_type: str
    accelerator_count: int
    cpus: int
    memory_gb: float
    fetched_at: datetime
    expires_at: datetime
    accelerator: str | None = None
    region: str | None = None
    disk_gb: float | None = None
    architecture: str | None = None
    spot_price: float | None = None
    on_demand_price: float | None = None
    billing_unit: BillingUnit = "hour"
    available: int | None = None
    vram: float | None = None
    price: float | None = None
    specific: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize what an adapter handed over into what the market compares on.

        ``accelerator`` may be handed in exactly as the provider spells it
        ("NVIDIA H100 80GB SXM5", "H100-80G-PCIe"); it is normalized here into
        the shared vocabulary, and ``vram`` falls out of the same parse. Doing
        it in the struct rather than in each adapter is the point: eleven
        adapters normalizing on their own is how `h100` and `h100-sxm` ended up
        being different accelerators.

        ``architecture`` is normalized here for the same reason, with the opposite
        treatment of the unknown: a spelling the vocabulary does not have becomes
        ``None``. An adapter passes whatever its API said and cannot invent a
        third architecture, and an offer that reports nothing stays unsellable to
        a spec that asked for one.

        ``price`` is the cheapest the offer can be had for. Ordering and budget
        filters run on it, not on ``on_demand_price`` — several providers
        publish spot-only flavors, and comparing those on a price they do not
        have would hide them from every question about cost.
        """
        accelerator, vram = resolve(self.accelerator, self.vram)
        force_setattr(self, "accelerator", accelerator)
        force_setattr(self, "vram", vram)
        force_setattr(self, "architecture", architecture(self.architecture))

        prices = [price for price in (self.spot_price, self.on_demand_price) if price is not None]
        force_setattr(self, "price", min(prices) if prices else None)


type DependencyState = Literal["ok", "unreachable"]


class Liveness(Struct, frozen=True):
    """Whether the process answers, and what it is running.

    Says nothing about the store or the providers. The version rides along because
    it answers the second half of the only question a client asks before trusting a
    daemon it did not start: something is there, and it speaks this wire.

    The default is for decoding, not for answering — a daemon always says which
    skyward it is, and one that says nothing is one from before it could.
    """

    live: bool
    version: str = ""


class Readiness(Struct, frozen=True):
    """Whether the daemon can serve: schema in place, recovery done."""

    ready: bool


type PhaseMark = Literal["started", "completed", "failed"]
"""Whether a bootstrap phase opened, closed, or broke."""

type TaskEventState = Literal["started", "retrying", "succeeded", "failed", "cancelled", "timed_out", "indeterminate"]
"""What the stream says about an attempt at a task: that it began, that it is being tried again, or how it ended.

Not :data:`TaskState`, which is the task resource's own vocabulary: ``queued`` and
``running`` are states with no moment of their own, and ``started`` is a moment
rather than a state — the two are not the same alphabet and are not merged.
``retrying`` is the moment an attempt ended and another was written down in its
place; the task is queued again, and nothing terminal has been said. An ending is
one attempt's, so a broadcast says one per node, and the task has ended once the
last of them has.
"""

