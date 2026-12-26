"""What the user writes about an account, and what the daemon gets back.

A provider is written once and read twice: the client takes it apart into the
credentials and the config a provider row is made of, and the adapter puts it
back together on the other side of the wire. These are the two halves agreeing.
"""

import asyncio
import base64
import contextlib
import os
import shlex
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import asyncssh
import httpx
import msgspec
import pytest
import requests
from salad_cloud_sdk.net.transport.api_error import ApiError

import skyward as sky
from skyward.core.provider import resolve
from skyward.providers.registry import REGISTRY
from skyward.providers.runpod import RunPodProvider, _deploy_input, _machine
from skyward.providers.salad import (
    BANDWIDTH_CHECK,
    GATEWAY_ROUTE,
    NODE_COMMAND,
    PEER_URL,
    RELAY_COMMAND,
    RELAY_SCRIPT,
    SaladProvider,
    _Bridge,
    _first_answering,
    _one_word,
    _over_relay,
    _Relay,
    _relay_failure,
    _Way,
)
from skyward.providers.tensordock import TensorDockProvider
from skyward.server.application import market
from skyward.server.persistence.db import connect
from skyward.server.persistence.providers import ProviderStore
from skyward.shared import providers
from skyward.shared.errors import CapabilityMismatchError
from skyward.shared.providers import Provider
from skyward.shared.schemas import ComputeSpec, Image, NodeBounds, Offer, Page, ProviderCreate, ProviderRef, Spec, Worker

pytestmark = pytest.mark.local

ACCOUNTS = tuple(
    value
    for value in vars(providers).values()
    if isinstance(value, type) and issubclass(value, Provider) and value is not Provider
)


@pytest.fixture(autouse=True)
def nowhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No account of the machine running the tests answers for anything."""
    for account in ACCOUNTS:
        for variable in providers.variables(account).values():
            monkeypatch.delenv(variable, raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.delenv("SALAD_SSH_KEY_FILE", raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-such-file"))
    monkeypatch.setenv("HOME", str(tmp_path))


def describe_writing_a_provider() -> None:
    def it_keeps_the_secrets_out_of_the_config() -> None:
        credentials, config = resolve(sky.AWS(access_key_id="AKIA", secret_access_key="s3cret", region="eu-west-1"))

        assert credentials == {"access_key_id": "AKIA", "secret_access_key": "s3cret"}
        assert config["region"] == "eu-west-1"
        assert not credentials.keys() & config.keys(), "a field is a secret or a setting, never both"
        assert "name" not in config, "the alias names the row rather than living in it"

    def it_takes_the_environment_only_for_what_was_left_unset(monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RUNPOD_API_KEY", "from-the-environment")
        assert resolve(sky.RunPod())[0] == {"api_key": "from-the-environment"}
        assert resolve(sky.RunPod(api_key="written-down"))[0] == {"api_key": "written-down"}

    def describe_when_the_environment_is_silent() -> None:
        def it_falls_back_to_the_aws_credentials_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
            shared = tmp_path / "credentials"
            shared.write_text("[default]\naws_access_key_id = AKIAFILE\naws_secret_access_key = filesecret\n")
            monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(shared))

            assert resolve(sky.AWS())[0] == {"access_key_id": "AKIAFILE", "secret_access_key": "filesecret"}

        def it_reads_the_salad_key_from_the_file_named_for_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
            key = tmp_path / "id_ed25519"
            key.write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot really\n")
            monkeypatch.setenv("SALAD_SSH_KEY_FILE", str(key))

            assert resolve(sky.Salad())[0] == {"ssh_key": key.read_text()}, "the file's contents travel, never its path"
            assert resolve(sky.Salad(ssh_key="written-down"))[0] == {"ssh_key": "written-down"}

        def it_reads_the_salad_key_from_the_users_ed25519_key_when_no_file_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
            (tmp_path / ".ssh").mkdir()
            (tmp_path / ".ssh" / "id_ed25519").write_text("the user's own")
            named = tmp_path / "salad"
            named.write_text("the one named")

            assert resolve(sky.Salad())[0] == {"ssh_key": "the user's own"}

            monkeypatch.setenv("SALAD_SSH_KEY_FILE", str(named))
            assert resolve(sky.Salad())[0] == {"ssh_key": "the one named"}, "a file named for it wins over the default"

    def it_takes_one_region_or_several() -> None:
        assert sky.AWS(region="eu-west-1").regions == ("eu-west-1",)
        assert sky.AWS(region=("eu-west-1", "us-east-2")).regions == ("eu-west-1", "us-east-2")


def describe_handing_a_provider_to_the_daemon() -> None:
    @pytest.mark.parametrize("account", ACCOUNTS, ids=lambda account: account.kind)
    def it_comes_back_as_the_very_object_that_was_written(account: type[Provider]) -> None:
        written = account()
        credentials, config = resolve(written)
        wire = msgspec.json.decode(msgspec.json.encode({**credentials, **config}))

        assert msgspec.convert(wire, account) == written

    def it_is_refused_at_the_wire_when_a_setting_is_not_one_of_the_allowed() -> None:
        _, config = resolve(sky.RunPod())

        with pytest.raises(msgspec.ValidationError):
            msgspec.convert({**config, "cloud_type": "whatever"}, sky.RunPod)


def describe_the_adapters() -> None:
    def each_one_has_the_account_the_user_writes_for_it() -> None:
        kinds = {account.kind for account in ACCOUNTS}

        assert set(REGISTRY) <= kinds, "an adapter with no account is one nobody can configure"


def describe_the_adapter_the_store_hands_out() -> None:
    async def _stored(tmp_path: Path) -> tuple[ProviderStore, str]:
        await connect(tmp_path / "skyward.sqlite")
        store = ProviderStore()
        provider = await store.create(ProviderCreate(name="fakey", kind="fake", credentials={}, config={"region": "here"}))
        return store, provider.id

    async def it_is_built_once_and_reused(tmp_path: Path) -> None:
        store, provider = await _stored(tmp_path)

        first = await store.adapter(provider)

        assert await store.adapter(provider) is first, "an adapter holds a session worth keeping"
        assert await store.adapter("fakey") is first, "by name or by id, it is the same account"

    async def it_is_rebuilt_once_the_account_changes(tmp_path: Path) -> None:
        store, provider = await _stored(tmp_path)
        before = await store.adapter(provider)

        await store.update(provider, ProviderCreate(name="fakey", kind="fake", credentials={}, config={"region": "elsewhere"}))
        after = await store.adapter(provider)

        assert after is not before, "an adapter built from the old config would keep answering for it"
        assert await store.adapter(provider) is after


def describe_a_salad_container_group_nobody_wrote_down() -> None:
    """Salad has no tags, and a launch records nothing: the name is the whole record.

    The window between a group existing and the daemon writing it down is a launch
    long — minutes, on a provider that is asked to wait for an allocation — so a
    group has to be findable without the binding, or it is a container that bills
    until somebody notices it in the portal.
    """

    class _Salad:
        """The project as Salad has it: some of this compute's groups, and another's."""

        def __init__(self, instances: dict[str, str], pulled: float, stopped: frozenset[str] = frozenset()) -> None:
            self._instances = instances
            self._pulled = pulled
            self._stopped = stopped
            self.deleted: list[str] = []
            self.started: list[str] = []
            self.created: list[Any] = []
            self.quota_full = False
            self.refusal: tuple[int, str | None] | None = None
            self.silence: Exception | None = None

        async def create_container_group(self, body: Any, organization: str, project: str) -> None:
            self.created.append(body)
            if self.silence:
                raise self.silence
            if self.refusal:
                status, problem = self.refusal
                raise ApiError("Refused", status, SimpleNamespace(body={"type": problem, "status": status} if problem else {}))

        async def list_container_groups(self, organization: str, project: str) -> Any:
            mine = [
                SimpleNamespace(
                    name=name,
                    networking=SimpleNamespace(dns=f"{name}.salad.cloud"),
                    current_state=SimpleNamespace(status="stopped" if name in self._stopped else "deploying"),
                )
                for name in self._instances
            ]
            return SimpleNamespace(items=[*mine, SimpleNamespace(name="skyward-cmp-2-bbbb", networking=None, current_state=None)])

        async def start_container_group(self, organization: str, project: str, name: str) -> None:
            self.started.append(name)
            if self.quota_full:
                raise ApiError("Bad Request", 400, SimpleNamespace(body={"type": "replicas_quota_exceeded", "status": 400}))

        async def list_container_group_instances(self, organization: str, project: str, name: str) -> Any:
            state = self._instances[name]
            return SimpleNamespace(instances=[SimpleNamespace(state=state, ready=False, pulling_progress=self._pulled)] if state else [])

        async def delete_container_group(self, organization: str, project: str, name: str) -> None:
            self.deleted.append(name)

    def _salad(instances: dict[str, str], pulled: float = 0.43, stopped: frozenset[str] = frozenset(), **config: Any) -> tuple[SaladProvider, _Salad]:
        settings = {"organization": "org", "project": "proj", "transport": "gateway", **config}
        provider = SaladProvider.create("prv_salad", "salad", {"api_key": "not-a-key"}, settings)
        groups = _Salad(instances, pulled, stopped)
        provider._sdk = SimpleNamespace(container_groups=groups)
        return provider, groups

    async def it_is_still_one_of_the_computes_machines() -> None:
        provider, _ = _salad({"skyward-cmp-1-aaaa": "downloading"})

        observed = await provider.machines({"compute_id": "cmp_1"})

        assert set(observed) == {"skyward-cmp-1-aaaa"}, "found by the compute in its name, not by the binding"
        assert observed["skyward-cmp-1-aaaa"].state == "pending"
        assert observed["skyward-cmp-1-aaaa"].progress == "downloading", "a pull is progress, and the deadline is measured against it"
        assert observed["skyward-cmp-1-aaaa"].completion == 0.43, "how far into the pull, as a number a bar can be drawn from"

    async def it_says_it_is_waiting_when_salad_has_allocated_nothing() -> None:
        provider, _ = _salad({"skyward-cmp-1-aaaa": ""})

        observed = await provider.machines({"compute_id": "cmp_1"})

        assert observed["skyward-cmp-1-aaaa"].progress == "waiting for salad to allocate a machine", "one answer, so the deadline runs"
        assert observed["skyward-cmp-1-aaaa"].completion is None, "there is no fraction of a machine that was never allocated"

    async def it_is_started_when_salad_created_it_stopped() -> None:
        """Salad's autostart is a start it schedules after creating the group, and one it sometimes never sends."""
        provider, groups = _salad({"skyward-cmp-1-aaaa": ""}, stopped=frozenset({"skyward-cmp-1-aaaa"}))

        observed = await provider.machines({"compute_id": "cmp_1"})

        assert groups.started == ["skyward-cmp-1-aaaa"], "asked for again, since the one asked for at creation never happened"
        assert observed["skyward-cmp-1-aaaa"].state == "pending"
        assert observed["skyward-cmp-1-aaaa"].progress == "starting", "a start is movement, so the deadline is measured against it"

    async def it_says_why_when_salad_will_not_start_it() -> None:
        provider, groups = _salad({"skyward-cmp-1-aaaa": ""}, stopped=frozenset({"skyward-cmp-1-aaaa"}))
        groups.quota_full = True

        observed = await provider.machines({"compute_id": "cmp_1"})

        assert observed["skyward-cmp-1-aaaa"].progress == "salad refused to start it: replicas_quota_exceeded", "the reason, on the node"

    async def it_reports_the_pull_as_a_fraction_whichever_way_salad_says_it() -> None:
        """Salad sends a fraction where its own sdk promises a percentage."""
        provider, _ = _salad({"skyward-cmp-1-aaaa": "downloading"}, pulled=43)

        observed = await provider.machines({"compute_id": "cmp_1"})

        assert observed["skyward-cmp-1-aaaa"].completion == 0.43, "43 out of a hundred and 0.43 of one are the same pull"

    async def it_is_taken_down_with_the_compute() -> None:
        provider, groups = _salad({"skyward-cmp-1-aaaa": "downloading"})

        await provider.release({"compute_id": "cmp_1"})

        assert groups.deleted == ["skyward-cmp-1-aaaa"], "everything of this compute's, and nothing of anybody else's"

    launching = {"compute_id": "cmp_1", "image": "ubuntu:24.04", "public_key": "ssh-ed25519 AAAA"}

    @pytest.mark.parametrize("refusal", [(400, "name_conflict"), (409, None)], ids=["name_conflict", "conflict"])
    async def it_is_what_a_retried_launch_answers_with(refusal: tuple[int, str | None]) -> None:
        """A create whose reply is lost is retried, and Salad answers the retry ``400 name_conflict``.

        That group is the one the launch asked for. Refused, the node kept no machine, so deleting
        the compute deleted nothing: Salad's listing, the only other way to it, did not show it.
        """
        provider, groups = _salad({})
        groups.refusal = refusal

        machine = await provider.launch(launching, "on_demand", "aaaa")

        assert machine.id == "skyward-cmp-1-aaaa", "the group the lost reply would have named, written down by name"

    @pytest.mark.parametrize(
        "silence",
        [ApiError("504 error", 504), ApiError("Request timed out", 408), requests.ConnectionError("connection reset")],
        ids=["gateway_timeout", "timeout", "connection_cut"],
    )
    async def it_is_written_down_when_salad_never_answers_its_creation(silence: Exception) -> None:
        """A create Salad never answers may have made the group, and that group is one its listing leaves out.

        Refused, the node kept no machine: nothing terminated it and nothing listed it, so it held a
        replica of the account's quota for two months, a machine that never ran.
        """
        provider, groups = _salad({})
        groups.silence = silence

        machine = await provider.launch(launching, "on_demand", "aaaa")
        await provider.terminate(launching, (machine.id,))

        assert machine.id == "skyward-cmp-1-aaaa", "written down by name, in case the creation was made"
        assert groups.deleted == ["skyward-cmp-1-aaaa"], "and taken down by that name, which Salad answers without listing it"

    async def it_is_not_launched_when_salad_refuses_it_for_anything_else() -> None:
        provider, groups = _salad({})
        groups.refusal = (400, "created_replicas_quota_exceeded")

        with pytest.raises(ApiError):
            await provider.launch(launching, "on_demand", "aaaa")

    def describe_held_to_a_speed() -> None:
        """Salad filters nodes by nothing about their network, so the container measures its own."""

        async def it_is_told_the_speeds_the_account_requires() -> None:
            provider, groups = _salad({}, min_download_mbps=25, min_upload_mbps=10)

            await provider.launch(launching, "on_demand", "aaaa")

            container = groups.created[0].container
            assert container.environment_variables["MIN_DOWNLOAD_MBPS"] == "25", "each threshold, where the container's command reads it"
            assert container.environment_variables["MIN_UPLOAD_MBPS"] == "10"
            assert "169.254.169.254/v1/reallocate" in container.command[-1], "and what a node short of one does about itself"

        async def it_is_launched_with_a_command_salad_accepts() -> None:
            """Salad refuses a group any element of whose command is past 2497 characters, with a 400 that does not say so."""
            provider, groups = _salad({}, min_download_mbps=25, min_upload_mbps=10)

            await provider.launch(launching, "on_demand", "aaaa")

            assert max(map(len, groups.created[0].container.command)) <= 2497

        async def it_is_told_only_the_direction_the_account_names() -> None:
            provider, groups = _salad({}, min_upload_mbps=10)

            await provider.launch(launching, "on_demand", "aaaa")

            environment = groups.created[0].container.environment_variables
            assert environment["MIN_UPLOAD_MBPS"] == "10"
            assert "MIN_DOWNLOAD_MBPS" not in environment, "the download goes unmeasured"

        async def it_measures_nothing_when_the_account_requires_nothing() -> None:
            provider, groups = _salad({})

            await provider.launch(launching, "on_demand", "aaaa")

            environment = groups.created[0].container.environment_variables
            assert not {"MIN_DOWNLOAD_MBPS", "MIN_UPLOAD_MBPS"} & environment.keys(), "the command skips the checks it was not given a speed for"

        def describe_measured_on_the_node() -> None:
            """The check under ``sh``, against a ``curl`` that answers each transfer as told and a ``sleep`` that does not wait.

            An answer is what ``curl -w`` prints, ``code:bytes:ended:began``, and the exit status it leaves.
            """

            def _checked(tmp_path: Path, **environment: str) -> tuple[subprocess.CompletedProcess[str], Path]:
                tools = tmp_path / "bin"
                tools.mkdir()
                (tools / "curl").write_text(
                    '#!/bin/sh\ncase "$*" in\n'
                    "  *__down*) set -- $DOWNLOAD;;\n"
                    "  *__up*) cat > /dev/null; set -- $UPLOAD;;\n"
                    '  *) echo "$*" >> "$REALLOCATED"; exit 0;;\n'
                    'esac\nprintf %s "$1"; exit $2\n'
                )
                (tools / "sleep").write_text("#!/bin/sh\n")
                for tool in tools.iterdir():
                    tool.chmod(0o755)
                reallocated = tmp_path / "reallocated"
                ran = subprocess.run(
                    ["sh", "-c", BANDWIDTH_CHECK],
                    env={"PATH": f"{tools}:{os.environ['PATH']}", "REALLOCATED": str(reallocated), **environment},
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                return ran, reallocated

            def it_adds_up_what_every_connection_moved_over_the_time_they_moved_it(tmp_path: Path) -> None:
                ran, reallocated = _checked(tmp_path, MIN_DOWNLOAD_MBPS="300", DOWNLOAD="200:25000000:2.5:0.5 0")

                assert ran.returncode == 0
                assert "800 Mbps download" in ran.stdout, "eight connections of 25 MB in two seconds, where one alone reads 100"
                assert not reallocated.exists()

            def it_measures_an_upload_the_time_limit_cut(tmp_path: Path) -> None:
                """A cut upload has no ``200``: it is measured by having been cut, curl's exit 28, with something sent."""
                ran, reallocated = _checked(tmp_path, MIN_UPLOAD_MBPS="120", UPLOAD="000:5000000:15:0.5 28")

                assert ran.returncode == 1
                assert "insufficient upload bandwidth: best of 3 attempts 22 Mbps, 120 Mbps required" in reallocated.read_text()

            def it_carries_on_when_the_test_does_not_answer(tmp_path: Path) -> None:
                ran, reallocated = _checked(tmp_path, MIN_DOWNLOAD_MBPS="300", DOWNLOAD="000:0:5:0 28")

                assert ran.returncode == 0
                assert "download bandwidth unmeasured, carrying on" in ran.stdout
                assert not reallocated.exists(), "an endpoint that is down says nothing about the node"


def describe_what_a_salad_account_may_buy() -> None:
    """Salad prices its GPU classes and nothing else, and it sells more than it prices.

    A CPU-only container group is the same request without a GPU class, and until it
    was offered there was no way to buy one: every Salad offer carried a GPU class,
    so a compute that named no accelerator matched GPU classes alone and a node meant
    to run sklearn came up holding a GPU.

    What it does *not* cost is the surprise. A GPU class bills no vCPU or RAM beside
    it, so its quoted price is the whole node, and Salad's cheapest classes undercut
    a CPU-only node of the same size. Which of the two shelves a compute is sold from
    is therefore the price's answer, not this module's.
    """

    def _classes(*specs: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(
            items=[
                SimpleNamespace(
                    id_=spec.get("id", "gpu-1"),
                    name=spec.get("name", "RTX 3060"),
                    gpu_count=1,
                    max_storage=50 * 1024**3,
                    gpu_class_type="gpu",
                    prices=[SimpleNamespace(price=spec.get("price", "0.047"), priority="low")],
                )
                for spec in specs or ({},)
            ]
        )

    def _salad(classes: SimpleNamespace, **config: Any) -> SaladProvider:
        settings = {"organization": "org", "project": "proj", "transport": "gateway", **config}
        provider = SaladProvider.create("prv_salad", "salad", {"api_key": "not-a-key"}, settings)

        async def list_gpu_classes(organization: str) -> SimpleNamespace:
            return classes

        provider._sdk = SimpleNamespace(organization_data=SimpleNamespace(list_gpu_classes=list_gpu_classes))
        return provider

    async def _offered(provider: SaladProvider) -> tuple[Offer, ...]:
        return tuple([offer async for offer in provider.offers()])

    async def _shelf(provider: SaladProvider) -> Any:
        offers = await _offered(provider)

        class Shelf:
            async def list(self, **query: Any) -> Page[Offer]:
                return Page(items=offers, total=len(offers))

        return Shelf()

    def _spec(**wanted: Any) -> ComputeSpec:
        return ComputeSpec(
            specs=(Spec(provider=ProviderRef(kind="salad", name="salad"), **wanted),),
            nodes=NodeBounds(initial=1),
            image=Image(python="3.13"),
            worker=Worker(concurrency=1, executor="thread"),
        )

    async def _requested(provider: SaladProvider, offer: Offer, spec: ComputeSpec | None = None) -> tuple[Mapping[str, Any], Any]:
        """The binding an offer leads to, and the resources Salad is asked for with it."""
        binding = await provider.initialize("cmp_1", spec or _spec(), offer, "on_demand", "ssh-ed25519 AAAA")
        container = provider._group_body("skyward-cmp-1-aaaa", binding).container
        assert container is not None
        return binding, container.resources

    async def it_sells_a_node_without_a_gpu_to_a_compute_that_asked_for_none() -> None:
        """What the CPU-only shelf is for: before it, this compute could only be sold a GPU."""
        provider = _salad(_classes())

        bought, _ = await market.pick(_spec(cpus=4, memory_gb=8), await _shelf(provider))

        assert bought.accelerator is None, "a CPU node is cheaper than the GPU class, and now there is one to buy"
        assert (bought.cpus, bought.memory_gb) == (4, 8), "the smallest published size that satisfies the spec"
        assert bought.price == pytest.approx(4 * 0.005 + 8 * 0.001), "vCPU-hours and GB-hours at the account's rates"

    async def it_does_not_sell_a_gpu_just_because_it_is_cheaper() -> None:
        """Salad throws the vCPUs and RAM in with a GPU class, so a GPU can undercut the CPU node.

        A cheap class is a cheaper 8x16 than 8x16 of CPU is, and while the market picks
        the cheapest offer that fits, "fits" no longer includes an accelerator nobody
        asked for. Paying less is not the only cost: a GPU class places on the machines
        that have that GPU, which is a smaller pool than the one a CPU node runs on.
        """
        provider = _salad(_classes({"price": "0.015"}))

        bought, _ = await market.pick(_spec(cpus=8, memory_gb=16), await _shelf(provider))

        assert bought.accelerator is None, "a spec that named no accelerator is not sold one at any price"
        assert bought.price == pytest.approx(8 * 0.005 + 16 * 0.001), "the CPU node, dearer than the GPU class it was not sold"

    async def it_still_sells_the_gpu_to_a_compute_that_wants_one() -> None:
        provider = _salad(_classes())

        bought, _ = await market.pick(_spec(accelerator="rtx3060"), await _shelf(provider))

        assert bought.accelerator == "rtx-3060", "the CPU sizes are alongside the GPU classes, not instead of them"
        assert bought.price == 0.047, "a GPU class quotes the whole node: Salad bills no vCPU or RAM beside it"

    async def it_sells_the_gpu_to_a_spec_that_sizes_it() -> None:
        provider = _salad(_classes())

        bought, _ = await market.pick(_spec(accelerator="rtx3060", cpus=16, memory_gb=32), await _shelf(provider))

        assert bought.accelerator == "rtx-3060", "a GPU class is published at the largest group, so any size up to it fits"

    async def it_offers_every_cpu_size_salad_would_take() -> None:
        """Salad sizes a container group from the request, so there is no size to leave out."""
        provider = _salad(_classes())

        sizes = {(offer.cpus, offer.memory_gb) for offer in await _offered(provider) if offer.accelerator is None}

        assert {(5, 7), (4, 4), (16, 32), (1, 1)} <= sizes, "an arbitrary size is one Salad takes, so it is one to buy"
        assert len(sizes) == 16 * 32, "all of them: a size off the shelf is a size nobody can ask for"

    async def it_prices_every_cpu_size_by_what_it_is_made_of() -> None:
        provider = _salad(_classes(), vcpu_price=0.005, memory_price=0.001)

        priced = {(offer.cpus, offer.memory_gb): offer.price for offer in await _offered(provider) if offer.accelerator is None}

        assert priced[(4, 4)] == pytest.approx(0.024), "four vCPU-hours and four GB-hours"
        assert priced[(16, 32)] == pytest.approx(0.112), "and the largest is the same arithmetic"

    async def it_creates_a_cpu_group_at_the_size_that_was_bought() -> None:
        provider = _salad(_classes())
        offer = next(offer for offer in await _offered(provider) if (offer.cpus, offer.memory_gb) == (2, 4))

        binding, resources = await _requested(provider, offer)

        assert (binding["cpu"], binding["memory"]) == (2, 4096), "the offer the market picked is the size"
        assert (resources.cpu, resources.memory) == (2, 4096)
        assert not hasattr(resources, "gpu_classes"), "no gpu class is asked for, which is what makes it a CPU-only group"

    async def it_creates_a_gpu_group_at_the_size_the_spec_asked_for() -> None:
        """A GPU class is one offer for every size, so the size can only be the spec's."""
        provider = _salad(_classes({"id": "gpu-uuid"}))
        offer = next(offer for offer in await _offered(provider) if offer.accelerator is not None)

        _, resources = await _requested(provider, offer, _spec(accelerator="rtx3060", cpus=8, memory_gb=16))

        assert resources.gpu_classes == ["gpu-uuid"], "the class travels from the offer to the request that creates the group"
        assert (resources.cpu, resources.memory) == (8, 16384), "the spec's size, not the offer's"

    async def it_creates_a_gpu_group_the_spec_left_unsized_at_the_largest_size() -> None:
        provider = _salad(_classes())
        offer = next(offer for offer in await _offered(provider) if offer.accelerator is not None)

        _, resources = await _requested(provider, offer, _spec(accelerator="rtx3060", cpus=4))

        assert (resources.cpu, resources.memory) == (4, 32768), "what the spec leaves out is the offer's, which costs nothing more"

    async def it_sizes_a_gpu_group_by_the_alternative_that_wants_a_gpu() -> None:
        provider = _salad(_classes())
        offer = next(offer for offer in await _offered(provider) if offer.accelerator is not None)
        spec = ComputeSpec(
            specs=(
                Spec(provider=ProviderRef(kind="salad"), cpus=2, memory_gb=2),
                Spec(provider=ProviderRef(kind="salad"), accelerator="rtx3060", cpus=8, memory_gb=16),
            ),
            nodes=NodeBounds(initial=1),
            image=Image(python="3.13"),
            worker=Worker(concurrency=1, executor="thread"),
        )

        _, resources = await _requested(provider, offer, spec)

        assert (resources.cpu, resources.memory) == (8, 16384), "the CPU-only alternative does not size the GPU node"


def describe_what_a_tensordock_account_may_buy() -> None:
    """TensorDock bills a VM by its parts, so every size is its own offer and the spec picks one."""

    location = {
        "id": "loc-1",
        "country": "United States",
        "tier": 1,
        "gpus": [
            {
                "v0Name": "geforcertx4090-pcie-24gb",
                "displayName": "GeForce RTX 4090 PCIe 24GB",
                "max_count": 1,
                "price_per_hr": 0.35,
                "resources": {"max_vcpus": 4, "max_ram_gb": 8, "max_storage_gb": 500},
                "pricing": {"per_vcpu_hr": 0.003, "per_gb_ram_hr": 0.002, "per_gb_storage_hr": 0.0001},
            },
        ],
    }

    @pytest.fixture
    def provider(monkeypatch: pytest.MonkeyPatch) -> TensorDockProvider:
        client = httpx.AsyncClient
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"data": {"locations": [location]}}))
        monkeypatch.setattr(httpx, "AsyncClient", lambda **options: client(transport=transport, **options))
        return TensorDockProvider.create("prv_td", "tensordock", {"api_token": "not-a-token"}, {})

    async def _offered(provider: TensorDockProvider) -> tuple[Offer, ...]:
        return tuple([offer async for offer in provider.offers()])

    async def it_offers_every_size_a_vm_of_that_gpu_may_claim(provider: TensorDockProvider) -> None:
        sizes = {(offer.cpus, offer.memory_gb) for offer in await _offered(provider)}

        assert len(sizes) == 4 * 8, "every vCPU count up to max_vcpus, with every GB up to max_ram_gb"
        assert {(1, 1), (3, 5), (4, 8)} <= sizes

    async def it_prices_a_size_by_what_it_is_made_of(provider: TensorDockProvider) -> None:
        priced = {(offer.cpus, offer.memory_gb): offer.on_demand_price for offer in await _offered(provider)}

        assert priced[(2, 4)] == pytest.approx(0.35 + 2 * 0.003 + 4 * 0.002 + 100 * 0.0001), "the GPU, the vCPUs, the RAM and the disk"

    async def it_creates_the_vm_at_the_size_the_spec_asked_for(provider: TensorDockProvider) -> None:
        offers = await _offered(provider)

        class Shelf:
            async def list(self, **query: Any) -> Page[Offer]:
                return Page(items=offers, total=len(offers))

        spec = ComputeSpec(
            specs=(Spec(provider=ProviderRef(kind="tensordock"), accelerator="rtx4090", cpus=3, memory_gb=5),),
            nodes=NodeBounds(initial=1),
            image=Image(python="3.13"),
            worker=Worker(concurrency=1, executor="thread"),
        )

        bought, _ = await market.pick(spec, Shelf())
        binding = await provider.initialize("cmp_1", spec, bought, "on_demand", "ssh-ed25519 AAAA")

        assert (binding["vcpus"], binding["ram_gb"]) == (3, 5), "the cheapest size that fits is the spec's own"


def describe_a_pod_the_cloud_refuses_to_deploy() -> None:
    """RunPod answers problem+json, and the two refusals that matter read alike without it."""

    binding = {
        "prefix": "skyward-cmp_1-",
        "image": "runpod/base:1.0.0",
        "gpu_type_id": "NVIDIA GeForce RTX 4090",
        "gpu_count": 1,
        "cloud_type": "SECURE",
        "container_disk_gb": 50,
        "public_key": "ssh-ed25519 AAAA",
    }

    async def _refused(status: int, body: object) -> Exception:
        provider = RunPodProvider.create("prv_runpod", "runpod", {"api_key": "not-a-key"}, {})
        transport = httpx.MockTransport(lambda _: httpx.Response(status, json=body))

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(Exception) as refusal:
                await provider._deploy(client, binding, "on_demand", "nod-1")

        return refusal.value

    async def it_says_which_of_the_two_refusals_it_was() -> None:
        out_of_stock = await _refused(400, {"detail": "There are no longer any instances available with the requested specifications.", "status": 400})
        nonsense = await _refused(422, {"detail": "Unknown GPU type: NVIDIA GeForce RTX 9090", "status": 422})

        assert "no longer any instances available" in str(out_of_stock), "the one worth trying again"
        assert "Unknown GPU type" in str(nonsense), "the one that never will be"

    async def it_falls_back_to_what_was_written_when_it_is_not_problem_json() -> None:
        answer = await _refused(502, "upstream is down")

        assert "upstream is down" in str(answer)


def describe_a_pod_as_runpod_reports_it() -> None:
    """A pod read by id is the only thing the daemon has to decide a machine is reachable."""

    def it_is_reachable_once_a_public_port_is_published_for_its_ssh() -> None:
        machine = _machine({
            "id": "4vkil6xz1jd8tr",
            "name": "skyward-cmp_a275b416888f-nod-5ac8247f",
            "status": "RUNNING",
            "runtime": None,
            "publicIp": None,
            "portMappings": None,
            "globalNetworking": {"enabled": False},
            "ssh": {
                "proxy": {"host": "ssh.runpod.io", "port": 22, "username": "4vkil6xz1jd8tr-64411c41", "command": "ssh ..."},
                "direct": {"host": "69.30.119.250", "port": 10465, "username": "root", "command": "ssh ..."},
            },
        }, "skyward-cmp_a275b416888f-")

        assert machine is not None
        assert machine.state == "running"
        assert (machine.host, machine.port) == ("69.30.119.250", 10465)
        assert machine.node == "nod-5ac8247f", "the claim it was launched under, read back off its name"

    def it_is_asked_for_with_the_flag_that_publishes_the_port() -> None:
        deploy = _deploy_input(
            {
                "prefix": "skyward-cmp_1-",
                "image": "runpod/base:1.0.0",
                "gpu_type_id": "NVIDIA GeForce RTX 4090",
                "gpu_count": 1,
                "cloud_type": "SECURE",
                "container_disk_gb": 50,
                "public_key": "ssh-ed25519 AAAA",
            },
            "on_demand",
            "nod-1",
        )

        assert deploy["name"] == "skyward-cmp_1-nod-1", "the claim rides in the only field runpod lets an adapter read back"
        assert deploy["startSsh"] is True, "without it runpod publishes no port and the node is unreachable"
        assert "22/tcp" in deploy["ports"], "and the flag alone is not enough"
        assert deploy["env"]["SKYWARD_PUBLIC_KEY"] == "ssh-ed25519 AAAA", "the compute's key travels in a variable of its own"
        assert "PUBLIC_KEY" not in deploy["env"], "PUBLIC_KEY is runpod's, and a second writer on it costs the daemon its access"
        assert '"$PUBLIC_KEY" "$SKYWARD_PUBLIC_KEY"' in deploy["args"], "the node trusts the account's keys and the compute's"

    def it_is_still_pending_while_the_running_pod_has_none() -> None:
        machine = _machine({
            "id": "jj4obfs25b0xig",
            "status": "RUNNING",
            "runtime": None,
            "globalNetworking": {"enabled": False},
            "ssh": {"proxy": {"host": "ssh.runpod.io", "port": 22, "username": "x", "command": "ssh ..."}, "direct": None},
        }, "skyward-cmp_1-")

        assert machine is not None
        assert machine.state == "pending", "the proxy is an interactive shell, not somewhere a node can be bootstrapped"
        assert machine.host is None

    @pytest.mark.parametrize("status", ["EXITED", "ERROR", "TERMINATED"])
    def it_is_reported_gone_once_it_has_stopped(status: str) -> None:
        assert _machine({"id": "jj4obfs25b0xig", "status": status}, "skyward-cmp_1-") is None

    async def it_is_read_one_pod_at_a_time_because_the_listing_never_carries_the_address(monkeypatch: pytest.MonkeyPatch) -> None:
        proxy = {"host": "ssh.runpod.io", "port": 22, "username": "x", "command": "ssh ..."}
        listed = {"id": "7mny2advovnoiz", "name": "skyward-cmp_1-nod-1", "status": "RUNNING", "ssh": {"proxy": proxy, "direct": None}}
        direct = {"host": "213.173.108.169", "port": 11238, "username": "root", "command": "ssh ..."}

        def answer(request: httpx.Request) -> httpx.Response:
            match request.url.path:
                case "/v2/pods":
                    return httpx.Response(200, json={"pods": [listed, {**listed, "id": "someone-else", "name": "theirs"}]})
                case "/v2/pods/7mny2advovnoiz":
                    return httpx.Response(200, json={**listed, "ssh": {"proxy": proxy, "direct": direct}})
                case _:
                    return httpx.Response(404, json={"detail": "pod not found"})

        client = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **options: client(transport=httpx.MockTransport(answer), **options))
        provider = RunPodProvider.create("prv_runpod", "runpod", {"api_key": "not-a-key"}, {})

        machines = await provider.machines({"prefix": "skyward-cmp_1-"})

        assert list(machines) == ["7mny2advovnoiz"]
        assert machines["7mny2advovnoiz"].state == "running"
        assert (machines["7mny2advovnoiz"].host, machines["7mny2advovnoiz"].port) == ("213.173.108.169", 11238)


def describe_a_salad_node_reached_over_the_relay() -> None:
    """Salad's SSH relay is an exec into the container from Salad's side, on a PTY it allocates whether asked to or not.

    What the daemon meets is a Go SSH server that names the container first, on the
    same stream, then runs what it was handed, and a cooked PTY that echoes whatever
    arrives. The fake here does the same, and withholds the container's banner until
    told to, so a bridge that forwards before the container has spoken is caught by
    its own echo arriving first.
    """

    class _Admitting(asyncssh.SSHServer):
        def begin_auth(self, username: str) -> bool:
            return True

        def public_key_auth_supported(self) -> bool:
            return True

        def validate_public_key(self, username: str, key: asyncssh.SSHKey) -> bool:
            return True

    class _FakeRelay:
        def __init__(self, container_running: bool = True) -> None:
            self.container_running = container_running
            self.commands: list[str] = []
            self.answer = asyncio.Event()
            self.host_key = asyncssh.generate_private_key("ssh-ed25519")
            self._acceptor: asyncssh.SSHAcceptor | None = None

        async def __aenter__(self) -> Self:
            self._acceptor = await asyncssh.listen(
                "127.0.0.1",
                0,
                server_host_keys=[self.host_key],
                server_factory=_Admitting,
                process_factory=self._session,
                encoding=None,
            )
            return self

        async def __aexit__(self, *_: object) -> None:
            if self._acceptor is not None:
                self._acceptor.close()

        @property
        def where(self) -> _Relay:
            assert self._acceptor is not None
            return _Relay("127.0.0.1", self._acceptor.get_port(), self.host_key.get_fingerprint())

        async def _session(self, process: asyncssh.SSHServerProcess[bytes]) -> None:
            self.commands.append(process.command or "")
            process.stdout.write(b"Connecting to container c-1\r\n")
            if not self.container_running:
                process.exit(1)
                return
            echo = asyncio.create_task(self._echo(process))
            await self.answer.wait()
            process.stdout.write(b"SSH-2.0-OpenSSH_9.6\r\n")
            await echo
            process.exit(1)

        async def _echo(self, process: asyncssh.SSHServerProcess[bytes]) -> None:
            with contextlib.suppress(OSError, asyncssh.Error):
                while chunk := await process.stdin.read(65536):
                    process.stdout.write(chunk)

    class _Groups:
        """One running group whose instance Salad has scheduled on a node, with the relay's door on it."""

        def __init__(self, relay: _Relay) -> None:
            self._relay = relay
            self.deleted: list[str] = []

        async def list_container_groups(self, organization: str, project: str) -> Any:
            group = SimpleNamespace(
                name="skyward-cmp-1-aaaa",
                networking=SimpleNamespace(dns="aaaa.salad.cloud"),
                current_state=SimpleNamespace(status="running"),
            )
            return SimpleNamespace(items=[group])

        async def list_container_group_instances(self, organization: str, project: str, name: str) -> Any:
            instance = SimpleNamespace(
                state="running",
                ready=True,
                pulling_progress=0.0,
                ssh_ip=self._relay.host,
                ssh_port=self._relay.port,
                ssh_host_key_fingerprint=f"{self._relay.fingerprint} (ED25519)",
            )
            return SimpleNamespace(instances=[instance])

        async def delete_container_group(self, organization: str, project: str, name: str) -> None:
            self.deleted.append(name)

    relay_key = asyncssh.generate_private_key("ssh-ed25519")

    def _account(**config: Any) -> SaladProvider:
        credentials = {"api_key": "not-a-key", "ssh_key": relay_key.export_private_key().decode()}
        return SaladProvider.create("prv_salad", "salad", credentials, {"organization": "org", "project": "proj", **config})

    async def it_carries_ssh_from_the_containers_banner_on() -> None:
        async with _FakeRelay() as relay:
            bridge = _Bridge(partial(_over_relay, relay.where, relay_key))
            await bridge.start()
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", bridge.port)
                writer.write(b"SSH-2.0-client\r\n")
                await writer.drain()
                relay.answer.set()

                assert await reader.readexactly(21) == b"SSH-2.0-OpenSSH_9.6\r\n", "what the relay said of itself never reaches the client"
                assert await reader.readexactly(16) == b"SSH-2.0-client\r\n", "the client's bytes waited for the container to speak, then went"
                writer.close()
            finally:
                await bridge.close()
            assert relay.commands == [RELAY_COMMAND], "one session per connection, running the bridge"

    def it_hands_the_relay_the_script_in_one_word() -> None:
        """The relay splits its command on whitespace and ignores quoting, so the script travels encoded."""
        word = RELAY_COMMAND.removeprefix("sh -c ")
        assert " " not in word
        assert base64.b64decode(word.split("echo${IFS}")[1].split("|")[0]) == RELAY_SCRIPT.encode()

        run = subprocess.run(["sh", "-c", _one_word("echo one  two; echo three")], capture_output=True, text=True, check=True)

        assert run.stdout == "one two\nthree\n", "the shell puts the spaces back and runs the script whole"

    async def it_refuses_a_relay_showing_another_host_key() -> None:
        async with _FakeRelay() as relay:
            bridge = _Bridge(partial(_over_relay, replace(relay.where, fingerprint="SHA256:somebody-else"), relay_key))
            await bridge.start()
            try:
                reader, _ = await asyncio.open_connection("127.0.0.1", bridge.port)

                assert await reader.read() == b"", "nothing is carried"
            finally:
                await bridge.close()
            assert relay.commands == [], "and no session was opened"

    async def it_is_running_once_the_relay_reaches_its_sshd() -> None:
        """The relay admits a session as soon as the instance is scheduled; the container's banner is what counts."""

        async def booting(group_name: str) -> str:
            return "booting"

        async with _FakeRelay(container_running=False) as relay:
            provider = _account(transport="ssh")
            provider._sdk = SimpleNamespace(container_groups=_Groups(relay.where))
            provider._booting = booting
            try:
                before = await provider.machines({"compute_id": "cmp_1"})
                assert before["skyward-cmp-1-aaaa"].state == "pending", "a session that ends before the banner is a container not yet running"
                ended = f"ssh {relay.where.host}:{relay.where.port}: the session ended before the container's sshd answered"
                assert before["skyward-cmp-1-aaaa"].unreachable == ended, "and that is what it says"

                relay.container_running = True
                relay.answer.set()
                after = await provider.machines({"compute_id": "cmp_1"})

                assert after["skyward-cmp-1-aaaa"].state == "running"
                assert after["skyward-cmp-1-aaaa"].host == "127.0.0.1", "a loopback port, like any other provider's host"
                assert len(relay.commands) == 2, "one session sounded it each pass; the bridge opens one per connection"
                assert after["skyward-cmp-1-aaaa"].private_host == "aaaa.salad.cloud", "its peers know it by its gateway's domain"
                assert after["skyward-cmp-1-aaaa"].peer_url == PEER_URL, "and reach it through that gateway, whichever way the daemon took"
            finally:
                await provider.release({"compute_id": "cmp_1"})

    def describe_the_gateways_route() -> None:
        """One port, two destinations: the path a WebSocket asks for is where it goes."""

        def _destination(uri: str) -> str:
            script = GATEWAY_ROUTE.replace("exec /usr/local/bin/websocat --binary - ", "echo ")
            return subprocess.run(["sh", "-c", script], env={"WEBSOCAT_URI": uri}, capture_output=True, text=True, check=True).stdout.strip()

        def it_takes_a_peer_to_the_cluster() -> None:
            assert _destination("/casty") == "tcp:127.0.0.1:25520"

        def it_takes_anybody_else_to_sshd() -> None:
            assert _destination("/") == "tcp:127.0.0.1:22", "the daemon's way in"
            assert _destination("/anything") == "tcp:127.0.0.1:22"

        def it_is_the_route_the_bridge_runs() -> None:
            assert NODE_COMMAND.endswith(f"sh-c:{shlex.quote(GATEWAY_ROUTE)}")
            assert PEER_URL.format(host="aaaa.salad.cloud") == "wss://aaaa.salad.cloud/casty", "the path the route sends to the cluster"

    async def it_says_when_salads_ssh_server_never_answers(monkeypatch: pytest.MonkeyPatch) -> None:
        """On some nodes the relay's port takes the connection and never sends its banner, for as long as the node lives."""
        monkeypatch.setattr("skyward.providers.salad.RELAY_CONNECT_SECONDS", 0.2)

        async def mute(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.read()

        server = await asyncio.start_server(mute, "127.0.0.1", 0)
        try:
            port = server.sockets[0].getsockname()[1]
            failure = await _relay_failure(_Relay("127.0.0.1", port, "SHA256:any"), relay_key)
        finally:
            server.close()

        assert failure == "salad's ssh server did not answer within 0.2s"

    def describe_the_way_taken() -> None:
        async def _after(delay: float, failure: str | None) -> str | None:
            await asyncio.sleep(delay)
            return failure

        async def _via_relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            pass

        async def _via_gateway(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            pass

        def _ways(relay: tuple[float, str | None], gateway: tuple[float, str | None]) -> list[_Way]:
            return [_Way("ssh r", partial(_after, *relay), _via_relay), _Way("gateway g", partial(_after, *gateway), _via_gateway)]

        async def it_is_the_relay_when_both_answer_even_if_the_gateway_answers_first() -> None:
            assert await _first_answering(_ways(relay=(0.1, None), gateway=(0, None))) is _via_relay

        async def it_is_the_gateway_once_the_relay_has_failed() -> None:
            assert await _first_answering(_ways(relay=(0.05, "no banner"), gateway=(0, None))) is _via_gateway

        async def it_is_none_with_why_each_failed() -> None:
            assert await _first_answering(_ways(relay=(0, "no banner"), gateway=(0, "HTTP 503"))) == "ssh r: no banner; gateway g: HTTP 503"

        async def it_is_none_where_salad_has_published_no_way_in() -> None:
            assert await _first_answering([]) == "salad has published no way in yet"

    async def _registered(tmp_path: Path, credentials: Mapping[str, str], config: Mapping[str, str]) -> None:
        await connect(tmp_path / "skyward.sqlite")
        await ProviderStore().create(
            ProviderCreate(
                name="salad",
                kind="salad",
                credentials={"api_key": "not-a-key", **credentials},
                config={"organization": "org", "project": "proj", **config},
            )
        )

    @pytest.mark.parametrize("config", [{}, {"transport": "ssh"}, {"transport": "any"}], ids=["default", "ssh", "any"])
    async def it_is_not_registered_without_the_portal_key(tmp_path: Path, config: dict[str, str]) -> None:
        with pytest.raises(CapabilityMismatchError, match="needs the ssh_key"):
            await _registered(tmp_path, {}, config)

    async def it_is_not_registered_with_a_key_it_cannot_read(tmp_path: Path) -> None:
        with pytest.raises(CapabilityMismatchError, match="ssh_key cannot be read"):
            await _registered(tmp_path, {"ssh_key": "not a key"}, {})

    @pytest.mark.parametrize("credentials", [{}, {"ssh_key": "not a key"}], ids=["no key", "a key it never reads"])
    async def it_is_registered_for_the_gateway_whatever_the_key(tmp_path: Path, credentials: dict[str, str]) -> None:
        await _registered(tmp_path, credentials, {"transport": "gateway"})
