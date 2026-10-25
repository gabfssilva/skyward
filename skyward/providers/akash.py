import asyncio
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar, Self

import httpx
import msgspec

from skyward.providers.network import tls
from skyward.shared.errors import CapabilityMismatchError
from skyward.shared.provider import Binding, Machine, claimed
from skyward.shared.providers import Akash
from skyward.shared.schemas import ComputeSpec, Market, Offer

BASE_URL = "https://console-api.akash.network"
DEFAULT_IMAGE = "ubuntu:24.04"

# The Akash GPU catalog carries no CPU/memory/storage per offer — a manifest
# declares them, and providers bid on whatever is declared. The offer advertises
# wide ceilings so the market's filter never discards it for a spec that asks for
# more than a fixed nominal; the actual manifest sizing comes from the compute's
# own Spec (see initialize).
OFFER_CPU = 256
OFFER_MEMORY_GB = 1024.0
OFFER_DISK_GB = 1024

# Floors for a Spec that left the fields unset.
DEFAULT_CPU = 4
DEFAULT_MEMORY_GB = 8
DEFAULT_STORAGE_GB = 10

SSHD_COMMAND = (
    "apt-get update && apt-get install -y openssh-server && "
    "mkdir -p /run/sshd /root/.ssh && echo \"$PUBLIC_KEY\" >> /root/.ssh/authorized_keys && "
    "chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && /usr/sbin/sshd -D"
)


class AkashProvider:
    """Akash Network — a decentralized marketplace, so its catalog moves by the minute.

    One deployment is one service and one lease; a compute's nodes are independent
    deployments claimed by name (``skyward-<compute_id>-<node>``), because Akash
    has no notion of a group. The market is a reverse auction: the manifest's
    ``amount`` is a cap, providers bid under it, and the lease is billed at the
    winning bid.
    """

    kind: ClassVar[str] = "akash"
    credential_fields: ClassVar[tuple[str, ...]] = ("api_key",)
    offers_ttl: ClassVar[timedelta] = timedelta(minutes=2)

    def allows_cluster_formation(self, spec: ComputeSpec, offer: Offer) -> bool:
        return False

    def __init__(self, provider_id: str, name: str, api_key: str, config: Akash) -> None:
        self._id = provider_id
        self._name = name
        self._api_key = api_key
        self._config = config

    @classmethod
    def create(cls, provider_id: str, name: str, credentials: Mapping[str, str], config: Mapping[str, Any]) -> Self:
        settings = msgspec.convert({**credentials, **config}, Akash)
        if not settings.api_key:
            raise CapabilityMismatchError("akash requires an api_key credential", provider=name)
        return cls(provider_id, name, settings.api_key, settings)

    def _client(self, auth: bool = True) -> httpx.AsyncClient:
        headers = {} if not auth else {"x-api-key": self._api_key}
        return httpx.AsyncClient(
            verify=tls(),
            base_url=BASE_URL,
            timeout=self._config.request_timeout,
            headers=headers,
        )

    async def offers(self) -> AsyncIterator[Offer]:
        async with self._client(auth=False) as client:
            response = await client.get("/v1/gpu-prices")
            response.raise_for_status()
            models = response.json()["models"]

        now = datetime.now(UTC)
        expires_at = now + self.offers_ttl

        for model in models:
            price = (model.get("price") or {}).get("avg")
            if price is None:
                continue
            yield Offer(
                id=f"{model['vendor']}:{model['model']}:{model.get('interface') or '-'}:{_gib(model.get('ram'))}",
                provider_id=self._id,
                provider_name=self._name,
                kind=self.kind,
                instance_type=model["model"],
                accelerator=model["model"],
                accelerator_count=1,
                cpus=OFFER_CPU,
                memory_gb=OFFER_MEMORY_GB,
                disk_gb=OFFER_DISK_GB,
                vram=_gib(model.get("ram")),
                on_demand_price=float(price),
                available=model["availability"]["available"],
                fetched_at=now,
                expires_at=expires_at,
                specific={"vendor": model["vendor"], "model": model["model"], "interface": model.get("interface")},
            )

    async def initialize(self, compute_id: str, spec: ComputeSpec, offer: Offer, market: Market, public_key: str) -> Binding:
        """Nothing to create: Akash has no network or keypair to register. The public key ships in the manifest.

        The manifest's CPU/memory/storage come from the compute's own specs — the
        maximum any of them asks for, so whichever spec the market picks is met.
        """
        cpu = max((wanted.cpus or DEFAULT_CPU for wanted in spec.specs), default=DEFAULT_CPU)
        memory_gb = max((wanted.memory_gb or DEFAULT_MEMORY_GB for wanted in spec.specs), default=DEFAULT_MEMORY_GB)
        storage_gb = max((wanted.disk_gb or DEFAULT_STORAGE_GB for wanted in spec.specs), default=DEFAULT_STORAGE_GB)
        return {
            "compute_id": compute_id,
            "label": f"skyward-{compute_id}",
            "public_key": public_key,
            "image": spec.image.base or self._config.image or DEFAULT_IMAGE,
            "gpu_model": offer.specific.get("model") or offer.instance_type,
            "cpu": cpu,
            "memory_gb": memory_gb,
            "storage_gb": storage_gb,
            "max_bid_uakt": self._config.max_bid_uakt,
        }

    async def launch(self, binding: Binding, market: Market, node: str) -> Machine:
        async with self._client() as client:
            name = f"{binding['label']}-{node}"
            if (dseq := await self._find(client, name)) is None:
                dseq = await self._deploy(client, binding, name)
            try:
                bid = await self._bid(client, dseq)
            except CapabilityMismatchError:
                await client.delete(f"/v1/deployments/{dseq}")
                raise
            await self._lease(client, dseq, bid)
            return Machine(id=dseq, state="pending", node=node)

    async def machines(self, binding: Binding) -> Mapping[str, Machine]:
        prefix = f"{binding['label']}-"
        async with self._client() as client:
            deployments = await self._list(client)

        found: dict[str, Machine] = {}
        for deployment in deployments:
            node = claimed(deployment.get("name"), prefix)
            if node is None:
                continue
            dseq = deployment["dseq"] if "dseq" in deployment else deployment["deployment"]["id"]["dseq"]
            async with self._client() as client:
                response = await client.get(f"/v1/deployments/{dseq}")
                response.raise_for_status()
                status = response.json()["data"]
            if (machine := _machine(status, dseq, node)) is not None:
                found[machine.id] = machine
        return found

    async def terminate(self, binding: Binding, machine_ids: tuple[str, ...]) -> None:
        async with self._client() as client:
            await asyncio.gather(*(client.delete(f"/v1/deployments/{machine_id}") for machine_id in machine_ids))

    async def release(self, binding: Binding) -> None:
        """Nothing account-wide was created; the deployments are the machines, and terminate took them."""

    async def interruptions(self, binding: Binding, machine_ids: tuple[str, ...]) -> Mapping[str, str]:
        async with self._client() as client:
            warnings: dict[str, str] = {}
            for machine_id in machine_ids:
                try:
                    response = await client.get(f"/v1/deployments/{machine_id}")
                    response.raise_for_status()
                    status = response.json()["data"]
                except httpx.HTTPError:
                    continue
                for lease in status.get("leases") or []:
                    if reclamation := lease.get("reclamation"):
                        warnings[machine_id] = reclamation.get("reason") or "reclaimed"
            return warnings

    async def _find(self, client: httpx.AsyncClient, name: str) -> str | None:
        """A deployment this name already exists as — a launch that ran twice after a crash must not buy twice."""
        deployments = await self._list(client)
        return next(
            (d["dseq"] if "dseq" in d else d["deployment"]["id"]["dseq"] for d in deployments if d.get("name") == name),
            None,
        )

    async def _list(self, client: httpx.AsyncClient) -> list[dict[str, Any]]:
        response = await client.get("/v1/deployments")
        response.raise_for_status()
        return response.json()["data"]["deployments"]

    async def _deploy(self, client: httpx.AsyncClient, binding: Binding, name: str) -> str:
        payload = {"data": {"sdl": _sdl(binding), "name": name}}
        response = await client.post("/v1/deployments", json=payload)
        if response.status_code >= 400:
            message = response.json().get("message") or response.text
            raise CapabilityMismatchError(f"akash rejected the SDL: {message}", provider=self._name)
        return response.json()["data"]["dseq"]

    async def _bid(self, client: httpx.AsyncClient, dseq: str) -> dict[str, Any]:
        deadline = datetime.now(UTC) + timedelta(seconds=self._config.bid_poll_seconds)
        while datetime.now(UTC) < deadline:
            response = await client.get("/v1/bids", params={"dseq": dseq})
            response.raise_for_status()
            bids = [
                item["bid"]
                for item in response.json()["data"]
                if item["bid"]["state"] == "open"
            ]
            if bids:
                return min(bids, key=lambda bid: float(bid["price"]["amount"]))
            await asyncio.sleep(10)
        raise CapabilityMismatchError(f"akash got no bid for deployment {dseq}", provider=self._name)

    async def _lease(self, client: httpx.AsyncClient, dseq: str, bid: dict[str, Any]) -> None:
        lease = {
            "leases": [
                {
                    "dseq": dseq,
                    "gseq": bid["id"]["gseq"],
                    "oseq": bid["id"]["oseq"],
                    "provider": bid["id"]["provider"],
                }
            ]
        }
        for attempt in range(2):
            response = await client.post("/v1/leases", json=lease)
            if response.status_code < 400:
                return
            error = response.json()
            if error.get("code") == "manifest_not_delivered" and attempt == 0:
                await asyncio.sleep(3)
                continue
            await client.delete(f"/v1/deployments/{dseq}")
            reason = error.get("data", {}).get("reason") or error.get("message") or error.get("error")
            raise CapabilityMismatchError(f"akash lease failed: {reason}", provider=self._name)


def _gib(ram: str | None) -> float | None:
    if not ram:
        return None
    number = "".join(ch for ch in ram if ch.isdigit() or ch == ".")
    return float(number) if number else None


def _sdl(binding: Binding) -> str:
    memory = int(binding["memory_gb"])
    return (
        'version: "2.0"\n'
        "\n"
        "services:\n"
        "  worker:\n"
        f"    image: {binding['image']}\n"
        "    env:\n"
        f'      - "PUBLIC_KEY={binding["public_key"]}"\n'
        "    command:\n"
        "      - /bin/bash\n"
        "    args:\n"
        '      - "-c"\n'
        f"      - '{SSHD_COMMAND}'\n"
        "    expose:\n"
        "      - port: 22\n"
        "        as: 22\n"
        "        proto: tcp\n"
        "        to:\n"
        "          - global: true\n"
        "\n"
        "profiles:\n"
        "  compute:\n"
        "    node:\n"
        "      resources:\n"
        "        cpu:\n"
        f"          units: {binding['cpu']}\n"
        "        memory:\n"
        f"          size: {memory}Gi\n"
        "        storage:\n"
        f"          size: {binding['storage_gb']}Gi\n"
        "        gpu:\n"
        "          units: 1\n"
        "          attributes:\n"
        "            vendor:\n"
        "              nvidia:\n"
        f"                - model: {binding['gpu_model']}\n"
        "  placement:\n"
        "    akash:\n"
        "      pricing:\n"
        "        node:\n"
        "          denom: uakt\n"
        f"          amount: {binding['max_bid_uakt']}\n"
        "\n"
        "deployment:\n"
        "  worker:\n"
        "    akash:\n"
        "      profile: node\n"
        "      count: 1\n"
    )


def _machine(status: dict[str, Any], dseq: str, node: str) -> Machine | None:
    if status.get("deployment", {}).get("state") != "active":
        return None
    endpoint = _endpoint(status)
    if endpoint is None:
        return Machine(id=dseq, state="pending", node=node)
    host, port = endpoint
    return Machine(id=dseq, state="running", host=host, port=port, node=node)


def _endpoint(value: Any) -> tuple[str, int] | None:
    if isinstance(value, dict):
        if value.get("host") and value.get("externalPort"):
            return value["host"], int(value["externalPort"])
        for item in value.values():
            if (hit := _endpoint(item)) is not None:
                return hit
    elif isinstance(value, list):
        for item in value:
            if (hit := _endpoint(item)) is not None:
                return hit
    return None
