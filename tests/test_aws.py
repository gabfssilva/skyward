"""How the AWS adapter buys: many launches, one fleet, one zone.

EC2 throttles ``RunInstances`` by the call, and a pool opens by asking for every
machine at once. The adapter gathers the launches that arrive within a window into
a single fleet, and the zone is whatever the compute's machines already live in —
or, with none alive, whatever that fleet picks.
"""

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import msgspec
import pytest
from botocore.exceptions import ClientError

from skyward.providers.aws import COMPUTE_TAG, AWSProvider
from skyward.server.application.machines import Machines
from skyward.server.application.runtimes import keypair
from skyward.server.persistence.computes import ComputeStore, Infrastructure
from skyward.server.persistence.db import connect
from skyward.server.persistence.events import EventStore
from skyward.server.persistence.functions import BlobStore
from skyward.server.persistence.nodes import NodeStore
from skyward.shared.errors import CapabilityMismatchError
from skyward.shared.providers import AWS
from skyward.shared.schemas import ComputeCreate, ComputeSpec, Image, Market, Node, NodeBounds, Offer, Page, ProviderRef, Spec, Worker

pytestmark = pytest.mark.local

SUBNETS = {"us-east-1a": "subnet-a", "us-east-1b": "subnet-b"}
BINDING: Mapping[str, Any] = {
    "compute_id": "cmp_1",
    "region": "us-east-1",
    "instance_type": "c6gd.2xlarge",
    "image": "ami-1",
    "key_name": "skyward-cmp_1",
    "security_group_id": "sg-1",
    "subnets": SUBNETS,
    "user": "ubuntu",
    "disk_gb": 100,
    "instance_profile_arn": None,
    "allocation_strategy": None,
}


class Pages:
    def __init__(self, page: dict[str, Any]) -> None:
        self._page = page

    def paginate(self, InstanceTypes: tuple[str, ...] = (), **_: object) -> AsyncIterator[dict[str, Any]]:  # noqa: N803
        async def pages() -> AsyncIterator[dict[str, Any]]:
            match self._page:
                case {"SpotPriceHistory": quotes}:
                    yield {"SpotPriceHistory": [quote for quote in quotes if quote["InstanceType"] in InstanceTypes]}
                case page:
                    yield page

        return pages()


class EC2:
    """An EC2 that sells up to ``stock`` machines per fleet, in the first subnet it is offered."""

    def __init__(self, stock: int = 100) -> None:
        self.stock = stock
        self.fleets: list[dict[str, Any]] = []
        self.instances: list[dict[str, Any]] = []
        self.selling = asyncio.Event()
        self.selling.set()
        self.lagging = False

    async def create_launch_template(self, **_: object) -> dict[str, Any]:
        return {"LaunchTemplate": {"LaunchTemplateId": "lt-1"}}

    async def delete_launch_template(self, **_: object) -> None:
        return None

    async def create_fleet(self, **request: Any) -> dict[str, Any]:
        self.fleets.append(request)
        await self.selling.wait()
        wanted = request["TargetCapacitySpecification"]["TotalTargetCapacity"]
        subnet = request["LaunchTemplateConfigs"][0]["Overrides"][0]["SubnetId"]
        zone = next(zone for zone, candidate in SUBNETS.items() if candidate == subnet)
        sold = [f"i-{len(self.instances) + index}" for index in range(min(wanted, self.stock))]
        self.instances.extend(
            {
                "InstanceId": instance,
                "State": {"Name": "pending"},
                "Placement": {"AvailabilityZone": zone},
                "Tags": [{"Key": COMPUTE_TAG, "Value": "cmp_1"}],
            }
            for instance in sold
        )
        errors = [] if len(sold) == wanted else [{"ErrorCode": "InsufficientInstanceCapacity", "ErrorMessage": "none left"}]
        return {"Instances": [{"InstanceIds": sold, "LaunchTemplateAndOverrides": {"Overrides": {"SubnetId": subnet}}}], "Errors": errors}

    async def create_tags(self, Resources: list[str], Tags: list[dict[str, str]]) -> None:  # noqa: N803
        for instance in self.instances:
            if instance["InstanceId"] in Resources:
                instance["Tags"] = [*instance["Tags"], *Tags]

    def get_paginator(self, operation: str) -> Pages:
        match operation:
            case "describe_spot_price_history":
                return Pages({"SpotPriceHistory": self.quotes()})
            case _:
                return Pages({"Reservations": [{"Instances": [] if self.lagging else list(self.instances)}]})

    def quotes(self) -> list[dict[str, str]]:
        return []


class Zoned(EC2):
    """An EC2 with a spot price per instance type and zone, and its spare capacity in the dearest one, which sells where ``MaxPrice`` lets it."""

    def __init__(self, prices: Mapping[str, Mapping[str, float]]) -> None:
        super().__init__()
        self.prices = {(instance, SUBNETS[zone]): price for instance, zones in prices.items() for zone, price in zones.items()}

    def _price(self, pool: Mapping[str, str]) -> float:
        return self.prices[pool["InstanceType"], pool["SubnetId"]]

    async def create_fleet(self, **request: Any) -> dict[str, Any]:
        config = request["LaunchTemplateConfigs"][0]
        spot = request["TargetCapacitySpecification"]["DefaultTargetCapacityType"] == "spot"
        pools = [pool for pool in config["Overrides"] if not spot or self._price(pool) <= float(pool.get("MaxPrice", "inf"))]
        if not pools:
            self.fleets.append(request)
            return {"Instances": [], "Errors": [{"ErrorCode": "SpotMaxPriceTooLow", "ErrorMessage": "the spot price is above the maximum"}]}
        chosen = max(pools, key=self._price)
        return await super().create_fleet(**{**request, "LaunchTemplateConfigs": [{**config, "Overrides": [chosen]}]})

    def quotes(self) -> list[dict[str, str]]:
        zones = {subnet: zone for zone, subnet in SUBNETS.items()}
        return [
            {"InstanceType": instance, "AvailabilityZone": zones[subnet], "SpotPrice": str(price)}
            for (instance, subnet), price in self.prices.items()
        ]

    @property
    def zones(self) -> list[str]:
        """Where each machine sold so far is."""
        return [instance["Placement"]["AvailabilityZone"] for instance in self.instances]


class Spreading(Zoned):
    """One machine in each zone it is offered."""

    async def create_fleet(self, **request: Any) -> dict[str, Any]:
        config = request["LaunchTemplateConfigs"][0]
        alone = {**request, "TargetCapacitySpecification": {**request["TargetCapacitySpecification"], "TotalTargetCapacity": 1}}
        fleets = [
            await super(Spreading, self).create_fleet(**{**alone, "LaunchTemplateConfigs": [{**config, "Overrides": [pool]}]})
            for pool in config["Overrides"]
        ]
        return {"Instances": [sold for fleet in fleets for sold in fleet["Instances"]], "Errors": []}


class Throttled(Pages):
    def paginate(self, InstanceTypes: tuple[str, ...] = (), **_: object) -> AsyncIterator[dict[str, Any]]:  # noqa: N803
        async def pages() -> AsyncIterator[dict[str, Any]]:
            raise ClientError({"Error": {"Code": "RequestLimitExceeded", "Message": "slow down"}}, "DescribeSpotPriceHistory")
            yield {}

        return pages()


class Unquoted(Zoned):
    """Sells, and will not say at what price."""

    def get_paginator(self, operation: str) -> Pages:
        return Throttled({}) if operation == "describe_spot_price_history" else super().get_paginator(operation)


def adapter(ec2: EC2) -> AWSProvider:
    provider = AWSProvider("prv_1", "aws", "AKIA", "s3cret", AWS(launch_window=0.05))

    @asynccontextmanager
    async def client(_: str) -> AsyncIterator[EC2]:
        yield ec2

    provider._ec2 = client  # type: ignore[method-assign]
    return provider


def describe_launching_on_aws() -> None:
    async def it_buys_the_launches_of_one_window_as_one_fleet() -> None:
        ec2 = EC2()
        aws = adapter(ec2)

        machines = await asyncio.gather(*(aws.launch(BINDING, "spot", f"nod_{index}") for index in range(8)))

        assert len(ec2.fleets) == 1
        assert ec2.fleets[0]["TargetCapacitySpecification"]["SpotTargetCapacity"] == 8
        assert len({machine.id for machine in machines}) == 8
        assert [machine.node for machine in machines] == [f"nod_{index}" for index in range(8)]

    async def it_claims_each_machine_for_the_node_it_was_bought_for() -> None:
        ec2 = EC2()
        aws = adapter(ec2)

        bought = await asyncio.gather(*(aws.launch(BINDING, "spot", f"nod_{index}") for index in range(3)))
        observed = await aws.machines(BINDING)

        assert {machine.id: machine.node for machine in bought} == {machine.id: machine.node for machine in observed.values()}

    async def it_lets_the_first_fleet_pick_the_zone_and_the_rest_follow_it() -> None:
        ec2 = EC2()
        aws = adapter(ec2)

        await aws.launch(BINDING, "spot", "nod_0")
        ec2.instances[0]["Placement"]["AvailabilityZone"] = "us-east-1b"
        await aws.launch(BINDING, "spot", "nod_1")

        offered = [[override["SubnetId"] for override in fleet["LaunchTemplateConfigs"][0]["Overrides"]] for fleet in ec2.fleets]
        assert offered == [["subnet-a", "subnet-b"], ["subnet-b"]]

    async def it_follows_the_zone_it_just_bought_in_while_ec2_does_not_list_the_machine_yet() -> None:
        ec2 = EC2()
        ec2.lagging = True
        aws = adapter(ec2)

        await aws.launch(BINDING, "spot", "nod_0")
        await aws.launch(BINDING, "spot", "nod_1")

        offered = [[override["SubnetId"] for override in fleet["LaunchTemplateConfigs"][0]["Overrides"]] for fleet in ec2.fleets]
        assert offered == [["subnet-a", "subnet-b"], ["subnet-a"]]

    async def it_offers_a_multi_subnet_compute_every_subnet_whatever_is_alive() -> None:
        ec2 = EC2()
        aws = adapter(ec2)
        spread = {**BINDING, "multi_subnet": True}

        await aws.launch(spread, "spot", "nod_0")
        await aws.launch(spread, "spot", "nod_1")

        offered = [[override["SubnetId"] for override in fleet["LaunchTemplateConfigs"][0]["Overrides"]] for fleet in ec2.fleets]
        assert offered == [["subnet-a", "subnet-b"], ["subnet-a", "subnet-b"]]
        assert not ec2.fleets[1]["SpotOptions"]["SingleAvailabilityZone"]

    async def it_refuses_the_launches_a_short_fleet_did_not_cover() -> None:
        ec2 = EC2(stock=2)
        aws = adapter(ec2)

        outcomes = await asyncio.gather(*(aws.launch(BINDING, "spot", f"nod_{index}") for index in range(3)), return_exceptions=True)

        assert [type(outcome).__name__ for outcome in outcomes] == ["Machine", "Machine", "CapabilityMismatchError"]
        assert isinstance(outcomes[2], CapabilityMismatchError) and "InsufficientInstanceCapacity" in str(outcomes[2])

    async def it_keeps_each_market_in_a_fleet_of_its_own() -> None:
        ec2 = EC2()
        aws = adapter(ec2)

        await asyncio.gather(aws.launch(BINDING, "spot", "nod_0"), aws.launch(BINDING, "on_demand", "nod_1"))

        assert [fleet["TargetCapacitySpecification"]["DefaultTargetCapacityType"] for fleet in ec2.fleets] == ["spot", "on-demand"]

    async def it_does_not_report_a_machine_it_is_still_claiming() -> None:
        ec2 = EC2()
        ec2.selling.clear()
        aws = adapter(ec2)

        buying = asyncio.create_task(aws.launch(BINDING, "spot", "nod_0"))
        while not ec2.fleets:
            await asyncio.sleep(0.01)
        observing = asyncio.create_task(aws.machines(BINDING))
        await asyncio.sleep(0.05)
        assert not observing.done(), "a machine seen before its claim is on it is a stray, and strays are terminated"

        ec2.selling.set()
        machine = await buying
        assert {found.node for found in (await observing).values()} == {machine.node}


    async def it_buys_what_two_offers_of_one_compute_ask_for_as_two_fleets() -> None:
        ec2 = EC2()
        aws = adapter(ec2)
        moved = {**BINDING, "instance_type": "c6g.2xlarge"}

        await asyncio.gather(aws.launch(BINDING, "spot", "nod_0"), aws.launch(moved, "spot", "nod_1"))

        bought = [fleet["LaunchTemplateConfigs"][0]["Overrides"][0]["InstanceType"] for fleet in ec2.fleets]
        assert bought == ["c6gd.2xlarge", "c6g.2xlarge"]


M5A = Offer(
    id="aws-us-east-1-m5a.2xlarge",
    provider_id="prv_1",
    provider_name="aws",
    kind="aws",
    instance_type="m5a.2xlarge",
    accelerator=None,
    accelerator_count=0,
    cpus=8,
    memory_gb=32.0,
    region="us-east-1",
    spot_price=0.1265,
    on_demand_price=0.344,
    fetched_at=datetime.now(UTC),
    expires_at=datetime.now(UTC) + timedelta(hours=1),
    specific={},
)
"""What the catalogue says of the region: the spot price of its cheapest zone."""


M6A = msgspec.structs.replace(M5A, id="aws-us-east-1-m6a.2xlarge", instance_type="m6a.2xlarge", spot_price=0.135)


class Shelf:
    def __init__(self, *offers: Offer) -> None:
        self._offers = offers

    async def list(self, **_: object) -> Page[Offer]:
        return Page(items=self._offers)


class Accounts:
    def __init__(self, aws: AWSProvider) -> None:
        self._aws = aws

    async def adapter(self, _: str) -> AWSProvider:
        return self._aws


async def _buying(tmp_path: Path, ec2: EC2, ceiling: float | None, machines: int = 1, offers: tuple[Offer, ...] = (M5A,)) -> list[Node]:
    """Buy ``machines`` one after another for a compute already bound to :data:`M5A`, and return the node of each."""
    await connect(tmp_path / "skyward.sqlite")
    events, nodes = EventStore(), NodeStore()
    computes = ComputeStore(events, nodes)
    aws = adapter(ec2)

    async def bound(compute_id: str, spec: ComputeSpec, offer: Offer, market: Market, public_key: str) -> Mapping[str, Any]:
        return {**BINDING, "instance_type": offer.instance_type, "multi_subnet": True, "heterogeneous_instances": True}

    async def released(binding: Mapping[str, Any]) -> None:
        return None

    aws.initialize = bound  # type: ignore[method-assign]
    aws.release = released  # type: ignore[method-assign]
    buyer = Machines(computes, nodes, Accounts(aws), Shelf(*offers), BlobStore(), events)  # type: ignore[arg-type]
    spec = ComputeSpec(
        specs=(Spec(provider=ProviderRef(kind="aws", name="aws"), cpus=8, max_hourly_cost=ceiling),),
        nodes=NodeBounds(initial=machines),
        image=Image(python="3.13"),
        worker=Worker(concurrency=1, executor="thread"),
    )
    compute, _ = await computes.create(ComputeCreate(spec=spec), idempotency_key="given")
    binding = await bound(compute.id, spec, M5A, "spot", "")
    await computes.bind(
        compute.id,
        Infrastructure(provider_id="prv_1", offer_id=M5A.id, offer=M5A, binding=binding, private_key=keypair()[0], markets=("spot", "on_demand")),
    )
    bought: list[Node] = []
    for _ in range(machines):
        node = await nodes.request(compute.id, compute.generation)
        await buyer.create(compute.id, node.id)
        bought.append(await nodes.get(compute.id, node.id))
    return bought


def describe_a_ceiling_on_the_hourly_price() -> None:
    async def it_keeps_the_fleet_out_of_a_zone_above_it(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.1265, "us-east-1b": 0.1632}})

        await _buying(tmp_path, ec2, 0.14)

        assert ec2.zones == ["us-east-1a"]

    async def it_holds_for_the_machines_bought_after_the_first(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.1265, "us-east-1b": 0.1632}})

        await _buying(tmp_path, ec2, 0.14, machines=3)

        assert ec2.zones == ["us-east-1a"] * 3

    async def it_buys_nothing_when_every_zone_and_the_on_demand_price_are_above_it(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.15, "us-east-1b": 0.1632}})

        with pytest.raises(ExceptionGroup) as refused:
            await _buying(tmp_path, ec2, 0.14)

        assert ["SpotMaxPriceTooLow" in str(failure) for failure in refused.value.exceptions] == [True]
        assert ec2.instances == []

    async def it_leaves_on_demand_as_the_fallback_when_that_is_within_it(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.45, "us-east-1b": 0.5}})

        assert [node.market for node in await _buying(tmp_path, ec2, 0.4)] == ["on_demand"]

    async def it_holds_for_the_instance_the_compute_moves_to_when_its_own_is_above_it(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.15, "us-east-1b": 0.1632}, M6A.instance_type: {"us-east-1a": 0.135, "us-east-1b": 0.17}})

        await _buying(tmp_path, ec2, 0.14, machines=2, offers=(M5A, M6A))

        asked = [fleet["LaunchTemplateConfigs"][0]["Overrides"][0]["InstanceType"] for fleet in ec2.fleets]
        assert asked == [M5A.instance_type, M6A.instance_type, M6A.instance_type]
        assert ec2.zones == ["us-east-1a"] * 2

    async def without_one_the_fleet_goes_where_the_capacity_is(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.1265, "us-east-1b": 0.1632}})

        await _buying(tmp_path, ec2, None)

        assert ec2.zones == ["us-east-1b"]


def describe_the_price_a_machine_is_recorded_at() -> None:
    async def it_is_the_one_of_the_zone_that_sold_it(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.1265, "us-east-1b": 0.1632}, M6A.instance_type: {"us-east-1b": 0.9}})

        [node] = await _buying(tmp_path, ec2, None)

        assert (node.market, node.price_per_hour) == ("spot", 0.1632)

    async def it_is_the_rate_card_for_one_bought_on_demand(tmp_path: Path) -> None:
        ec2 = Zoned({M5A.instance_type: {"us-east-1a": 0.45, "us-east-1b": 0.5}})

        [node] = await _buying(tmp_path, ec2, 0.4)

        assert (node.market, node.price_per_hour) == ("on_demand", M5A.on_demand_price)

    async def it_is_each_machines_own_when_one_fleet_spreads_over_zones() -> None:
        ec2 = Spreading({"c6gd.2xlarge": {"us-east-1a": 0.1, "us-east-1b": 0.2}})
        aws = adapter(ec2)
        spread = {**BINDING, "multi_subnet": True}

        bought = await asyncio.gather(aws.launch(spread, "spot", "nod_0"), aws.launch(spread, "spot", "nod_1"))

        assert [machine.price_per_hour for machine in bought] == [0.1, 0.2]

    async def it_is_read_back_off_a_machine_whose_launch_reply_was_lost() -> None:
        ec2 = Zoned({"c6gd.2xlarge": {"us-east-1a": 0.1, "us-east-1b": 0.2}})
        await adapter(ec2).launch(BINDING, "spot", "nod_0")

        observed = await adapter(ec2).machines(BINDING)

        assert [machine.price_per_hour for machine in observed.values()] == [0.2]

    async def it_is_the_offers_when_aws_does_not_quote_one(tmp_path: Path) -> None:
        ec2 = Unquoted({M5A.instance_type: {"us-east-1a": 0.1265, "us-east-1b": 0.1632}})

        [node] = await _buying(tmp_path, ec2, None)

        assert (node.market, node.price_per_hour) == ("spot", M5A.spot_price)
