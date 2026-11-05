"""Which offers a compute may buy: the spec names an account, and only that account's shelf is read."""

from typing import Any

import msgspec
import pytest

from skyward.server.application import market
from skyward.server.application.mock import OFFER
from skyward.shared.schemas import ComputeSpec, Image, NodeBounds, Offer, Page, ProviderRef, Spec, Worker

pytestmark = pytest.mark.local


class Shelf:
    """An offer cache that remembers what it was asked for."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []

    async def list(self, **query: Any) -> Page[Any]:
        self.asked.append(query)
        return Page(items=(OFFER,))


def describe_ranking_the_offers_for_a_spec() -> None:
    async def it_reads_the_shelf_of_the_account_the_spec_names() -> None:
        shelf = Shelf()
        spec = ComputeSpec(
            specs=(Spec(provider=ProviderRef(kind=OFFER.kind, name="production"), accelerator=OFFER.accelerator, accelerator_count=OFFER.accelerator_count),),
            nodes=NodeBounds(initial=1),
            image=Image(python="3.13"),
            worker=Worker(concurrency=1, executor="thread"),
        )

        ranked = await market.rank(spec, shelf)  # type: ignore[arg-type]

        assert [offer.id for offer in ranked] == [OFFER.id]
        assert [(asked["provider"], asked["kind"]) for asked in shelf.asked] == [("production", OFFER.kind)]



class Sizes:
    """An offer cache holding exactly these offers, whatever it is asked for."""

    def __init__(self, *offers: Offer) -> None:
        self.offers = offers

    async def list(self, **query: Any) -> Page[Offer]:
        return Page(items=self.offers)


def asking(vram: float | None, accelerator: str = "rtx-5060ti") -> ComputeSpec:
    """A compute of one machine with one ``accelerator`` carrying at least ``vram`` GB."""
    return ComputeSpec(
        specs=(Spec(provider=ProviderRef(kind=OFFER.kind, name="production"), accelerator=accelerator, accelerator_count=1, vram=vram),),
        nodes=NodeBounds(initial=1),
        image=Image(python="3.13"),
        worker=Worker(concurrency=1, executor="thread"),
    )


def describe_a_vram_floor() -> None:
    """One name sold in two sizes: Salad lists an RTX 5060 Ti of 8 GB and one of 16 GB, and the smaller is the cheaper."""

    small = msgspec.structs.replace(
        OFFER, id="small", accelerator="RTX 5060 Ti (8 GB)", accelerator_count=1, vram=None, spot_price=0.13, on_demand_price=0.13
    )
    large = msgspec.structs.replace(
        OFFER, id="large", accelerator="RTX 5060 Ti (16 GB)", accelerator_count=1, vram=None, spot_price=0.155, on_demand_price=0.155
    )

    def the_offers_carry_the_size_their_names_say() -> None:
        assert [(offer.accelerator, offer.vram) for offer in (small, large)] == [("rtx-5060ti", 8.0), ("rtx-5060ti", 16.0)]

    async def without_one_the_cheapest_size_is_bought_as_before() -> None:
        assert [offer.id for offer in await market.rank(asking(None), Sizes(small, large))] == ["small", "large"]  # type: ignore[arg-type]

    async def a_size_below_it_is_not_bought() -> None:
        assert [offer.id for offer in await market.rank(asking(16), Sizes(small, large))] == ["large"]  # type: ignore[arg-type]

    async def a_size_above_it_is() -> None:
        assert [offer.id for offer in await market.rank(asking(12), Sizes(small, large))] == ["large"]  # type: ignore[arg-type]

    async def an_offer_that_does_not_report_its_vram_does_not_clear_it() -> None:
        unknown = msgspec.structs.replace(OFFER, id="unknown", accelerator="Nimbus X1", accelerator_count=1, vram=None)

        assert unknown.vram is None
        assert [offer.id for offer in await market.rank(asking(None, "nimbusx1"), Sizes(unknown))] == ["unknown"]  # type: ignore[arg-type]
        assert await market.rank(asking(16, "nimbusx1"), Sizes(unknown)) == ()  # type: ignore[arg-type]
