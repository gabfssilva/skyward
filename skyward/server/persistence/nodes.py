from __future__ import annotations

from typing import Any

import msgspec
from piccolo.columns import Column
from piccolo.querystring import QueryString

from skyward.server.persistence.store import ident, now, once, packed, unpacked
from skyward.server.persistence.tables import NodeRow
from skyward.shared.errors import NotFoundError
from skyward.shared.provider import Machine
from skyward.shared.schemas import BillingUnit, Error, Market, Node, NodeDesired, NodeState, Offer, Page

LIVE: tuple[NodeState, ...] = ("requested", "provisioning", "connecting", "bootstrapping", "ready")
"""What counts as capacity: a machine we have, or one we are already buying.

A node in flight counts. That is the whole reason the row exists before the
machine does — a loop that counted only what is running would buy another one
every time it looked, for the two minutes it takes the first to boot.
"""

TERMINAL: tuple[NodeState, ...] = ("deleted",)
"""Given back, and stamped.

Nothing else is terminal. A node that is lost, failed or draining has stopped being
capacity but has not stopped costing anything — somebody still owes the provider a
terminate, and the row stays alive until it has been sent.
"""


class NodeStore:
    async def list(self, compute: str, include_terminal: bool, generation: int | None) -> Page[Node]:
        query = NodeRow.objects().where(NodeRow.compute_id == compute)

        if not include_terminal:
            query = query.where(NodeRow.state.not_in(list(TERMINAL)))
        if generation is not None:
            query = query.where(NodeRow.generation == generation)

        rows = await query.order_by(NodeRow.rank)
        return Page(items=tuple([await _to_node(row) for row in rows]))

    async def get(self, compute: str, node_id: str) -> Node:
        return await _to_node(await self._row(compute, node_id))

    async def drain(self, compute: str, node_id: str, idempotency_key: str) -> Node:
        """Ask for a node to go away. Do not make it go away.

        Same shape as deleting a compute: this writes ``draining``, and the node
        leaves once whatever is running on it has finished. Nothing here talks to a
        provider.
        """

        async def mark() -> str:
            row = await self._row(compute, node_id)
            await NodeRow.update({
                NodeRow.desired: "deleted",
                NodeRow.state: "draining",
                NodeRow.revision: NodeRow.revision + 1,
            }).where(NodeRow.id == row.id).run()
            return row.id

        _, _ = await once(f"node.drain:{compute}", idempotency_key, None, mark)
        return await self.get(compute, node_id)

    async def request(self, compute: str, generation: int) -> Node:
        """Write down that we want one more machine, before asking for it.

        The rank is the lowest free index among the nodes that are alive, so a
        compute that lost node 1 and replaced it gets its rank 1 back rather than
        growing a hole. Ranks are dense because the workers are handed the peer list
        and their own index into it, and an index into a list with a hole in it
        points at the wrong machine.
        """
        taken = {node.rank for node in await self.of(compute) if node.state in LIVE}
        rank = next(candidate for candidate in range(len(taken) + 1) if candidate not in taken)

        row = NodeRow(
            id=ident("nod"),
            compute_id=compute,
            machine_id=None,
            generation=generation,
            rank=rank,
            state="requested",
            created_at=now(),
        )
        await row.save().run()
        return await self.get(compute, row.id)

    async def adopt(self, compute: str, generation: int) -> None:
        """The machines that are up belong to this definition now, whichever one bought them."""
        await NodeRow.update({NodeRow.generation: generation, NodeRow.revision: NodeRow.revision + 1}).where(
            (NodeRow.compute_id == compute) & NodeRow.state.is_in(list(LIVE)) & (NodeRow.generation < generation),
        ).run()

    async def launched(self, node_id: str, machine: Machine, offer: Offer | None = None, market: Market | None = None, *, adopted: bool = False) -> None:
        """The provider answered with an id. Now the row can point at something.

        The first sighting starts the meter, even if the node is already leaving.
        A listing can beat the launch reply to it. Only the reply knows the market
        that sold, so it corrects the price without resetting the clock, address or
        state the node has reached meanwhile. A price the machine itself carries is
        the one it was sold at, and wins over the offer's quote.
        """
        quoted = (offer.spot_price if market == "spot" else offer.on_demand_price) if offer else None
        terms: dict[Column | str, object] = {
            NodeRow.market: market,
            NodeRow.price_per_hour: quoted if machine.price_per_hour is None else machine.price_per_hour,
            NodeRow.billing_unit: offer.billing_unit if offer else None,
            NodeRow.accelerator: offer.accelerator if offer else None,
        }
        row = (NodeRow.id == node_id) & (NodeRow.state != "deleted")
        first = await NodeRow.update({
            **await _machine(machine),
            **terms,
            NodeRow.launched_at: now(),
            NodeRow.state: QueryString("CASE WHEN state = 'requested' THEN 'provisioning' ELSE state END"),
        }).where(row & NodeRow.machine_id.is_null()).returning(NodeRow.id).run()
        if not first and not adopted:
            await NodeRow.update({**terms, NodeRow.revision: NodeRow.revision + 1}).where(row & (NodeRow.machine_id == machine.id)).run()

    async def reachable(self, node_id: str, machine: Machine) -> None:
        """The machine has an address. Somebody can now try to log into it."""
        await NodeRow.update({**await _machine(machine), NodeRow.state: "connecting"}).where(
            (NodeRow.id == node_id) & NodeRow.state.is_in(list(LIVE)),
        ).run()

    async def seen(self, node_id: str, machine: Machine) -> None:
        """What the provider last said about a machine still short of an address, kept for whoever reads the node later."""
        await NodeRow.update({NodeRow.provider_binding: await packed(machine), NodeRow.revision: NodeRow.revision + 1}).where(NodeRow.id == node_id).run()

    async def of(self, compute: str) -> tuple[Node, ...]:
        rows = await NodeRow.objects().where(NodeRow.compute_id == compute).order_by(NodeRow.rank)
        return tuple([await _to_node(row) for row in rows])

    async def observe(self, node_id: str, state: NodeState, error: Error | None = None, image: str | None = None) -> None:
        """What the node's own lifecycle reported. Written by nobody else.

        A transition that carries no error leaves the last one where it is. The
        reason a node was given up on is written once, by the transition that gave
        up on it, and everything that follows — ``deleting``, then ``deleted`` — is
        bookkeeping that knows nothing about why. Nulling the field on those would
        erase the only answer to why the machine was replaced, two ticks after it
        was written. A node that reports itself ``ready`` is the one thing that
        makes an old error stale, so that is where it is dropped.

        The image digest is written only on ``ready``, and only when the node says which
        image it built. An adoption that does not know — a daemon that restarted onto a
        running worker — leaves the last digest standing, so the drift check still
        compares against what the machine actually last built.
        """
        row = await NodeRow.objects().where(NodeRow.id == node_id).first()
        if row is None:
            raise NotFoundError(f"no such node: {node_id}")

        changes: dict[Column | str, Any] = {
            NodeRow.state: state,
            NodeRow.revision: NodeRow.revision + 1,
        }
        if error:
            changes[NodeRow.last_error] = await packed(error)
        elif state == "ready":
            changes[NodeRow.last_error] = None
            if image is not None:
                changes[NodeRow.image] = image

        if state in TERMINAL and row.terminated_at is None:
            changes[NodeRow.terminated_at] = now()

        await NodeRow.update(changes).where(NodeRow.id == node_id).run()

    async def _row(self, compute: str, node_id: str) -> NodeRow:
        row = await NodeRow.objects().where(
            (NodeRow.compute_id == compute) & (NodeRow.id == node_id),
        ).first()
        if row is None:
            raise NotFoundError(f"no such node: {node_id}")
        return row


async def _machine(machine: Machine) -> dict[Column | str, object]:
    """Keep the provider's whole answer, including whatever it takes to log in."""
    return {
        NodeRow.machine_id: machine.id,
        NodeRow.address: machine.private_host or machine.host,
        NodeRow.provider_binding: await packed(machine),
        NodeRow.revision: NodeRow.revision + 1,
    }


async def _to_node(row: NodeRow) -> Node:
    return Node(
        id=row.id,
        compute_id=row.compute_id,
        generation=row.generation,
        rank=row.rank,
        revision=row.revision,
        desired=msgspec.convert(row.desired, NodeDesired),
        state=msgspec.convert(row.state, NodeState),
        provider_binding=await unpacked(row.provider_binding, dict[str, Any]),
        machine=row.machine_id or None,
        created_at=row.created_at,
        address=row.address,
        accelerator=row.accelerator,
        price_per_hour=row.price_per_hour,
        market=msgspec.convert(row.market, Market) if row.market else None,
        billing_unit=msgspec.convert(row.billing_unit, BillingUnit) if row.billing_unit else None,
        launched_at=row.launched_at,
        last_error=await unpacked(row.last_error, Error) if row.last_error else None,
        terminated_at=row.terminated_at,
        image=row.image,
    )
