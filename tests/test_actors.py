"""The user's own casty actors, in the compute's cluster.

The module that defines them is shipped like any local code and named in ``sky.plugins.Actors``, which is what has
every worker import it before joining: casty hosts only the types a node started with. A task then reaches them
through ``sky.actors``, on the worker's event loop, with refs that go to any node.
"""

import sys
from pathlib import Path

import casty
import cloudpickle
import pytest

import skyward as sky
from skyward.worker.api import NotOnANodeError
from tests.conftest import PYTHON, Build

pytestmark = [pytest.mark.compute, pytest.mark.xdist_group("actors")]

cloudpickle.register_pickle_by_value(sys.modules[__name__])

GREETER = '''
import os
from dataclasses import dataclass
from typing import assert_never

import casty


@dataclass(frozen=True, slots=True)
class Where(casty.Askable[str]):
    pass


@casty.actor(pinned=True)
async def greeter(ctx: casty.Context[None, Where]) -> None:
    async for message in ctx.inbox:
        match message:
            case Where(reply_to=reply_to):
                reply_to.tell(os.environ["SKYWARD_NODE"])
            case _:
                assert_never(message)
'''


@sky.function
def greetings() -> tuple[str, ...]:
    """What every member's own greeter says, asked from one node."""
    import casty
    import greeter

    async def ask(system: casty.ActorSystem) -> tuple[str, ...]:
        members = [member for member in system.members if member.status == "alive"]
        return tuple(sorted([await system.ref(greeter.greeter, "hello", at=member).ask(greeter.Where()) for member in members]))

    return sky.actors(ask)


@sky.function
def node() -> str:
    import os

    return os.environ["SKYWARD_NODE"]


@pytest.fixture
def greeter_module(tmp_path: Path) -> Path:
    path = tmp_path / "greeter.py"
    path.write_text(GREETER)
    return path


def describe_actors_a_user_wrote() -> None:
    def they_live_on_every_node_and_answer_from_any(compute: Build, greeter_module: Path) -> None:
        image = sky.Image(python=PYTHON, skyward="local", includes=(str(greeter_module),))

        with compute(nodes=2, image=image, plugins=[sky.plugins.Actors(modules=("greeter",))]) as pool:
            nodes = tuple(sorted(node() @ pool))
            answered = greetings() >> pool

        assert answered == nodes, "each node's greeter answered with its own node, asked from just one of them"


def describe_off_a_node() -> None:
    def it_says_where_the_actors_are() -> None:
        async def members(system: casty.ActorSystem) -> int:
            return len(system.members)

        with pytest.raises(NotOnANodeError, match="worker's own process"):
            sky.actors(members)
