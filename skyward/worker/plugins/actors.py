"""The user's own casty actors, hosted by the compute's cluster.

The workers already form a casty cluster; this lets a user's actor types live in it. Their modules are imported by
every worker before it joins, which is the moment casty fixes the types a node hosts, and the code that talks to them
runs on the worker's event loop through :func:`skyward.actors`. The modules reach the node like any other code of the
user's: in ``Image(includes=...)`` or an installed package.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from skyward.worker.plugins.plugin import Plugin


class Actors(Plugin, frozen=True):
    """Host the actor types the given modules define.

    Attributes
    ----------
    modules : tuple[str, ...]
        Dotted module names, imported on every node before the worker joins the cluster.
    """

    kind: ClassVar[str] = "actors"

    modules: tuple[str, ...] = ()

    def actors(self) -> Sequence[str]:
        return self.modules
