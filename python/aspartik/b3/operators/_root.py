from dataclasses import dataclass, field
from math import log

from aspartik.phylo.parameters import DatedTree, Parameter

from ...rng import RNG
from .. import Operator, Proposal, TunableOperator


@dataclass(slots=True)
class RootSlide(Operator, TunableOperator):
    """
    Scales the distance from root to it's closest child.

    This is a specialized operator for moves for which BEAST uses
    `ScaleOperator` applied to `tree.rootHeight`.
    """

    tree: DatedTree
    """The tree to edit."""
    rng: RNG
    weight: float = 1

    _factor: float = field(init=False, default=0.75)

    def propose(self) -> Proposal:
        tree = self.tree
        rng = self.rng
        root = tree.root

        low, high = self._factor, 1 / self._factor
        scale = rng.random_float(low, high)

        old_height = tree.height_of(root)

        left, right = tree.children_of(root)
        max_height = max(tree.height_of(left), tree.height_of(right))

        new_height = (old_height - max_height) * scale + max_height

        tree.set_height(root, new_height)

        return Proposal.Hastings(-log(scale))

    def parameters(self) -> list[Parameter]:
        return [self.tree]

    def set_tuning(self, parameter: float) -> None:
        self._factor = parameter

    def get_tuning(self) -> float:
        return self._factor
