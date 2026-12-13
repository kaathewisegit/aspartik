from dataclasses import dataclass

from aspartik.phylo.parameters import DatedTree, Parameter

from ...rng import RNG
from .. import Operator, Proposal
from ._util import assert_two_internals


@dataclass(slots=True)
class NodeSlide(Operator):
    """Slides the age of a random internal node between its parent and children

    This operator is similar to BEAST2's `EpochFlexOperator`: it will only
    affect the age of the selected node without altering the tree topology (a
    node cannot slide above its parent).
    """

    tree: DatedTree
    """The tree to edit."""
    rng: RNG
    weight: float = 1

    def __post_init__(self):
        assert_two_internals(self)

    def propose(self) -> Proposal:
        tree = self.tree

        node, parent = tree.random_nonroot_internal(self.rng)
        left, right = tree.children_of(node)

        upper = tree.height_of(parent)
        lower = max(tree.height_of(left), tree.height_of(right))

        new_height = (upper - lower) * self.rng.random_float() + lower

        tree.set_height(node, new_height)

        return Proposal.Hastings(0.0)

    def parameters(self) -> list[Parameter]:
        return [self.tree]
