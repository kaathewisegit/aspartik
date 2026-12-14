from dataclasses import dataclass, field
from math import log

from aspartik.data.tree import Internal, Node
from aspartik.phylo.parameters import DatedTree, Parameter

from ...distributions import Sample
from ...rng import RNG
from .. import Operator, Proposal
from ._util import assert_two_internals, family


@dataclass(slots=True)
class SubtreeSlide(Operator):
    """
    Analogous to BEAST's `SubtreeSlide`, changes the height of a subtree

    This operator can change the topology if a subtree slides past its parent
    or below its children.
    """

    tree: DatedTree
    """The tree to edit."""
    distribution: Sample[float]
    """
    The distribution which will sample the new node height on the interval
    between its parent and the closest child.
    """
    rng: RNG
    weight: float = 1
    _factor: float = field(init=False, default=0.75)

    def __post_init__(self):
        assert_two_internals(self)

    def propose(self) -> Proposal:
        rng = self.rng
        tree = self.tree

        ratio = 0.0

        node, sibling, parent, grandparent = family(tree, rng)
        delta = self.distribution.sample(rng) * self._factor
        old_height = tree.height_of(parent)
        new_height = old_height + delta

        if delta > 0:
            if grandparent is not None and tree.height_of(grandparent) < new_height:
                # two nodes whose edge intersects `new_height`
                new_child = parent
                new_parent = grandparent

                while tree.height_of(new_parent) < new_height:
                    new_child = new_parent
                    new_parent = tree.parent_of(new_child)
                    if new_parent is None:
                        break

                if new_parent is None:
                    # new_child was the root
                    tree.replace_child(parent, sibling, new_child)
                    tree.replace_child(grandparent, parent, sibling)
                    tree.set_root(parent)
                else:
                    tree.replace_child(parent, sibling, new_child)
                    tree.replace_child(grandparent, parent, sibling)
                    tree.replace_child(new_parent, new_child, parent)

                num_reverse_sources = len(intersections(tree, new_child, old_height))
                ratio = -log(num_reverse_sources)
        else:
            if tree.height_of(node) > new_height:
                return Proposal.Abort()

            if tree.height_of(sibling) > new_height:
                # topological changes

                destinations = intersections(tree, sibling, new_height)
                if len(destinations) == 0:
                    return Proposal.Abort()
                random_idx = rng.random_int(0, len(destinations))
                new_child = destinations[random_idx]
                new_parent = tree.parent_of(new_child)
                assert new_parent is not None

                if grandparent is None:
                    tree.replace_child(parent, sibling, new_child)
                    tree.replace_child(new_parent, new_child, parent)

                    tree.set_root(sibling)
                else:
                    tree.replace_child(parent, sibling, new_child)
                    tree.replace_child(grandparent, parent, sibling)
                    tree.replace_child(new_parent, new_child, parent)

                ratio = -log(len(destinations))

        tree.set_height(parent, new_height)

        return Proposal.Hastings(ratio)

    def parameters(self) -> list[Parameter]:
        return [self.tree]

    def set_tuning(self, parameter: float) -> None:
        self._factor = parameter

    def get_tuning(self) -> float:
        return self._factor


def intersections(tree: DatedTree, node: Node, height: float) -> list[Node]:
    if tree.height_of(node) < height:
        return [node]

    if isinstance(node, Internal):
        left, right = tree.children_of(node)
        return intersections(tree, left, height) + intersections(tree, right, height)
    else:
        return []
