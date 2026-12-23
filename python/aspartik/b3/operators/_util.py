from aspartik.data.tree import Internal, Node
from aspartik.phylo.parameters import DatedTree

from ...rng import RNG


def family(tree: DatedTree, rng: RNG) -> tuple[Node, Node, Internal, Internal | None]:
    root = tree.root

    node = tree.random_node(rng)
    while node == root:
        node = tree.random_node(rng)

    parent = tree.parent_of(node)
    assert parent is not None  # checked in the loop

    grandparent = tree.parent_of(parent)

    sibling = tree.other_child(parent, node)

    return node, sibling, parent, grandparent


def assert_two_internals(operator) -> None:
    if operator.tree.num_internals < 2:
        raise ValueError(
            f"`{operator.__class__.__name__}` requires the tree to have at least 2 internal nodes"
        )
