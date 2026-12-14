from .._aspartik_rust_impl._data_rust_impl import (
    BinaryTree as BinaryTree,
    Internal as Internal,
    Leaf as Leaf,
    SvgOptions as SvgOptions,
    TreeBuilder as TreeBuilder,
    branch_score_matrix as branch_score_matrix,
    read_binary_tree_str as read_binary_tree_str,
    read_binary_trees_path as read_binary_trees_path,
    robinson_foulds_matrix as robinson_foulds_matrix,
    triplet_distance_matrix as triplet_distance_matrix,
)

type Node = Leaf | Internal
"""Any node of the phylogenetic tree

Used for type hints in places where there isn't a need to distinguish between
internal and leaf nodes.
"""
