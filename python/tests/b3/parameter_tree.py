import pytest
from utils import random_msas, random_trees

import itertools

from aspartik.b3.config import MCMCConfig
from aspartik.data import TaxonSet
from aspartik.data.msa import MSA
from aspartik.data.tree import TreeBuilder as NewickTree
from aspartik.phylo.parameters import DatedTree
from aspartik.rng import RNG


def test_other_child(rng):
    tree = DatedTree(TaxonSet(["1", "2"]), rng)

    n1 = tree.leaf_by_name("1")
    n2 = tree.leaf_by_name("2")
    root = tree.root
    assert n1 is not None
    assert n2 is not None

    other = tree.other_child(root, n1)
    assert other == n2

    other = tree.other_child(root, n2)
    assert other == n1


def test_total_length(rng):
    tree = DatedTree(TaxonSet(["1", "2"]), rng)
    tree.set_height(tree.root, 10)

    assert tree.total_length() == 20


def test_names(rng):
    names = TaxonSet(["1", "2"])
    tree = DatedTree(names, rng)
    assert tree.names == names

    names = TaxonSet([str(rng.random_int(0, 2**32)) for _ in range(1000)])
    tree = DatedTree(names, rng)
    assert tree.names == names


@pytest.mark.parametrize("tree", random_trees(4, 10, num=10))
def test_to_binary(tree, rng):
    binary = tree.to_binary()

    assert binary.num_leaves == tree.num_leaves
    assert binary.num_internals == tree.num_internals
    assert binary.root == tree.root

    for node in binary.nodes():
        if node == binary.root:
            continue
        length = binary.edge_length(node)
        assert length is not None
        assert length == pytest.approx(tree.edge_length(node))

    assert tree.to_binary().to_newick() == binary.to_newick()


@pytest.mark.parametrize("tree", random_trees(10, 20, num=15))
def test_swap_parents(tree, rng):
    a, a_parent = tree.random_nonroot_node(rng)
    b, b_parent = tree.random_nonroot_node(rng)

    a_invalid = not tree.height_of(a) < tree.height_of(b_parent)
    b_invalid = not tree.height_of(b) < tree.height_of(a_parent)

    if a_invalid or b_invalid:
        with pytest.raises(RuntimeError):
            tree.swap_parents(a, b)
        return
    else:
        tree.swap_parents(a, b)

    new_a_parent, new_b_parent = tree.parent_of(a), tree.parent_of(b)

    assert a_parent == new_b_parent
    assert b_parent == new_a_parent


@pytest.mark.parametrize("msa", random_msas(10, 1000, num=20))
def test_dump_load_mcmc(msa: MSA, rng: RNG):
    mcmc = MCMCConfig(
        msa,
        tree_prior="constant",
        substitution_model="JC",
        print_every=None,
    ).b3_mcmc()
    mcmc.run(100)
    tree = mcmc.parameters[2]
    assert isinstance(tree, DatedTree)
    tree_state = tree.dump()

    deserialized_tree = DatedTree(msa.sequence_names(), rng)
    deserialized_tree.load(tree_state)

    assert tree.to_binary().to_newick() == deserialized_tree.to_binary().to_newick()


def test_ola(rng: RNG):
    # Paper: https://arxiv.org/abs/2509.16405v1
    # figure 1
    tree = DatedTree(TaxonSet.ranged_ints(4), rng)

    newick = NewickTree.from_newick("(((0:0,1:0):0,3:0):0,2:0);")
    tree.load_newick(newick)
    assert tree.ola() == [0, -1, -1]

    newick = NewickTree.from_newick("(((0:0,2:0):0,3:0):0,1:0);")
    tree.load_newick(newick)
    assert tree.ola() == [0, 0, -2]

    newick = NewickTree.from_newick("(((1:0,2:0):0,3:0):0,0:0);")
    tree.load_newick(newick)
    assert tree.ola() == [0, 1, -2]

    # figure 2
    tree = DatedTree(TaxonSet.ranged_ints(6), rng)

    newick = NewickTree.from_newick("(((0:0,(1:0,5:0):0):0,(3:0,4:0):0):0,2:0);")
    tree.load_newick(newick)
    assert tree.ola() == [0, -1, -1, 3, 1]

    newick = NewickTree.from_newick("((0:0,1:0):0,(((5:0,3:0):0,4:0):0,2:0):0);")
    tree.load_newick(newick)
    assert tree.ola() == [0, -1, 2, 3, 3]

    # Paper: https://doi.org/10.1007/s11538-026-01611-9
    tree = DatedTree(TaxonSet.ranged_ints(5), rng)

    # figure 1
    newick = NewickTree.from_newick("((0:0,(2:0,3:0):0):0,(1:0,4:0):0);")
    tree.load_newick(newick)
    assert tree.ola() == [0, 0, 2, 1]

    # figure 2
    newick = NewickTree.from_newick("((0:0,((1:0,3:0):0,4:0):0):0,2:0);")
    tree.load_newick(newick)
    assert tree.ola() == [0, -1, 1, -3]


def test_depth(rng: RNG):
    # TODO: fixture for example trees
    values = {
        "ago": 4,
        "cal": 6,
        "cgl": 3,
        "ctr": 6,
        "dha": 4,
        "kla": 4,
        "kwa": 4,
        "lel": 5,
        "pgu": 4,
        "pst": 4,
        "sba": 5,
        "sca": 4,
        "sce": 8,
        "skl": 4,
        "sku": 6,
        "smi": 7,
        "spa": 8,
        "yli": 2,
    }
    tree = DatedTree(TaxonSet(list(values.keys())), rng)
    tree.load_newick(
        NewickTree.from_newick(
            "((yli:1,(((lel:1,(cal:1,ctr:1):1):1,pst:1):1,(pgu:1,dha:1):1):1):1,(((kla:1,ago:1):1,(skl:1,kwa:1):1):1,(cgl:1,(sca:1,(sba:1,(((sce:1,spa:1):1,smi:1):1,sku:1):1):1):1):1):1):0;"
        )
    )

    for name, value in values.items():
        leaf = tree.leaf_by_name(name)
        assert leaf is not None
        assert tree.depth(leaf) == value


def test_depth_root(rng: RNG):
    tree = DatedTree(TaxonSet.ranged_ints(5), rng)
    assert tree.depth(tree.root) == 0


def test_mrca(rng: RNG):
    tree = DatedTree(TaxonSet.ranged_ints(4), rng)
    newick = NewickTree.from_newick("((0:0,1:0):0,(2:0,3:0):0);")
    tree.load_newick(newick)

    leaf0, leaf1, leaf2, leaf3 = tree.leaves()

    mrca_01 = tree.parent_of(leaf0)
    assert mrca_01 is not None

    mrca_23 = tree.parent_of(leaf2)
    assert mrca_23 is not None

    for a, b in itertools.permutations({leaf0, leaf1, mrca_01}, 2):
        assert mrca_01 == tree.mrca(a, b)

    for a, b in itertools.permutations({leaf2, leaf3, mrca_23}, 2):
        assert mrca_23 == tree.mrca(a, b)

    assert tree.mrca(leaf0, leaf2) == tree.root
    assert tree.mrca(leaf1, leaf3) == tree.root

    for leaf in tree.leaves():
        assert tree.mrca(leaf, leaf) == leaf
