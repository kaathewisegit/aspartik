import pytest

from aspartik.data import TaxonSet
from aspartik.data.msa import MSA
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import HeteroLikelihood
from aspartik.phylo.parameters import DatedTree, Real
from aspartik.phylo.substitutions import JC
from aspartik.rng import RNG

NUM_SITES = 4


def make(rng: RNG, num_categories: int) -> tuple[HeteroLikelihood, DatedTree]:
    msa = MSA.random(4, NUM_SITES, TaxonSet.ranged_ints(4), rng)
    tree = DatedTree(msa.sequence_names(), rng)
    clock = [Clock.Strict(Real(1.0))]
    return (
        HeteroLikelihood(
            msa=msa,
            tree=tree,
            substitutions=[JC() for _ in range(num_categories)],
            clocks=clock * num_categories,
            calculator=Calculator.CPU(),
        ),
        tree,
    )


@pytest.mark.parametrize("num_categories", [0, 1])
def test_needs_two_likelihoods(rng: RNG, num_categories: int):
    with pytest.raises(RuntimeError, match="Needs 2 or more likelihoods"):
        make(rng, num_categories)


@pytest.mark.parametrize("num_categories", [2, 3])
def test_accepts_two_or_more(rng: RNG, num_categories: int):
    likelihood, tree = make(rng, num_categories)

    assert isinstance(likelihood.likelihood(), float)
    likelihood.update()
    assert isinstance(likelihood.likelihood(), float)

    tree.scale(rng.random_float(0.5, 2.0))
    likelihood.update()
    assert isinstance(likelihood.likelihood(), float)
