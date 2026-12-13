import pytest

from collections.abc import Callable
from dataclasses import dataclass, field

from aspartik.b3 import MCMC, Callback
from aspartik.b3.operators import NarrowExchange, SubtreeLeap, TreeScale
from aspartik.data import DNANucleotide, TaxonSet
from aspartik.data.msa import MSA
from aspartik.distributions import Uniform
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import (
    CompoundLikelihood,
    DNALikelihood,
    Likelihood,
    StateLikelihood,
)
from aspartik.phylo.parameters import DatedTree, Real, RealVector
from aspartik.phylo.substitutions import GTR, GenericSubstitution
from aspartik.rng import RNG

NUM_SITES = 4
NUM_STEPS = 500
CODE = {
    DNANucleotide.Adenine: 0,
    DNANucleotide.Cytosine: 1,
    DNANucleotide.Guanine: 2,
    DNANucleotide.Thymine: 3,
}

# asymmetric rates, so that a col/row mix-up is visible
FREQUENCIES = [0.1, 0.2, 0.3, 0.4]
RATES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]


def site_values(msa: MSA, site: int) -> list[int]:
    return [CODE[msa.sequence(i)[site]] for i in range(msa.num_sequences)]


@dataclass
class Trace(Callback):
    """Collects the likelihood of every step"""

    every: int = 1
    values: list[float] = field(default_factory=list)

    def call(self, mcmc: MCMC):
        self.values.append(mcmc.likelihood.likelihood())

    def finish(self, mcmc: MCMC) -> None:
        pass


def make_states(msa: MSA, tree: DatedTree, scale_ln: int) -> Likelihood:
    clock = Clock.Strict(Real(1.0))
    substitution = GenericSubstitution(RealVector(*FREQUENCIES), RealVector(*RATES))
    return CompoundLikelihood(
        *[
            StateLikelihood(
                4,
                site_values(msa, site),
                tree,
                clock,
                substitution,
                scale_ln=scale_ln,
            )
            for site in range(msa.num_sites)
        ]
    )


def make_dna(msa: MSA, tree: DatedTree, _: int) -> Likelihood:
    return DNALikelihood(
        msa=msa,
        substitution=GTR(RealVector(*FREQUENCIES), RealVector(*RATES)),
        clock=Clock.Strict(Real(1.0)),
        tree=tree,
        calculator=Calculator.CPU(),
    )


def run(seed: int, make: Callable[[MSA, DatedTree, int], Likelihood], scale_ln: int):
    rng = RNG(seed)
    num_sequences = rng.random_int(4, 10)
    msa = MSA.random(num_sequences, NUM_SITES, TaxonSet.ranged_ints(num_sequences), rng)
    tree = DatedTree(msa.sequence_names(), rng)

    trace = Trace()
    mcmc = MCMC(
        priors=[],
        operators=[
            TreeScale(tree, Uniform(0, 1), rng),
            NarrowExchange(tree, rng),
            SubtreeLeap(tree, Uniform(0, 1), rng, weight=1),
        ],
        likelihood=make(msa, tree, scale_ln),
        callbacks=[trace],
        rng=rng,
    )
    mcmc.run(NUM_STEPS)
    return trace.values


@pytest.mark.parametrize("scale_ln", [5, 30, 60])
def test_matches_dna(rng: RNG, scale_ln: int):
    """The flat likelihood agrees with the DNA likelihood of the same model

    Both MCMCs are set up identically, so they propose the same moves and, as
    long as the likelihoods agree, accept and reject the same ones.  `scale_ln`
    is small enough to force rescaling of the partials.
    """
    seed = rng.random_int(0, 2**31 - 1)
    dna = run(seed, make_dna, scale_ln)
    states = run(seed, make_states, scale_ln)

    assert len(dna) == NUM_STEPS
    assert states == pytest.approx(dna, rel=1e-10)


def test_wrong_num_states(rng: RNG):
    tree = DatedTree(TaxonSet.ranged_ints(5), rng)
    clock = Clock.Strict(Real(1.0))
    substitution = GenericSubstitution(RealVector(*FREQUENCIES), RealVector(*RATES))
    with pytest.raises(RuntimeError, match="4 states, but the data has 2"):
        StateLikelihood(2, [0] * 5, tree, clock, substitution)


def test_wrong_num_rates():
    with pytest.raises(RuntimeError, match="expected 1 rates for 2 states"):
        GenericSubstitution(RealVector(0.3, 0.7), RealVector(1.0, 2.0))
