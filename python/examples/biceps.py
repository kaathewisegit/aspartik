from datetime import datetime

from aspartik.b3 import MCMC
from aspartik.b3.callbacks import PrintLogger, TraceWriter
from aspartik.b3.operators import (
    DeltaExchange,
    FixedHeightSPR,
    RootSlide,
    ScaleReal,
    SubtreeLeap,
)
from aspartik.b3.optimizers import LinearOptimizer
from aspartik.b3.priors import (
    BICEPS,
    Bound,
    Distribution,
    SymmetricDirichlet,
)
from aspartik.b3.utils import run_from_cmdline
from aspartik.data.msa import MSA
from aspartik.distributions import Laplace, Normal, Uniform
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import DNALikelihood
from aspartik.phylo.parameters import DatedTree, Real, RealVector
from aspartik.phylo.substitutions import GTR
from aspartik.rng import RNG

msa = MSA.from_fasta_file("data/alignments/b.1.1.7.fasta")

rng = RNG(4)
tree = DatedTree(msa.sequence_names(), rng)

times = []
for name in msa.sequence_names():
    node = tree.leaf_by_name(name)
    assert node is not None

    time_s = name.split("|")[-1]
    time = datetime.strptime(time_s, "%Y-%m-%d")
    times.append(time)

max_time = max(times)

for leaf, time in zip(tree.leaves(), times):
    height = (max_time - time).days / 365
    tree.set_height(leaf, height)

tree.set_random_heights(0.001, rng)
tree.accept()

population_shape = Real(3.0)
population_mean = Real(1.0)
clock_rate = Real(0.001)
frequencies = RealVector.repeat(0.25, 4)
rates = RealVector.repeat(1, 6)

priors = [
    Distribution(clock_rate, Laplace(0, 0.5)),
    BICEPS(tree, population_shape, population_mean),
    Bound(clock_rate),
    Bound(frequencies),
    Bound(rates),
    SymmetricDirichlet(frequencies, 1),
    SymmetricDirichlet(rates, 6),
]

operators = [
    ScaleReal(clock_rate, Uniform(0, 1), rng, weight=3),
    ScaleReal(population_mean, Uniform(0, 1), rng, weight=30),
    RootSlide(tree, Uniform(0, 1), rng, weight=3),
    SubtreeLeap(tree, Normal(0, 1), rng, weight=1000),
    FixedHeightSPR(tree, rng, weight=100),
    DeltaExchange(frequencies, rng, weight=3),
    DeltaExchange(rates, rng, weight=1),
]

likelihood = DNALikelihood(
    msa=msa,
    substitution=GTR(frequencies, rates),
    clock=Clock.Strict(clock_rate),
    tree=tree,
    calculator=Calculator.CPU(),
)

callbacks = [
    PrintLogger(every=10_000),
    TraceWriter(
        {
            "clock_rate": clock_rate,
            "population_shape": population_shape,
            "population_mean": population_mean,
            "frequencies": frequencies,
            "rates": rates,
            "tree": tree,
        },
        path="target/biceps.trace",
        every=10_000,
        overwrite=True,
        zstd=True,
    ),
]

mcmc = MCMC(
    priors=priors,
    operators=operators,
    optimizer=LinearOptimizer(5_000_000),
    likelihood=likelihood,
    callbacks=callbacks,
    rng=rng,
)


if __name__ == "__main__":
    run_from_cmdline(mcmc)
