from aspartik.b3 import MCMC
from aspartik.b3.callbacks import PrintLogger, TraceWriter
from aspartik.b3.operators import (
    ClassvecFlip,
    DeltaExchange,
    FixedHeightSPR,
    RootSlide,
    ScaleReal,
    SubtreeLeap,
)
from aspartik.b3.optimizers import LinearOptimizer
from aspartik.b3.priors import Bound, Distribution, Monophyly, SymmetricDirichlet
from aspartik.b3.utils import run_from_cmdline
from aspartik.data.msa import MSA
from aspartik.distributions import Exponential, LogNormal, Normal, Uniform
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import DNALikelihood
from aspartik.phylo.parameters import ClassVector, DatedTree, Real, RealVector, Root
from aspartik.phylo.substitutions import GTR
from aspartik.rng import RNG

msa = MSA.from_fasta_file("data/alignments/electricFish.fasta")

rng = RNG(4)
tree = DatedTree(msa.sequence_names(), rng)
tree.accept()
leaves = list(tree.leaves())

frequencies = RealVector.repeat(0.25, 4)
rates = RealVector.repeat(1, 6)
clock_categories = ClassVector(tree.num_nodes, tree.num_edges + 1)
clock_mean = Real(1)
clock_scale = Real(1 / 3)

priors = [
    Distribution(Root(tree), Normal(284.1, 0.5)),
    # Osteoglossocephala: Silver Arowana, Clown Knifefish, Elephantnose
    Monophyly(tree, leaves[:3]),
    # Clupeocephala: everyone else
    Monophyly(tree, list(tree.leaves())[3:]),
    #
    SymmetricDirichlet(frequencies, 1),
    SymmetricDirichlet(rates, 6),
    Bound(frequencies),
    Bound(rates),
    Distribution(clock_mean, Normal(0, 3)),
    Distribution(clock_scale, Exponential(3)),
]

operators = [
    DeltaExchange(frequencies, rng, weight=3),
    DeltaExchange(rates, rng, weight=1),
    ClassvecFlip(clock_categories, rng, weight=50),
    RootSlide(tree, Uniform(0, 1), rng, weight=3),
    SubtreeLeap(tree, Normal(0, 1), rng, weight=100),
    FixedHeightSPR(tree, rng, weight=10),
    ScaleReal(clock_mean, Uniform(0, 1), rng, weight=10),
    ScaleReal(clock_scale, Uniform(0, 1), rng, weight=10),
]

clock = Clock.Relaxed(clock_categories, LogNormal(clock_mean, clock_scale))
likelihood = DNALikelihood(
    msa=msa,
    substitution=GTR(frequencies, rates),
    clock=clock,
    tree=tree,
    calculator=Calculator.CPU(),
)

callbacks = [
    PrintLogger(every=10_000),
    TraceWriter(
        {
            "frequencies": frequencies,
            "rates": rates,
            "tree": tree,
            "clock_mean": clock_mean,
            "clock_scale": clock_scale,
            "clock_categories": clock_categories,
        },
        "target/relaxed.trace",
        overwrite=True,
        zstd=True,
        every=10_000,
    ),
]

mcmc = MCMC(
    priors=priors,
    operators=operators,
    likelihood=likelihood,
    callbacks=callbacks,
    rng=rng,
    optimizer=LinearOptimizer(5_000_000),
)


if __name__ == "__main__":
    run_from_cmdline(mcmc)
