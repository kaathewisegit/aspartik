from datetime import datetime

from aspartik.b3 import MCMC, Calculator
from aspartik.b3.callbacks import OperatorStats, PrintLogger, Timer, TraceWriter
from aspartik.b3.likelihoods import ClockLikelihood, CompoundLikelihood, DNALikelihood
from aspartik.b3.operators import (
    NNI,
    SPR,
    DeltaExchange,
    ScaleEdge,
    ScaleReal,
    WideExchange,
)
from aspartik.b3.optimizers import LinearOptimizer
from aspartik.b3.parameters import Real, RealVector, UndatedTree
from aspartik.b3.priors import Distribution
from aspartik.b3.substitutions import HKY
from aspartik.b3.utils import run_from_cmdline
from aspartik.data.msa import MSA
from aspartik.distributions import Laplace, LogNormal, Normal
from aspartik.rng import RNG

msa = MSA.from_fasta_file("data/alignments/b.1.1.7.fasta")

times = []
for name in msa.sequence_names():
    time_s = name.split("|")[-1]
    time = datetime.strptime(time_s, "%Y-%m-%d")
    times.append(time)

max_time = max(times)

leaf_heights = [(max_time - time).days / 365 for time in times]

rng = RNG(5)
tree = UndatedTree(msa.sequence_names(), rng)
tree.set_random_lengths(0.1, rng)
tree.accept()

kappa = Real(2.0)
clock_rate = Real(0.001)
frequencies = RealVector.repeat(0.25, 4)

priors = [
    Distribution(kappa, LogNormal(1.0, 1.25)),
    Distribution(clock_rate, Laplace(0, 0.5)),
]

operators = [
    ScaleEdge(tree, rng, weight=1000),
    NNI(tree, rng, weight=100),
    SPR(tree, rng, weight=10),
    WideExchange(tree, rng, weight=10),
    ScaleReal(clock_rate, rng, weight=10),
    ScaleReal(kappa, rng, weight=3),
    DeltaExchange(frequencies, rng, weight=1),
]

dna = DNALikelihood(
    msa=msa,
    substitution=HKY(frequencies, kappa),
    tree=tree,
    clock_rate=Real(1.0),
    calculator=Calculator.CPU(),
)
clock = ClockLikelihood(tree, leaf_heights, clock_rate, Normal(0, 0.01))
likelihood = CompoundLikelihood(dna, clock)

callbacks = [
    PrintLogger(every=10_000),
    TraceWriter(
        {
            "kappa": kappa,
            "clock_rate": clock_rate,
            "frequencies": frequencies,
            "tree": tree,
            "clock": clock,
        },
        path="target/undated.trace",
        every=10_000,
        overwrite=True,
        zstd=True,
    ),
    OperatorStats("target/undated.opstats", every=100_000),
    Timer(),
]

mcmc = MCMC(
    priors=priors,
    operators=operators,
    optimizer=LinearOptimizer(cutoff=5_000_000),
    likelihood=likelihood,
    callbacks=callbacks,
    rng=rng,
)


if __name__ == "__main__":
    run_from_cmdline(mcmc)
    with open("target/undated.newick", "w") as file:
        print(tree.to_binary().to_newick(), file=file)
    with open("target/dated.newick", "w") as file:
        print(clock.get_tree().to_newick(), file=file)
