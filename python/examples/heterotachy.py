from aspartik.b3 import MCMC, Calculator
from aspartik.b3.callbacks import PrintLogger, TraceWriter
from aspartik.b3.likelihoods import HeteroLikelihood
from aspartik.b3.operators import NNI, SPR, DeltaExchange, ScaleEdge, ScaleReal
from aspartik.b3.optimizers import LinearOptimizer
from aspartik.b3.parameters import Real, RealVector, UndatedTree
from aspartik.b3.priors import SymmetricDirichlet
from aspartik.b3.substitutions import GTR
from aspartik.b3.utils import run_from_cmdline
from aspartik.data.msa import MSA
from aspartik.rng import RNG

msa = MSA.from_fasta_file("data/alignments/electricFish.fasta")

rng = RNG(4)
tree = UndatedTree(msa.sequence_names(), rng)
tree.set_random_lengths(0.1, rng)
tree.accept()

N = 4

rates = [RealVector.repeat(1, 6) for _ in range(N)]
frequencies = [RealVector.repeat(0.25, 4) for _ in range(N)]
clock_rates = [Real(1.0) for _ in range(N)]

priors = [
    *(SymmetricDirichlet(rate, 6) for rate in rates),
    *(SymmetricDirichlet(freqs, 1) for freqs in frequencies),
]

likelihood = HeteroLikelihood(
    msa=msa,
    tree=tree,
    substitutions=[GTR(freqs, rate) for freqs, rate in zip(frequencies, rates)],
    clock_rates=clock_rates,
    calculator=Calculator.CPU(),
)

operators = [
    ScaleEdge(tree, rng, weight=22),
    NNI(tree, rng, weight=11),
    SPR(tree, rng, weight=1),
    *(ScaleReal(clock_rate, rng, weight=2) for clock_rate in clock_rates[1:]),
    *(DeltaExchange(rate, rng, weight=1) for rate in rates),
    *(DeltaExchange(freqs, rng, weight=1) for freqs in frequencies),
]

callbacks = [
    PrintLogger(every=10_000),
    TraceWriter(
        {
            **{f"rates/{i}": rate for i, rate in enumerate(rates)},
            **{
                f"clock_rate/{i}": clock_rate
                for i, clock_rate in enumerate(clock_rates)
            },
            **{f"frequencies/{i}": freqs for i, freqs in enumerate(frequencies)},
            "tree": tree,
            "heterotachy": likelihood,
        },
        path="target/heterotachy.trace",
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
    print(tree.to_binary().to_newick())
    print([f"{float(clock_rate):.3g}" for clock_rate in clock_rates])
