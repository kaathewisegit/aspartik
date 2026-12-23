from aspartik.data.msa import MSA
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import DNALikelihood
from aspartik.phylo.parameters import DatedTree, Real, RealVector
from aspartik.phylo.substitutions import HKY
from aspartik.rng import RNG


def test_cpu(rng: RNG):
    msa = MSA.from_fasta_file("data/alignments/apes.fasta")

    tree = DatedTree(msa.sequence_names(), rng)
    clock_rate = Real(1.0)
    kappa = Real(2.0)
    frequencies = RealVector(0.1, 0.2, 0.3, 0.4)

    likelihood = DNALikelihood(
        msa=msa,
        substitution=HKY(frequencies, kappa),
        clock=Clock.Strict(clock_rate),
        tree=tree,
        calculator=Calculator.CPU(),
    )

    for _ in range(1000):
        match rng.random_int(0, 4):
            case 0:
                tree.scale(rng.random_float(0.5, 2.0))
                kappa.set(rng.random_float(0.1, 20.0))
                frequencies[rng.random_int(0, 4)] = rng.random_float(0.05, 0.4)
                likelihood.update()
                likelihood.likelihood()
            case 1:
                likelihood.update()
                likelihood.likelihood()
            case 2:
                likelihood.accept()
            case 3:
                likelihood.reject()
