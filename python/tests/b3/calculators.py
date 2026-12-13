from aspartik.data.msa import MSA
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import DNALikelihood
from aspartik.phylo.parameters import DatedTree, Real, RealVector
from aspartik.phylo.substitutions import HKY
from aspartik.rng import RNG


def test_cpu(rng: RNG):
    msa = MSA.from_fasta_file("data/alignments/apes.fasta")

    tree = DatedTree(msa.sequence_names(), rng)

    likelihood = DNALikelihood(
        msa=msa,
        substitution=HKY(RealVector(0.1, 0.2, 0.3, 0.4), Real(2.0)),
        clock=Clock.Strict(Real(1.0)),
        tree=tree,
        calculator=Calculator.CPU(),
    )

    for _ in range(1000):
        match rng.random_int(0, 3):
            case 0:
                likelihood.likelihood()
            case 1:
                likelihood.accept()
            case 2:
                likelihood.reject()
