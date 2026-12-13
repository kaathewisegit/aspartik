import pytest

from aspartik.b3 import MCMC, STATE_PROTOCOL_VERSION
from aspartik.b3.config import MCMCConfig
from aspartik.b3.operators import ScaleReal, TreeScale
from aspartik.b3.priors import Bound
from aspartik.data.msa import MSA
from aspartik.distributions import Uniform
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import DNALikelihood
from aspartik.phylo.parameters import DatedTree, Real
from aspartik.phylo.substitutions import K80
from aspartik.rng import RNG


def test_mcmc():
    msa = MSA.from_fasta_file("data/alignments/apes.fasta")

    rng = RNG(4)
    tree = DatedTree(msa.sequence_names(), rng)

    a = Real(2.0)

    prior_a = Bound(a, 0, 10)

    op_param_scale = ScaleReal(a, Uniform(0, 1), rng, weight=1)
    op_tree_scale = TreeScale(tree, Uniform(0, 1), rng, weight=3)

    likelihood = DNALikelihood(
        msa=msa,
        substitution=K80(Real(1.0)),
        clock=Clock.Strict(Real(1.0)),
        tree=tree,
        calculator=Calculator.CPU(),
    )

    mcmc = MCMC(
        priors=[prior_a],
        operators=[op_param_scale, op_tree_scale],
        likelihood=likelihood,
        callbacks=[],
        rng=rng,
    )

    mcmc.run(4)

    assert mcmc.priors == [prior_a]
    assert mcmc.operators == [op_param_scale, op_tree_scale]
    assert mcmc.likelihood == likelihood
    assert mcmc.rng == rng

    assert mcmc.current_step == 4


def get_mcmc():
    msa = MSA.from_fasta_file("data/alignments/apes.fasta")

    return MCMCConfig(
        msa,
        calculator="cpu",
        substitution_model="GTR",
        tree_prior="constant",
    ).b3_mcmc()


def test_dump_restore():
    mcmc0 = get_mcmc()
    mcmc0.run(10_000)
    state = mcmc0.dump_state()
    mcmc0.run(10_000)

    mcmc1 = get_mcmc()
    mcmc1.load_state(state)
    mcmc1.run(10_000)

    tree0, tree1 = mcmc0.parameters[4], mcmc1.parameters[4]
    assert isinstance(tree0, DatedTree)
    assert isinstance(tree1, DatedTree)
    assert tree0.to_binary().to_newick() == tree1.to_binary().to_newick()
    assert mcmc0.prior == mcmc1.prior


def test_version_assertion():
    mcmc = get_mcmc()
    mcmc.run(10_000)
    state = mcmc.dump_state()

    state = state[:4] + b"\x07" + state[4 + 1 :]

    with pytest.raises(
        match=f"Cannot load state: protocol version v7 is incompatible with the currently supported version v{STATE_PROTOCOL_VERSION}"
    ):
        mcmc.load_state(state)
