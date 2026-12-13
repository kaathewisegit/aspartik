import polars as pl
import pytest

from math import exp, log

from aspartik.b3 import MCMC
from aspartik.b3.callbacks import TraceWriter
from aspartik.b3.operators import NarrowExchange, TreeScale
from aspartik.data import DNANucleotide, TaxonSet
from aspartik.data.msa import MSA
from aspartik.distributions import Uniform
from aspartik.phylo import Calculator, Clock
from aspartik.phylo.likelihoods import (
    CompoundLikelihood,
    HeteroLikelihood,
    StateLikelihood,
)
from aspartik.phylo.parameters import DatedTree, Real
from aspartik.phylo.substitutions import JC
from aspartik.rng import RNG

NUM_SITES = 3
NUM_STEPS = 200
EVERY = 7


@pytest.mark.parametrize("name", ["step", "posterior", "prior", "likelihood"])
def test_forbidden_names(tmp_path, name: str):
    path = tmp_path / "test.trace"
    with pytest.raises(RuntimeError, match="Columns cannot be named"):
        TraceWriter({name: Real(1.0)}, path, every=EVERY)


@pytest.mark.parametrize("name", ["colon:name", "::", "other:", ":hi"])
def test_colon_in_name(tmp_path, name: str):
    path = tmp_path / "test.trace"
    with pytest.raises(RuntimeError, match="cannot contain ':'"):
        TraceWriter({name: Real(1.0)}, path, every=EVERY)


CODE = {
    DNANucleotide.Adenine: 0,
    DNANucleotide.Cytosine: 1,
    DNANucleotide.Guanine: 2,
    DNANucleotide.Thymine: 3,
}


def site_values(msa: MSA, site: int) -> list[int]:
    return [CODE[msa.sequence(i)[site]] for i in range(msa.num_sequences)]


def transition(distance: float) -> list[list[float]]:
    """JC69 transition probabilities over `distance` expected substitutions"""
    e = exp(-4 / 3 * distance)
    diagonal = 0.25 + 0.75 * e
    other = 0.25 - 0.25 * e
    return [[diagonal if i == j else other for j in range(4)] for i in range(4)]


def apply(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [sum(matrix[i][j] * vector[j] for j in range(4)) for i in range(4)]


def partials(
    parents: list[int], heights: list[float], values: list[int]
) -> list[list[float]]:
    """Partial likelihoods of every internal node, computed from scratch"""
    num_leaves = len(values)
    out: dict[int, list[float]] = {}

    def compute(node: int) -> list[float]:
        if node in out:
            return out[node]

        partial = [1.0] * 4
        for child in range(len(parents)):
            if parents[child] != node:
                continue
            matrix = transition(heights[node] - heights[child])
            if child < num_leaves:
                vector = [matrix[j][values[child]] for j in range(4)]
            else:
                vector = apply(matrix, compute(child))
            partial = [partial[j] * vector[j] for j in range(4)]

        out[node] = partial
        return partial

    return [compute(node) for node in range(num_leaves, len(parents))]


@pytest.mark.parametrize("scale_ln", [5, 30])
def test_state_likelihood(rng: RNG, tmp_path, scale_ln: int):
    """`StateLikelihood` items record the partial likelihoods of the current state"""
    path = tmp_path / "test.trace"

    num_leaves = rng.random_int(4, 10)
    msa = MSA.random(num_leaves, NUM_SITES, TaxonSet.ranged_ints(num_leaves), rng)
    tree = DatedTree(msa.sequence_names(), rng)
    clock = Clock.Strict(Real(1.0))
    likelihoods = [
        StateLikelihood(4, site_values(msa, site), tree, clock, JC())
        for site in range(NUM_SITES)
    ]
    writer = TraceWriter(
        {
            "tree": tree,
            **{
                f"site{site}": likelihood for site, likelihood in enumerate(likelihoods)
            },
        },
        path,
        every=EVERY,
    )
    mcmc = MCMC(
        priors=[],
        operators=[TreeScale(tree, Uniform(0, 1), rng), NarrowExchange(tree, rng)],
        likelihood=CompoundLikelihood(*likelihoods),
        callbacks=[writer],
        rng=rng,
    )
    mcmc.run(NUM_STEPS)

    trace = pl.read_ipc(path)
    for site in range(NUM_SITES):
        assert trace.schema[f"site{site}"] == pl.Array(
            pl.Array(pl.Float64, 4), num_leaves - 1
        )
    assert trace.height == NUM_STEPS // EVERY + 1

    for row in trace.iter_rows(named=True):
        for site, likelihood in enumerate(likelihoods):
            expected = partials(
                row["tree:parents"], row["tree:heights"], site_values(msa, site)
            )
            expected = [
                [value / sum(partial) for value in partial] for partial in expected
            ]
            assert len(row[f"site{site}"]) == num_leaves - 1
            for got, want in zip(row[f"site{site}"], expected, strict=True):
                assert got == pytest.approx(want, rel=1e-9, abs=1e-300)


def test_hetero_likelihood(rng: RNG, tmp_path):
    """`HeteroLikelihood` items record per-category pattern log likelihoods"""
    path = tmp_path / "test.trace"
    num_categories = 3

    num_leaves = rng.random_int(4, 10)
    msa = MSA.random(num_leaves, NUM_SITES, TaxonSet.ranged_ints(num_leaves), rng)
    tree = DatedTree(msa.sequence_names(), rng)
    likelihood = HeteroLikelihood(
        msa=msa,
        tree=tree,
        substitutions=[JC() for _ in range(num_categories)],
        clocks=[Clock.Strict(Real(1.0)) for _ in range(num_categories)],
        calculator=Calculator.CPU(),
    )
    writer = TraceWriter({"het": likelihood}, path, every=EVERY)
    mcmc = MCMC(
        priors=[],
        operators=[TreeScale(tree, Uniform(0, 1), rng), NarrowExchange(tree, rng)],
        likelihood=likelihood,
        callbacks=[writer],
        rng=rng,
    )
    mcmc.run(NUM_STEPS)

    trace = pl.read_ipc(path)
    num_patterns = len(set(likelihood.sites_to_patterns))
    assert trace.schema["het"] == pl.Array(
        pl.Array(pl.Float64, num_categories), num_patterns
    )
    assert trace.height == NUM_STEPS // EVERY + 1

    weights = [0] * num_patterns
    for pattern in likelihood.sites_to_patterns:
        weights[pattern] += 1

    for row in trace.iter_rows(named=True):
        # the full log likelihood is the log-sum-exp of the categories,
        # summed over the patterns
        expected = 0.0
        for weight, values in zip(weights, row["het"], strict=True):
            top = max(values)
            lse = top + log(sum(exp(value - top) for value in values))
            expected += weight * lse
        assert row["likelihood"] == pytest.approx(expected, rel=1e-12, abs=1e-12)
