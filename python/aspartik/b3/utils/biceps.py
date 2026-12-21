from typing import Literal, SupportsFloat

from ._common import raise_import

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
except ModuleNotFoundError as e:
    raise_import(e)

from aspartik.b3.priors import BICEPS
from aspartik.data import TaxonSet
from aspartik.phylo.parameters import DatedTree, Real
from aspartik.rng import RNG

from .skyline import _hpd_2d, _validate_num_samples

Mode = Literal["traces", "hpd"]


def plot_biceps(
    ax: plt.Axes,
    population_shape: pl.Series | SupportsFloat,
    population_mean: pl.Series,
    tree_parents: pl.Series,
    tree_heights: pl.Series,
    mode: Mode = "traces",
    *,
    num_points: int = 200,
    cred_mass: float = 0.95,
) -> None:
    _validate_num_samples(population_mean, cred_mass)

    num_nodes = tree_parents[0].len()
    num_leaves = (num_nodes + 1) // 2
    tree = DatedTree(TaxonSet.ranged_ints(num_leaves), RNG(4))

    if isinstance(population_shape, pl.Series):
        shapes = population_shape
    else:
        shapes = [float(population_shape)] * len(population_mean)

    interval_heights = []
    interval_sizes = []
    for shape, mean, parents, heights in zip(
        shapes, population_mean, tree_parents, tree_heights
    ):
        tree.load_parts(parents.to_numpy(), heights.to_numpy())
        prior = BICEPS(tree, Real(float(shape)), Real(float(mean)))
        sample_heights, sample_sizes = prior.intervals()
        interval_heights.append(sample_heights)
        interval_sizes.append(sample_sizes)

    boundaries = [[0.0, *heights] for heights in interval_heights]

    if mode == "traces":
        for x, y in zip(boundaries, interval_sizes):
            ax.step(x, [*y, y[-1]], where="post", color="steelblue", alpha=0.1)
        return

    max_height = max(boundary[-1] for boundary in boundaries)
    grid = np.linspace(0.0, max_height, num_points)

    evals = np.array(
        [
            np.asarray(y)[
                np.searchsorted(x[1:], grid, side="right").clip(max=len(y) - 1)
            ]
            for x, y in zip(boundaries, interval_sizes)
        ]
    )

    low, high = _hpd_2d(evals, cred_mass)
    ax.plot(grid, np.median(evals, axis=0), color="steelblue", label="median")
    ax.fill_between(
        grid, low, high, color="steelblue", alpha=0.2, label=f"{cred_mass:.0%} HPD"
    )
