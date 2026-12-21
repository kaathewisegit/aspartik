from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional

from ..b3 import Callback, Operator, Prior, TunableOperator
from ..b3.optimizers import Optimizer
from ..distributions import Continuous, Sample
from ..phylo.likelihoods import HeteroLikelihood, Likelihood, StateLikelihood
from ..phylo.parameters import (
    MRCA,
    ClassVector,
    DatedTree,
    IntVector,
    Leaf,
    Parameter,
    Real,
    RealVector,
    Root,
)
from ..rng import RNG

class Proposal:
    @classmethod
    def Abort(cls) -> Proposal: ...
    @classmethod
    def Hastings(cls, ratio: float) -> Proposal: ...

STATE_PROTOCOL_VERSION: int

class MCMC:
    def __init__(
        self,
        priors: Sequence[Prior],
        operators: Sequence[Operator],
        likelihood: Likelihood,
        callbacks: Sequence[Callback],
        rng: RNG,
        optimizer: Optimizer | None = None,
    ): ...
    @property
    def current_step(self) -> int: ...
    @property
    def parameters(self) -> list[Parameter]: ...
    @property
    def priors(self) -> list[Prior]: ...
    @property
    def operators(self) -> list[Operator]: ...
    @property
    def likelihood(self) -> Likelihood: ...
    @property
    def callbacks(self) -> list[Callback]: ...
    @property
    def rng(self) -> RNG: ...
    @property
    def posterior(self) -> float: ...
    @property
    def likelihood_value(self) -> float: ...
    @property
    def prior(self) -> float: ...
    @property
    def operator_statistics(
        self,
    ) -> list[tuple[Operator, list[int], timedelta, timedelta, timedelta]]: ...
    def run(self, n: int) -> None: ...
    def dump_state(self) -> bytes: ...
    def load_state(self, state: bytes) -> None: ...

@dataclass(slots=True)
class SubtreeLeap(Operator, TunableOperator):
    tree: DatedTree
    distribution: Sample[float]
    rng: RNG
    weight: float = 1

    # Operator
    def parameters(self) -> list[Parameter]: ...
    def propose(self) -> Proposal: ...
    def set_tuning(self, parameter: float) -> None: ...
    def get_tuning(self) -> float: ...

@dataclass(slots=True)
class FixedHeightSPR(Operator):
    tree: DatedTree
    rng: RNG
    weight: float = 1

    # Operator
    def parameters(self) -> list[Parameter]: ...
    def propose(self) -> Proposal: ...
    def set_tuning(self, parameter: float) -> None: ...
    def get_tuning(self) -> float: ...

class ClassvecFlip(Operator):
    def __init__(self, classvec: ClassVector, rng: RNG, weight: float): ...

    # Operator
    def parameters(self) -> list[Parameter]: ...
    def propose(self) -> Proposal: ...
    def set_tuning(self, parameter: float) -> None: ...
    def get_tuning(self) -> float: ...

@dataclass
class Bound(Prior):
    param: Real | RealVector
    lower: float = 0.0
    upper: Optional[float] = None

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class BoundInt(Prior):
    param: IntVector
    lower: Optional[int] = 0
    upper: Optional[int] = None

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class Distribution(Prior):
    param: Real | Root | MRCA | RealVector
    distribution: Continuous
    """Distribution against which the parameter prior is calculated."""

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class MarkovChainDistribution(Prior):
    param: RealVector
    shape: float = 1.0

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class SymmetricDirichlet(Prior):
    vec: RealVector
    sum: float

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class ConstantPopulation(Prior):
    tree: DatedTree
    population: Real

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class ExponentialGrowth(Prior):
    tree: DatedTree
    population: Real
    growth_rate: Real

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class BICEPS(Prior):
    tree: DatedTree
    population_shape: Real
    population_mean: Real

    def intervals(self) -> tuple[list[float], list[float]]: ...

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class BayesianSkyline(Prior):
    tree: DatedTree
    population_sizes: RealVector
    group_sizes: IntVector

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class BirthDeathSkyline(Prior):
    tree: DatedTree
    become_uninfectious_rate: Real
    reproductive_number: RealVector
    sampling_proportion: Real
    origin: Real | None = None
    interval_times: Real | None = None

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class Monophyly(Prior):
    tree: DatedTree
    leaves: Sequence[Leaf]
    penalty: float = -1000.0

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

@dataclass
class Yule(Prior):
    tree: DatedTree
    birth_rate: Real

    # Prior
    def probability(self) -> float: ...
    def is_changed(self) -> bool: ...

class TraceWriter(Callback):
    def __init__(
        self,
        items: Mapping[str, Parameter | Prior | StateLikelihood | HeteroLikelihood],
        path: str,
        *,
        overwrite: bool = False,
        zstd: bool = False,
        every: int,
    ): ...

    # Callback
    def call(self, mcmc: MCMC) -> None: ...
    def finish(self, mcmc: MCMC) -> None: ...

class OperatorStats(Callback):
    def __init__(self, path: str, *, every: int): ...

    # Callback
    def call(self, mcmc: MCMC) -> None: ...
    def finish(self, mcmc: MCMC) -> None: ...
