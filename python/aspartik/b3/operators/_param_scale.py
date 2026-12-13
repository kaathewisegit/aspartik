from dataclasses import dataclass, field
from math import log

from aspartik.phylo.parameters import Parameter, Real, RealVector

from ...distributions import Sample
from ...rng import RNG
from .. import Operator, Proposal, TunableOperator
from ._util import sample_range


@dataclass(slots=True)
class ScaleReal(Operator, TunableOperator):
    """Scales one parameter

    This operator is analogous to BEAST2's `ScaleOperator`, except it only
    works for one-dimensional `Real` parameters.

    Note that this operator doesn't have the upper/lower bounds BEAST2's analog
    has.  Instead the `Bound` prior should be used to put limits on the
    parameter values.
    """

    param: Real
    """The parameter to scale."""
    distribution: Sample[float]
    """The distribution from which to sample the scaling factor."""
    rng: RNG
    weight: float = 1

    _factor: float = field(init=False, default=0.75)

    def propose(self) -> Proposal:
        low, high = self._factor, 1 / self._factor
        scale = sample_range(low, high, self.distribution, self.rng)

        self.param.scale(scale)

        ratio = -log(scale)
        return Proposal.Hastings(ratio)

    def parameters(self) -> list[Parameter]:
        return [self.param]

    def set_tuning(self, parameter: float) -> None:
        self._factor = parameter

    def get_tuning(self) -> float:
        return self._factor


@dataclass(slots=True)
class ScaleRealVector(Operator, TunableOperator):
    """Scales a single value in a vector"""

    param: RealVector
    """The parameter to scale."""
    distribution: Sample[float]
    """The distribution from which to sample the scaling factor."""
    rng: RNG
    weight: float = 1

    _factor: float = field(init=False, default=0.75)

    def propose(self) -> Proposal:
        low, high = self._factor, 1 / self._factor
        scale = sample_range(low, high, self.distribution, self.rng)

        idx = self.rng.random_int(0, len(self.param))

        self.param[idx] = self.param[idx] * scale

        ratio = -log(scale)
        return Proposal.Hastings(ratio)

    def parameters(self) -> list[Parameter]:
        return [self.param]

    def set_tuning(self, parameter: float) -> None:
        self._factor = parameter

    def get_tuning(self) -> float:
        return self._factor
