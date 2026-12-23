from dataclasses import dataclass, field
from math import log

from aspartik.phylo.parameters import Parameter, Real, RealVector

from ...rng import RNG
from .. import Operator, Proposal, TunableOperator


@dataclass(slots=True)
class ScaleReal(Operator, TunableOperator):
    """Scales one parameter

    This operator is analogous to BEAST2's `ScaleOperator`, except it only
    works for one-dimensional `Real` parameters.

    Note that this operator doesn't have the upper/lower bounds BEAST2's analog
    has.  Instead the `Bound` prior should be used to put limits on the
    parameter values.

    The scaling factor is drawn uniformly between `factor` and `1 / factor`.
    """

    param: Real
    """The parameter to scale."""
    rng: RNG
    weight: float = 1

    _factor: float = field(init=False, default=0.75)

    def propose(self) -> Proposal:
        low, high = self._factor, 1 / self._factor
        scale = self.rng.random_float(low, high)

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
    """Scales a single value in a vector

    The scaling factor is drawn uniformly between `factor` and `1 / factor`.
    """

    param: RealVector
    """The parameter to scale."""
    rng: RNG
    weight: float = 1

    _factor: float = field(init=False, default=0.75)

    def propose(self) -> Proposal:
        low, high = self._factor, 1 / self._factor
        scale = self.rng.random_float(low, high)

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
