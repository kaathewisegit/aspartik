from dataclasses import dataclass, field
from math import log

from aspartik.phylo.parameters import DatedTree, Parameter, Real

from ...rng import RNG
from .. import Operator, Proposal, TunableOperator


@dataclass(slots=True)
class UpDown(Operator, TunableOperator):
    """
    Scales `up` by factor and `down` by inverse factor on each step

    The scaling factor is drawn uniformly between `factor` and `1 / factor`, so
    it can be both more and less than 1.  Thus `up` can sometimes be scaled
    down (and so `down` would be scaled up on those steps).

    This operator is analogous to BEAST's UpDownOperator, except it only works
    on parameters of type `Real` and `DatedTree`.
    """

    up: Real | DatedTree
    """The parameter to scale up."""
    down: Real | DatedTree
    """The parameter to scale down."""
    rng: RNG
    weight: float = 1

    _factor: float = field(init=False, default=0.75)

    def propose(self) -> Proposal:
        low, high = self._factor, 1 / self._factor
        scale = self.rng.random_float(low, high)

        try:
            num_scaling_up = self.up.scale(scale)
            num_scaling_down = self.down.scale(1 / scale)
        except Exception:
            return Proposal.Abort()

        ratio = log(scale) * (num_scaling_up - num_scaling_down - 2)
        return Proposal.Hastings(ratio)

    def parameters(self) -> list[Parameter]:
        return [self.up, self.down]

    def set_tuning(self, parameter: float) -> None:
        self._factor = parameter

    def get_tuning(self) -> float:
        return self._factor
