from dataclasses import dataclass, field
from math import log

from aspartik.phylo.parameters import DatedTree, Parameter

from ...rng import RNG
from .. import Operator, Proposal, TunableOperator


@dataclass(slots=True)
class TreeScale(Operator, TunableOperator):
    """Scales the age of the entire tree

    This parameter is analogous to BEAST2's `ScaleOperator` when it's used on a
    tree.  It will scale all internal nodes by a scale drawn uniformly between
    `factor` and `1 / factor`.
    """

    tree: DatedTree
    """The tree to scale."""
    rng: RNG
    weight: float = 1

    _factor: float = field(init=False, default=0.75)

    def propose(self) -> Proposal:
        tree = self.tree
        rng = self.rng

        low, high = self._factor, 1 / self._factor
        scale = rng.random_float(low, high)

        try:
            tree.scale(scale)
        except Exception:
            return Proposal.Abort()

        ratio = log(scale) * (tree.num_internals - 2)
        return Proposal.Hastings(ratio)

    def parameters(self) -> list[Parameter]:
        return [self.tree]

    def set_tuning(self, parameter: float) -> None:
        self._factor = parameter

    def get_tuning(self) -> float:
        return self._factor
