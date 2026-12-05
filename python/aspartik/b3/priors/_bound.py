from dataclasses import dataclass
from math import inf
from typing import Optional

from .. import Prior
from ..parameters import IntVector


@dataclass(slots=True)
class BoundInt(Prior):
    param: IntVector

    lower: Optional[int] = 0
    upper: Optional[int] = None

    def probability(self) -> float:
        if self.param.is_bound(self.lower, self.upper):
            return 0
        else:
            return -inf

    def is_changed(self) -> bool:
        return self.param.is_changed()
