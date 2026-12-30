from typing import Protocol, runtime_checkable

from .._aspartik_rust_impl._b3_rust_impl import (
    MRCA as MRCA,
    ClassVector as ClassVector,
    DatedTree as DatedTree,
    IntVector as IntVector,
    Real as Real,
    RealVector as RealVector,
    Root as Root,
    UndatedTree as UndatedTree,
)
from ..data.tree import Internal as Internal, Leaf as Leaf

type Parameter = ClassVector | Real | RealVector | IntVector | DatedTree | UndatedTree


@runtime_checkable
class Scalable(Protocol):
    def scale(self, factor: float) -> int:
        """
        Scales all values of a parameter and returns the number of dimensions.
        """

        ...
