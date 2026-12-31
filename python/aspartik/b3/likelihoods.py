"""
Felsenstein's tree likelihood calculators.
"""

from .._aspartik_rust_impl._b3_rust_impl import (
    ClockLikelihood as ClockLikelihood,
    CompoundLikelihood as CompoundLikelihood,
    DNALikelihood as DNALikelihood,
    GammaLikelihood as GammaLikelihood,
    HeteroLikelihood as HeteroLikelihood,
    StateLikelihood as StateLikelihood,
)

type Likelihood = (
    ClockLikelihood
    | DNALikelihood
    | GammaLikelihood
    | CompoundLikelihood
    | HeteroLikelihood
    | StateLikelihood
)
