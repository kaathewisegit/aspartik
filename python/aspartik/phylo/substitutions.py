from .._aspartik_rust_impl._phylo_rust_impl import (
    GTR as GTR,
    HKY as HKY,
    JC as JC,
    K80 as K80,
    GenericSubstitution as GenericSubstitution,
)

type Substitution4 = JC | K80 | HKY | GTR
