#![allow(clippy::needless_range_loop)]

pub mod beast_eigen;
pub mod calculator;
pub mod clock;
pub mod likelihood;
pub mod parameters;
pub mod substitution;
mod transitions;

pub use transitions::Transitions;

use pyo3::prelude::*;

#[pymodule(name = "_phylo_rust_impl")]
pub mod pymodule {
	use super::*;

	#[pymodule_export]
	use crate::{
		calculator::CalculatorConfig,
		clock::PyClock,
		likelihood::{
			CompoundLikelihood, DnaLikelihood, GammaLikelihood,
			HeteroLikelihood, StateLikelihood,
		},
		parameters::{
			Internal, Leaf, MRCA, PyClassVector, PyDatedTree,
			PyIntVector, PyReal, PyRealVector, Root,
		},
		substitution::{GTR, GenericSubstitution, HKY, JC, K80},
	};

	#[pymodule_init]
	fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
		util::py_patch_module!(m);

		Ok(())
	}
}
