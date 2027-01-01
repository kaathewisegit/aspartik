#![allow(clippy::needless_range_loop)]

pub mod beast_eigen;
pub mod calculator;
pub mod callback;
pub mod likelihood;
pub mod mcmc;
pub mod operators;
pub mod parameters;
pub mod priors;
pub mod substitution;
mod transitions;

pub use transitions::Transitions;

pub use callback::PyCallback;

use pyo3::prelude::*;

pub use pymodule::STATE_PROTOCOL_VERSION;

#[pymodule(name = "_b3_rust_impl")]
pub mod pymodule {
	use super::*;

	#[pymodule_export]
	pub const STATE_PROTOCOL_VERSION: u32 = 19;

	#[pymodule_export]
	#[allow(unused_imports)]
	use crate::{
		calculator::CalculatorConfig,
		likelihood::{
			ClockLikelihood, CompoundLikelihood, DnaLikelihood,
			GammaLikelihood, HeteroLikelihood, StateLikelihood,
		},
		parameters::{
			MRCA, PyClassVector, PyDatedTree, PyIntVector, PyReal,
			PyRealVector, PyUndatedTree, Root,
		},
		substitution::{GTR, GenericSubstitution, HKY, JC, K80},
	};

	#[pymodule_export]
	use crate::{
		callback::{OperatorStats, TraceWriter},
		mcmc::Mcmc,
		operators::{
			ClassvecFlip, FixedHeightSPR, NNI, Proposal, SPR,
			ScaleEdge, SubtreeLeap,
		},
		priors::{
			BayesianSkyline, Biceps, BirthDeathSkyline, BoundInt,
			CgsSkyline, ConstantPopulation, ExponentialGrowth,
			MarkovChainDistribution, Monophyly, PyBound,
			PyDistribution, SymmetricDirichlet, Yule,
		},
	};

	#[pymodule_init]
	fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
		util::py_patch_module!(m);

		Ok(())
	}
}
