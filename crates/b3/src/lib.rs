#![allow(clippy::needless_range_loop)]

pub mod callback;
pub mod mcmc;
pub mod operators;
pub mod priors;

pub use callback::PyCallback;

use pyo3::prelude::*;

pub use pymodule::STATE_PROTOCOL_VERSION;

#[pymodule(name = "_b3_rust_impl")]
pub mod pymodule {
	use super::*;
	#[allow(unused_imports)]
	use phylo::{
		calculator::CalculatorConfig,
		clock::PyClock,
		likelihood::{
			CompoundLikelihood, DnaLikelihood, GammaLikelihood,
			HeteroLikelihood, StateLikelihood,
		},
		parameters::{
			MRCA, PyClassVector, PyDatedTree, PyIntVector, PyReal,
			PyRealVector, Root,
		},
		substitution::{GTR, GenericSubstitution, HKY, JC, K80},
	};

	#[pymodule_export]
	pub const STATE_PROTOCOL_VERSION: u32 = 19;

	#[pymodule_export]
	use crate::{
		callback::{OperatorStats, TraceWriter},
		mcmc::Mcmc,
		operators::{
			ClassvecFlip, FixedHeightSPR, Proposal, SubtreeLeap,
		},
		priors::{
			BayesianSkyline, Biceps, BirthDeathSkyline, BoundInt,
			ConstantPopulation, ExponentialGrowth,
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
