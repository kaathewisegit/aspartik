#![allow(clippy::needless_range_loop)]

pub mod beast_eigen;
pub mod calculator;
pub mod callback;
pub mod clock;
pub mod likelihood;
pub mod mcmc;
pub mod operators;
pub mod parameters;
pub mod priors;
mod sk_slice_buf;
pub mod substitution;
mod transitions;

pub use callback::PyCallback;
pub use sk_slice_buf::SkSliceBuf;
pub use transitions::Transitions;

use pyo3::prelude::*;

pub use pymodule::STATE_PROTOCOL_VERSION;

#[pymodule(name = "_b3_rust_impl")]
pub mod pymodule {
	use super::*;

	#[pymodule_export]
	pub const STATE_PROTOCOL_VERSION: u32 = 19;

	#[pymodule_export]
	use crate::{
		calculator::CalculatorConfig,
		callback::{OperatorStats, TraceWriter},
		clock::PyClock,
		likelihood::{
			CompoundLikelihood, DnaLikelihood, GammaLikelihood,
			HeteroLikelihood, StateLikelihood,
		},
		mcmc::Mcmc,
		operators::{
			ClassvecFlip, FixedHeightSPR, Proposal, SubtreeLeap,
		},
		parameters::{
			Internal, Leaf, MRCA, PyClassVector, PyDatedTree,
			PyIntVector, PyReal, PyRealVector, Root,
		},
		priors::{
			BayesianSkyline, BirthDeathSkyline, BoundInt,
			ConstantPopulation, ExponentialGrowth,
			MarkovChainDistribution, Monophyly, PyBound,
			PyDistribution, SymmetricDirichlet, Yule,
		},
		substitution::{GTR, GenericSubstitution, HKY, JC, K80},
	};

	#[pymodule_init]
	fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
		util::py_patch_module!(m);

		Ok(())
	}
}
