use anyhow::Result;
use pyo3::{conversion::FromPyObject, prelude::*};

use util::atomic::MonotonicF64;

mod bdsky;
mod biceps;
mod bound;
mod cgs;
mod coalescent;
mod dirichlet;
mod distribution;
mod mcd;
mod monophyly;
mod skyline;
mod yule;

pub use bdsky::BirthDeathSkyline;
pub use biceps::Biceps;
pub use bound::{BoundInt, PyBound};
pub use cgs::CgsSkyline;
pub use coalescent::{ConstantPopulation, ExponentialGrowth};
pub use dirichlet::SymmetricDirichlet;
pub use distribution::PyDistribution;
pub use mcd::MarkovChainDistribution;
pub use monophyly::Monophyly;
pub use skyline::BayesianSkyline;
pub use yule::Yule;

/// A prior implemented in Rust
#[derive(Debug, FromPyObject)]
pub enum Prior {
	Biceps(Py<Biceps>),
	CgsSkyline(Py<CgsSkyline>),
	BirthDeathSkyline(Py<BirthDeathSkyline>),
	Bound(Py<PyBound>),
	BoundInt(Py<BoundInt>),
	ConstantPopulation(Py<ConstantPopulation>),
	ExponentialGrowth(Py<ExponentialGrowth>),
	SymmetricDirichlet(Py<SymmetricDirichlet>),
	Distribution(Py<PyDistribution>),
	MarkovChainDistribution(Py<MarkovChainDistribution>),
	Monophyly(Py<Monophyly>),
	BayesianSkyline(Py<BayesianSkyline>),
	Yule(Py<Yule>),
}

impl Prior {
	pub(crate) fn probability(&self) -> Result<f64> {
		match self {
			Self::Biceps(prior) => prior.get().probability(),
			Self::CgsSkyline(prior) => prior.get().probability(),
			Self::BirthDeathSkyline(prior) => {
				prior.get().probability()
			}
			Self::Bound(prior) => Ok(prior.get().probability()),
			Self::BoundInt(prior) => Ok(prior.get().probability()),
			Self::ConstantPopulation(prior) => {
				prior.get().probability()
			}
			Self::ExponentialGrowth(prior) => {
				prior.get().probability()
			}
			Self::SymmetricDirichlet(prior) => {
				Ok(prior.get().probability())
			}
			Self::Distribution(prior) => {
				Ok(prior.get().probability()?)
			}
			Self::MarkovChainDistribution(prior) => {
				Ok(prior.get().probability())
			}
			Self::Monophyly(prior) => prior.get().probability(),
			Self::BayesianSkyline(prior) => {
				prior.get().probability()
			}
			Self::Yule(prior) => prior.get().probability(),
		}
	}

	pub(crate) fn is_changed(&self) -> bool {
		match self {
			Self::Biceps(prior) => prior.get().is_changed(),
			Self::CgsSkyline(prior) => prior.get().is_changed(),
			Self::BirthDeathSkyline(prior) => {
				prior.get().is_changed()
			}
			Self::Bound(prior) => prior.get().is_changed(),
			Self::BoundInt(prior) => prior.get().is_changed(),
			Self::ConstantPopulation(prior) => {
				prior.get().is_changed()
			}
			Self::ExponentialGrowth(prior) => {
				prior.get().is_changed()
			}
			Self::SymmetricDirichlet(prior) => {
				prior.get().is_changed()
			}
			Self::Distribution(prior) => prior.get().is_changed(),
			Self::MarkovChainDistribution(prior) => {
				prior.get().is_changed()
			}
			Self::Monophyly(prior) => prior.get().is_changed(),
			Self::BayesianSkyline(prior) => {
				prior.get().is_changed()
			}
			Self::Yule(prior) => prior.get().is_changed(),
		}
	}

	pub(crate) fn accept(&self) -> Result<()> {
		match self {
			Self::Biceps(prior) => {
				prior.get().accept();
				Ok(())
			}
			Self::CgsSkyline(prior) => {
				prior.get().accept();
				Ok(())
			}
			Self::ConstantPopulation(prior) => {
				prior.get().accept();
				Ok(())
			}
			Self::ExponentialGrowth(prior) => {
				prior.get().accept();
				Ok(())
			}
			Self::BayesianSkyline(prior) => {
				prior.get().accept();
				Ok(())
			}
			_ => Ok(()),
		}
	}

	pub(crate) fn reject(&self) -> Result<()> {
		match self {
			Self::Biceps(prior) => {
				prior.get().reject();
				Ok(())
			}
			Self::CgsSkyline(prior) => {
				prior.get().reject();
				Ok(())
			}
			Self::ConstantPopulation(prior) => {
				prior.get().reject();
				Ok(())
			}
			Self::ExponentialGrowth(prior) => {
				prior.get().reject();
				Ok(())
			}
			Self::BayesianSkyline(prior) => {
				prior.get().reject();
				Ok(())
			}
			_ => Ok(()),
		}
	}
}

pub struct PyPrior {
	prior: Prior,
	inner: Py<PyAny>,

	last: MonotonicF64,
	cache: MonotonicF64,
}

impl PyPrior {
	pub fn clone_ref(&self, py: Python) -> Py<PyAny> {
		self.inner.clone_ref(py)
	}

	pub fn probability(&self) -> Result<f64> {
		let is_changed = self.prior.is_changed();

		let out = if is_changed {
			let new_probability = self.prior.probability()?;
			self.last.store(new_probability);
			new_probability
		} else {
			self.last.store(self.cache.load());
			self.cache.load()
		};

		Ok(out)
	}

	pub fn accept(&self) -> Result<()> {
		self.cache.store(self.last.load());
		self.prior.accept()
	}

	pub fn reject(&self) -> Result<()> {
		self.prior.reject()
	}

	pub fn into_inner(self) -> Prior {
		self.prior
	}
}

impl<'py> FromPyObject<'_, 'py> for PyPrior {
	type Error = PyErr;

	fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
		let prior: Prior = obj.extract()?;
		let cache = prior.probability()?;

		Ok(Self {
			prior,
			inner: obj.to_owned().unbind(),

			cache: cache.into(),
			last: f64::NAN.into(),
		})
	}
}
