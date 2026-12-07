use pyo3::prelude::*;

use crate::parameters::{MRCA, PyReal, PyRealVector, Root};
use distributions::ContinuousDistribution;

#[derive(Debug, FromPyObject)]
enum DistributionParam {
	Real(Py<PyReal>),
	Vector(Py<PyRealVector>),
	Root(Py<Root>),
	Mrca(Py<MRCA>),
}

impl DistributionParam {
	pub(crate) fn is_changed(&self) -> bool {
		match self {
			Self::Real(param) => param.get().is_changed(),
			Self::Vector(param) => param.get().is_changed(),
			Self::Root(param) => param.get().is_changed(),
			Self::Mrca(param) => param.get().is_changed(),
		}
	}
}

/// Calculates prior probability of a real parameter according to a
/// distribution
///
/// Types which support the `__float__` protocol get converted automatically.
/// For `RealVector` the result is the combined probability of all dimensions.
#[derive(Debug)]
#[pyclass(name = "Distribution", module = "aspartik.b3.priors", frozen)]
pub struct PyDistribution {
	param: DistributionParam,
	distribution: ContinuousDistribution,
}

#[pymethods]
impl PyDistribution {
	#[new]
	fn new(
		obj: Bound<'_, PyAny>,
		distribution: ContinuousDistribution,
	) -> PyResult<Self> {
		let param = obj.extract()?;

		Ok(Self {
			param,
			distribution,
		})
	}

	pub(crate) fn probability(&self) -> PyResult<f64> {
		match &self.param {
			DistributionParam::Real(param) => Ok(self
				.distribution
				.ln_pdf(param.get().inner().value())),
			DistributionParam::Vector(param) => {
				let vector = param.get().inner();
				let mut out = 0.0;
				for &value in vector.iter() {
					out += self.distribution.ln_pdf(value);
				}
				Ok(out)
			}
			DistributionParam::Root(param) => Ok(self
				.distribution
				.ln_pdf(param.get().__float__()?)),
			DistributionParam::Mrca(param) => Ok(self
				.distribution
				.ln_pdf(param.get().__float__()?)),
		}
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.param.is_changed()
	}
}
