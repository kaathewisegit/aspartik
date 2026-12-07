use pyo3::{exceptions::PyTypeError, prelude::*};

use crate::parameters::{MRCA, PyReal, PyRealVector, Root};
use util::py_bail;

#[derive(Debug)]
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
	#[pyo3(get)]
	distribution: Py<PyAny>,
}

#[pymethods]
impl PyDistribution {
	#[new]
	fn new(
		obj: pyo3::Bound<'_, PyAny>,
		distribution: Py<PyAny>,
	) -> PyResult<Self> {
		let param = if let Ok(real) = obj.cast::<PyReal>() {
			DistributionParam::Real(real.clone().unbind())
		} else if let Ok(vector) = obj.cast::<PyRealVector>() {
			DistributionParam::Vector(vector.clone().unbind())
		} else if let Ok(root) = obj.cast::<Root>() {
			DistributionParam::Root(root.clone().unbind())
		} else if let Ok(mrca) = obj.cast::<MRCA>() {
			DistributionParam::Mrca(mrca.clone().unbind())
		} else {
			py_bail!(
				PyTypeError,
				"param must be Real, RealVector, Root, or MRCA, got {}",
				obj.get_type().name()?
			);
		};

		Ok(Self {
			param,
			distribution,
		})
	}

	pub(crate) fn probability(&self, py: Python) -> PyResult<f64> {
		let distribution = self.distribution.bind(py);

		match &self.param {
			DistributionParam::Real(param) => {
				let value = param.get().inner().value();
				let ln_pdf = distribution
					.call_method1("ln_pdf", (value,))?;
				ln_pdf.extract()
			}
			DistributionParam::Vector(param) => {
				let vector = param.get().inner();
				let mut out = 0.0;
				for &value in vector.iter() {
					let ln_pdf = distribution
						.call_method1(
							"ln_pdf",
							(value,),
						)?;
					out += ln_pdf.extract::<f64>()?;
				}
				Ok(out)
			}
			DistributionParam::Root(param) => {
				let value = param.get().__float__()?;
				let ln_pdf = distribution
					.call_method1("ln_pdf", (value,))?;
				ln_pdf.extract()
			}
			DistributionParam::Mrca(param) => {
				let value = param.get().__float__()?;
				let ln_pdf = distribution
					.call_method1("ln_pdf", (value,))?;
				ln_pdf.extract()
			}
		}
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.param.is_changed()
	}
}
