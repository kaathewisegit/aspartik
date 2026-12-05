use pyo3::prelude::*;

use crate::parameters::{PyReal, PyRealVector};

#[derive(Debug)]
enum DistributionParam {
	Real(Py<PyReal>),
	Vector(Py<PyRealVector>),
	Other(Py<PyAny>),
}

impl DistributionParam {
	fn is_changed(&self, py: Python) -> PyResult<bool> {
		match self {
			Self::Real(param) => Ok(param.get().is_changed()),
			Self::Vector(param) => Ok(param.get().is_changed()),
			Self::Other(param) => param
				.bind(py)
				.call_method0("is_changed")?
				.extract(),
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
		} else {
			// `Root`/`MRCA`/etc
			DistributionParam::Other(obj.clone().unbind())
		};

		Ok(Self {
			param,
			distribution,
		})
	}

	fn probability(&self, py: Python) -> PyResult<f64> {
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
			DistributionParam::Other(param) => {
				let value = param.bind(py).extract::<f64>()?;
				let ln_pdf = distribution
					.call_method1("ln_pdf", (value,))?;
				ln_pdf.extract()
			}
		}
	}

	fn is_changed(&self, py: Python) -> PyResult<bool> {
		self.param.is_changed(py)
	}
}
