use pyo3::prelude::*;

use crate::parameters::{PyReal, PyRealVector};

#[derive(Debug)]
enum BoundParam {
	Real(Py<PyReal>),
	Vector(Py<PyRealVector>),
}

impl BoundParam {
	fn is_changed(&self) -> bool {
		match self {
			Self::Real(param) => param.get().is_changed(),
			Self::Vector(param) => param.get().is_changed(),
		}
	}
}

/// Puts limits on the value of a parameter
///
/// This prior serves the same purpose as the `lower` and `upper` attributes on
/// BEAST parameters.  It will return `1` if all dimensions of the parameter
/// lie within `[lower, upper)` or cancel the proposal by returning negative
/// infinity otherwise.
///
/// Due to how the internals of `b3` work, these priors should be first in the
/// `priors` list in `run`, to avoid calculating other priors and likelihood if
/// the bounds aren't satisfied.
#[derive(Debug)]
#[pyclass(name = "Bound", module = "aspartik.b3.priors", frozen)]
pub struct PyBound {
	param: BoundParam,
	#[pyo3(get)]
	lower: f64,
	#[pyo3(get)]
	upper: f64,
}

#[pymethods]
impl PyBound {
	#[new]
	#[pyo3(signature = (obj, lower = 0.0, upper = f64::INFINITY))]
	fn new(
		obj: pyo3::Bound<'_, PyAny>,
		lower: f64,
		upper: f64,
	) -> PyResult<Self> {
		let param = if let Ok(real) = obj.cast::<PyReal>() {
			BoundParam::Real(real.clone().unbind())
		} else if let Ok(vector) = obj.cast::<PyRealVector>() {
			BoundParam::Vector(vector.clone().unbind())
		} else {
			return Err(pyo3::exceptions::PyTypeError::new_err(
				"param must be Real or RealVector",
			));
		};

		Ok(Self {
			param,
			lower,
			upper,
		})
	}

	fn probability(&self) -> f64 {
		match &self.param {
			BoundParam::Real(param) => {
				let value = param.get().inner().value();
				if self.lower <= value && value < self.upper {
					0.0
				} else {
					f64::NEG_INFINITY
				}
			}
			BoundParam::Vector(param) => {
				let vector = param.get().inner();
				if vector.iter().all(|&v| {
					self.lower <= v && v < self.upper
				}) {
					0.0
				} else {
					f64::NEG_INFINITY
				}
			}
		}
	}

	fn is_changed(&self) -> bool {
		self.param.is_changed()
	}
}
