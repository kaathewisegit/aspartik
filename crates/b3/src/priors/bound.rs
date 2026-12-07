use pyo3::prelude::*;

use crate::parameters::{Parameter, PyIntVector, PyReal, PyRealVector};

#[derive(Debug)]
enum BoundParam {
	Real(Py<PyReal>),
	Vector(Py<PyRealVector>),
}

impl BoundParam {
	pub(crate) fn is_changed(&self) -> bool {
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

	pub(crate) fn probability(&self) -> f64 {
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

	pub(crate) fn is_changed(&self) -> bool {
		self.param.is_changed()
	}
}

/// Puts limits on the value of an integer-vector parameter
///
/// See [`PyBound`] for details.
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.priors", frozen)]
pub struct BoundInt {
	param: Py<PyIntVector>,
	#[pyo3(get)]
	lower: Option<i64>,
	#[pyo3(get)]
	upper: Option<i64>,
}

#[pymethods]
impl BoundInt {
	#[new]
	#[pyo3(signature = (param, lower = Some(0), upper = None))]
	fn new(
		param: Py<PyIntVector>,
		lower: Option<i64>,
		upper: Option<i64>,
	) -> Self {
		Self {
			param,
			lower,
			upper,
		}
	}

	pub(crate) fn probability(&self) -> f64 {
		let vector = self.param.get().inner();
		let is_bound = vector.iter().all(|&value| {
			self.lower.is_none_or(|lower| value >= lower)
				&& self.upper.is_none_or(|upper| value < upper)
		});

		if is_bound { 0.0 } else { f64::NEG_INFINITY }
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.param.get().inner().is_changed()
	}
}
