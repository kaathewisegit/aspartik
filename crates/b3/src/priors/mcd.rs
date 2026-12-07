use computare_distributions::{Continuous, Gamma};
use pyo3::prelude::*;

use crate::parameters::PyRealVector;

/// Markov chain distribution over a vector
///
/// The first value gets an improper uniform prior and each later value gets a
/// gamma prior with mean equal to the previous value.
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.priors", frozen)]
pub struct MarkovChainDistribution {
	param: Py<PyRealVector>,
	#[pyo3(get)]
	shape: f64,
}

#[pymethods]
impl MarkovChainDistribution {
	#[new]
	#[pyo3(signature = (param, shape = 1.0))]
	fn new(param: Py<PyRealVector>, shape: f64) -> Self {
		Self { param, shape }
	}

	pub(crate) fn probability(&self) -> f64 {
		let values = self.param.get().inner();

		let mut out = -values[0].ln();

		for i in 1..values.len() {
			let mean = values[i - 1];
			let x = values[i];
			let scale = mean / self.shape;

			out += Gamma::new(self.shape, scale).ln_pdf(x);
		}

		out
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.param.get().is_changed()
	}
}
