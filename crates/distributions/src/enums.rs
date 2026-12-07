use crate::{
	Beta, Exponential, Gamma, InverseGamma, Laplace, LogNormal, Normal,
	Uniform,
};
use pyo3::{exceptions::PyTypeError, prelude::*};

#[derive(Clone, Copy, Debug)]
pub enum ContinuousDistribution {
	Beta(computare_distributions::Beta),
	Exponential(computare_distributions::Exponential),
	Gamma(computare_distributions::Gamma),
	InverseGamma(computare_distributions::InverseGamma),
	Laplace(computare_distributions::Laplace),
	LogNormal(computare_distributions::LogNormal),
	Normal(computare_distributions::Normal),
	Uniform(computare_distributions::Uniform),
}

impl ContinuousDistribution {
	pub fn ln_pdf(&self, x: f64) -> f64 {
		use computare_distributions::Continuous;

		match self {
			Self::Beta(dist) => dist.ln_pdf(x),
			Self::Exponential(dist) => dist.ln_pdf(x),
			Self::Gamma(dist) => dist.ln_pdf(x),
			Self::InverseGamma(dist) => dist.ln_pdf(x),
			Self::Laplace(dist) => dist.ln_pdf(x),
			Self::LogNormal(dist) => dist.ln_pdf(x),
			Self::Normal(dist) => dist.ln_pdf(x),
			Self::Uniform(dist) => dist.ln_pdf(x),
		}
	}
}

impl FromPyObject<'_, '_> for ContinuousDistribution {
	type Error = PyErr;

	fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
		let py = ob.py();

		macro_rules! make {
			($class:ident) => {
				if let Ok(dist) = ob.cast::<$class>() {
					return Ok(Self::$class(
						dist.borrow().make(py)?,
					));
				}
			};
		}

		make!(Beta);
		make!(Exponential);
		make!(Gamma);
		make!(InverseGamma);
		make!(Laplace);
		make!(LogNormal);
		make!(Normal);
		make!(Uniform);

		Err(PyTypeError::new_err("expected a continuous distribution"))
	}
}
