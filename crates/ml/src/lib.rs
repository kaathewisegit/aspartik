use pyo3::prelude::*;

mod estimator;
mod operators;

#[pymodule(name = "_ml_rust_impl")]
pub mod pymodule {
	use super::*;

	#[pymodule_init]
	fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
		::util::py_patch_module!(m);

		Ok(())
	}
}
