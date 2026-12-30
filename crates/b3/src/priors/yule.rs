use anyhow::Result;
use pyo3::prelude::*;

use data::tree::RootedTree;
use phylo::parameters::{MutableTree, PyDatedTree, PyReal};

/// Uncalibrated Yule birth-rate model
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.priors", frozen)]
pub struct Yule {
	#[pyo3(get)]
	tree: Py<PyDatedTree>,
	#[pyo3(get)]
	birth_rate: Py<PyReal>,
}

#[pymethods]
impl Yule {
	#[new]
	fn new(tree: Py<PyDatedTree>, birth_rate: Py<PyReal>) -> Self {
		Self { tree, birth_rate }
	}

	pub(crate) fn probability(&self) -> Result<f64> {
		let tree = self.tree.get().read();
		let rate = self.birth_rate.get().read().value();
		let root = tree.root();

		let mut out = f64::from(tree.num_internals()) * rate.ln();

		for internal in tree.internals() {
			let diff = -rate * tree.height_of(*internal);

			out += diff;
			if internal == root {
				out += diff;
			}
		}

		Ok(out)
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.tree.get().is_changed()
			|| self.birth_rate.get().is_changed()
	}
}
