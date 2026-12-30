use anyhow::Result;
use data::tree::RootedTree;
use pyo3::prelude::*;
use rand::RngExt;

use super::Proposal;
use crate::parameters::{MutableTree, PyParameter, PyUndatedTree};
use rng::PyRng;

/// Nearest-neighbor interchange
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.operators", frozen)]
pub struct NNI {
	#[pyo3(get)]
	tree: Py<PyUndatedTree>,
	#[pyo3(get)]
	rng: Py<PyRng>,
	#[pyo3(get)]
	weight: f64,
}

#[pymethods]
impl NNI {
	#[new]
	#[pyo3(signature = (tree, rng, weight = 1.0))]
	fn new(tree: Py<PyUndatedTree>, rng: Py<PyRng>, weight: f64) -> Self {
		Self { tree, rng, weight }
	}

	fn propose(&self) -> Result<Proposal> {
		let tree = &mut *self.tree.get().write();
		let rng = &mut *self.rng.get().inner();

		let (node, parent) = tree.random_nonroot_internal(rng);
		let sibling = tree.other_child(parent, *node)?;
		let children = tree.children_of(node);
		let child = if rng.random_bool(0.5) {
			children[0]
		} else {
			children[1]
		};

		tree.swap_parents(child, sibling)?;

		// TODO: verify, the operator should be symmetric
		Ok(Proposal::hastings(0.0))
	}

	fn parameters(&self, py: Python) -> Vec<PyParameter> {
		vec![PyParameter::UndatedTree(self.tree.clone_ref(py))]
	}
}
