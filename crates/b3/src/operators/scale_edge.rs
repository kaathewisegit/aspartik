use pyo3::prelude::*;
use rand::RngExt;

use super::Proposal;
use crate::parameters::{MutableTree, PyParameter, PyUndatedTree};
use rng::PyRng;
use util::atomic::MonotonicF64;

/// Scales the length of a single edge
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.operators", frozen)]
pub struct ScaleEdge {
	#[pyo3(get)]
	tree: Py<PyUndatedTree>,
	#[pyo3(get)]
	rng: Py<PyRng>,
	#[pyo3(get)]
	weight: f64,

	factor: MonotonicF64,
}

#[pymethods]
impl ScaleEdge {
	#[new]
	fn new(tree: Py<PyUndatedTree>, rng: Py<PyRng>, weight: f64) -> Self {
		Self {
			tree,
			rng,
			weight,
			factor: 0.75.into(),
		}
	}

	fn set_tuning(&self, parameter: f64) {
		self.factor.store(parameter);
	}

	fn get_tuning(&self) -> f64 {
		self.factor.load()
	}

	fn propose(&self) -> Proposal {
		let tree = &mut *self.tree.get().write();
		let rng = &mut *self.rng.get().inner();

		let factor = self.factor.load();
		let scale = rng.random_range(factor..1.0 / factor);

		let (node, _) = tree.random_nonroot_node(rng);
		let length = tree.edge_length(node.0);
		tree.set_length(node, length * scale);

		Proposal::hastings(scale.ln())
	}

	fn parameters(&self, py: Python) -> Vec<PyParameter> {
		vec![PyParameter::UndatedTree(self.tree.clone_ref(py))]
	}
}
