use pyo3::{PyResult, exceptions::PyValueError, prelude::*};

use super::{Node, PyDatedTree};
use data::tree::{Internal, RootedTree};
use util::py_bail;

/// Reference to the root node of a tree
#[pyclass(module = "aspartik.phylo.parameters", frozen)]
pub struct Root {
	tree: Py<PyDatedTree>,
}

#[pymethods]
impl Root {
	#[new]
	fn new(tree: Py<PyDatedTree>) -> Self {
		Self { tree }
	}

	pub fn __float__(&self) -> PyResult<f64> {
		let tree = self.tree.get();
		let root = tree.inner().root();
		Ok(tree.inner().height_of(root.into()))
	}

	pub fn is_changed(&self) -> bool {
		self.tree.get().is_changed()
	}
}

/// Reference to the most recent common ancestor of a set of nodes
#[pyclass(module = "aspartik.phylo.parameters", frozen)]
pub struct MRCA {
	tree: Py<PyDatedTree>,
	nodes: Vec<Node>,
}

#[pymethods]
impl MRCA {
	#[new]
	fn new(tree: Py<PyDatedTree>, nodes: Vec<Node>) -> PyResult<Self> {
		if nodes.len() < 2 {
			py_bail!(
				PyValueError,
				"MRCA requires at least two nodes, got {}",
				nodes.len()
			);
		}
		Ok(Self { tree, nodes })
	}

	fn mrca(&self) -> Internal {
		let tree = self.tree.get();
		let mut out = tree.inner().mrca(self.nodes[0], self.nodes[1]);
		for &node in &self.nodes[2..] {
			out = tree.inner().mrca(out.into(), node);
		}
		out
	}

	pub fn __float__(&self) -> PyResult<f64> {
		let tree = self.tree.get();
		let mrca = self.mrca();
		Ok(tree.inner().height_of(mrca.into()))
	}

	pub fn is_changed(&self) -> bool {
		self.tree.get().is_changed()
	}
}
