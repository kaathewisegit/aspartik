use anyhow::{Result, ensure};
use data::tree::{Postorder, RootedTree};
use pyo3::prelude::*;

use super::Proposal;
use crate::parameters::{MutableTree, PyParameter, PyUndatedTree, UndatedTree};
use rng::PyRng;

/// Subtree prune and regraft move.
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.operators", frozen)]
pub struct SPR {
	#[pyo3(get)]
	tree: Py<PyUndatedTree>,
	#[pyo3(get)]
	rng: Py<PyRng>,
	#[pyo3(get)]
	weight: f64,
}

#[pymethods]
impl SPR {
	#[new]
	#[pyo3(signature = (tree, rng, weight = 1.0))]
	fn new(
		tree: Py<PyUndatedTree>,
		rng: Py<PyRng>,
		weight: f64,
	) -> Result<Self> {
		ensure!(
			tree.get().num_internals() >= 3,
			"the tree must have at least 3 internal nodes"
		);
		Ok(Self { tree, rng, weight })
	}

	fn propose(&self) -> Result<Proposal> {
		let tree = &mut *self.tree.get().write();
		let rng = &mut *self.rng.get().inner();

		let (mut internal, mut parent) =
			tree.random_nonroot_internal(rng);
		while internal == tree.root()
			|| tree.parent_of(*parent).is_none()
		{
			(internal, parent) = tree.random_nonroot_internal(rng);
		}
		let grandparent = tree.parent_of(*parent).unwrap();
		let sibling = tree.other_child(parent, *internal)?;

		let (dst, dst_parent) = tree.random_nonroot_node(rng);

		if dst == *internal
			|| dst == *parent
			|| dst_parent == parent
			|| tree.is_descendant(dst, internal)
		{
			return Ok(Proposal::abort());
		}

		let forward_sources = source_choices(tree);
		let subtree_size = Postorder::new(tree, *internal).count();
		let forward_destinations =
			tree.num_nodes() as usize - subtree_size - 3;

		tree.replace_child(grandparent, *parent, sibling)?;
		tree.replace_child(dst_parent, dst, *parent)?;
		tree.replace_child(parent, sibling, dst)?;

		let reverse_sources = source_choices(tree);
		let reverse_destinations =
			tree.num_nodes() as usize - subtree_size - 3;

		let ratio = (forward_sources * forward_destinations) as f64
			/ (reverse_sources * reverse_destinations) as f64;
		// TODO: verify
		Ok(Proposal::hastings(ratio.ln()))
	}

	fn parameters(&self, py: Python) -> Vec<PyParameter> {
		vec![PyParameter::UndatedTree(self.tree.clone_ref(py))]
	}
}

fn source_choices(tree: &UndatedTree) -> usize {
	let root = tree.root();
	let mut out = tree.num_internals() as usize - 1;

	for child in tree.children_of(root) {
		out -= usize::from(tree.is_internal(child));
	}

	out
}
