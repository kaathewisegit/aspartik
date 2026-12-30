use anyhow::Result;
use data::tree::RootedTree;
use pyo3::prelude::*;
use rand::seq::IteratorRandom;

use super::Proposal;
use crate::parameters::{MutableTree, PyDatedTree, PyParameter};
use rng::PyRng;

/// Fixed height subtree and regraft move.
///
/// This operator was described in [Hoehna et al 2008][l], section 3.2.7.  The
/// move selects a random node `i` and its parent `i_parent`.  It then selects a
/// random edge whose height overlaps with the height of `i_parent`.  `i_parent`
/// is spliced into the middle of this edge.
///
/// This operator is analogous to BEAST's
/// `FixedHeightSubtreePruneRegraftOperator`.
///
/// [l]: https://alexeidrummond.org/assets/publications/2008-hoehna-evalution.pdf
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.operators", frozen)]
pub struct FixedHeightSPR {
	#[pyo3(get)]
	tree: Py<PyDatedTree>,
	#[pyo3(get)]
	rng: Py<PyRng>,
	#[pyo3(get)]
	weight: f64,
}

#[pymethods]
impl FixedHeightSPR {
	#[new]
	#[pyo3(signature = (tree, rng, weight = 1.0))]
	fn new(
		tree: Py<PyDatedTree>,
		rng: Py<PyRng>,
		weight: f64,
	) -> Result<Self> {
		Ok(Self { tree, rng, weight })
	}

	fn propose(&self) -> Result<Proposal> {
		let tree = &mut *self.tree.get().write();
		let rng = &mut *self.rng.get().inner();

		let root = tree.root();

		let mut node = tree.random_node(rng);
		let mut parent = tree.parent_of(node);
		while node == *root || parent.is_none_or(|p| p == root) {
			node = tree.random_node(rng);
			parent = tree.parent_of(node);
		}
		let parent = parent.unwrap();

		let parent_height = tree.height_of(*parent);

		// random node whose parent edge intersects `parent_height`
		let other = tree
			.nodes()
			.filter(|&node| {
				if tree.height_of(node) >= parent_height {
					return false;
				}
				let Some(parent) = tree.parent_of(node) else {
					return false;
				};
				tree.height_of(*parent) > parent_height
			})
			.choose(rng);

		let Some(other) = other else {
			return Ok(Proposal::abort());
		};

		tree.spr(node, other)?;

		Ok(Proposal::hastings(0.0))
	}

	fn parameters(&self, py: Python) -> Vec<PyParameter> {
		vec![PyParameter::DatedTree(self.tree.clone_ref(py))]
	}
}
