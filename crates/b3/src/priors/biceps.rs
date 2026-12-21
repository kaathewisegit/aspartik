use anyhow::Result;
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::coalescent::Intervals;
use data::tree::RootedTree;
use phylo::parameters::{PyDatedTree, PyReal};

#[derive(Debug)]
#[pyclass(module = "aspartik.b3.priors", name = "BICEPS", frozen)]
pub struct Biceps {
	#[pyo3(get)]
	tree: Py<PyDatedTree>,
	#[pyo3(get)]
	population_shape: Py<PyReal>,
	#[pyo3(get)]
	population_mean: Py<PyReal>,

	intervals: Mutex<Intervals>,
}

#[pymethods]
impl Biceps {
	#[new]
	fn new(
		tree: Py<PyDatedTree>,
		population_shape: Py<PyReal>,
		population_mean: Py<PyReal>,
	) -> Result<Self> {
		let intervals = Intervals::new(&tree.get().inner());

		Ok(Self {
			tree,
			population_shape,
			population_mean,
			intervals,
		})
	}

	#[allow(unused)]
	pub(crate) fn probability(&self) -> Result<f64> {
		let intervals = &mut *self.intervals.lock();
		let tree = &*self.tree.get().inner();
		let population_shape =
			self.population_shape.get().inner().value();
		let population_mean =
			self.population_mean.get().inner().value();

		let alpha = population_shape;
		let mut beta = population_mean * (alpha - 1.0);

		intervals.update(tree);

		let root = tree.root();

		let mut out = 0.0;
		let mut last_height = intervals.state()[0].1;
		let mut num_lineages = 1.0;

		// number of coalescence events in the current interval
		let mut num_coalescents = 0u32;
		let mut r_i = 0.0;
		let mut q_i = 1.0;

		// duplicated from coalescent::calculate
		for &(node, height) in intervals.state().iter().skip(1) {
			let delta = height - last_height;

			let num_combinations =
				(num_lineages * num_lineages - 1.0) / 2.0;
			r_i += num_combinations * delta;

			if tree.is_internal(node) {
				q_i *= num_combinations;
				num_coalescents += 1;
				num_lineages -= 1.0;
			} else {
				num_lineages += 1.0;
			}

			if num_coalescents > 30 || node == *root {
				let mean = beta * r_i
					/ (alpha + f64::from(num_coalescents)
						- 1.0);
				beta = mean * (alpha - 1.0);

				// TODO: out

				num_coalescents = 0;
				r_i = 0.0;
				q_i = 1.0;
			}

			last_height = height;
		}

		Ok(out)
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.tree.get().is_changed()
			|| self.population_shape.get().is_changed()
			|| self.population_mean.get().is_changed()
	}

	pub(crate) fn accept(&self) {
		self.intervals.lock().accept();
	}

	pub(crate) fn reject(&self) {
		self.intervals.lock().reject();
	}
}
