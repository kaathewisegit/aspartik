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

		for &(node, height) in intervals.state().iter().skip(1) {
			let delta = height - last_height;

			let num_combinations =
				(num_lineages * (num_lineages - 1.0)) / 2.0;
			r_i += num_combinations * delta;

			if tree.is_internal(node) {
				q_i *= num_combinations;
				num_coalescents += 1;
				num_lineages -= 1.0;
			} else {
				num_lineages += 1.0;
			}

			if num_coalescents >= 30 || node == *root {
				let beta_r = beta + r_i;
				let a_sum = alpha + f64::from(num_coalescents)
					- 1.0;
				let mean = beta_r / a_sum;

				out += log_gamma_ratio(alpha, num_coalescents);
				out += alpha * beta.ln();
				out -= (a_sum + 1.0) * beta_r.ln();
				out += q_i.ln();

				num_coalescents = 0;
				r_i = 0.0;
				q_i = 1.0;

				beta = mean * (alpha - 1.0);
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

	/// Returns a tuple of `(heights, population_sizes)` lists
	///
	/// `heights` contains the end of each node group (so the final one is
	/// `tree.height_of(tree.root)`).  And `population_sizes` is the
	/// smoothed population size of that interval.
	fn intervals(&self) -> (Vec<f64>, Vec<f64>) {
		// This is mostly a copy-paste of `probability`, so it has to be
		// kept in sync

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
		let mut heights = Vec::new();
		let mut sizes = Vec::new();

		let mut last_height = intervals.state()[0].1;
		let mut num_lineages = 1.0;
		let mut num_coalescents = 0u32;
		let mut r_i = 0.0;

		for &(node, height) in intervals.state().iter().skip(1) {
			let delta = height - last_height;

			let num_combinations =
				(num_lineages * (num_lineages - 1.0)) / 2.0;
			r_i += num_combinations * delta;

			if tree.is_internal(node) {
				num_coalescents += 1;
				num_lineages -= 1.0;
			} else {
				num_lineages += 1.0;
			}

			if num_coalescents >= 30 || node == *root {
				let beta_r = beta + r_i;
				let a_sum = alpha + f64::from(num_coalescents)
					- 1.0;

				heights.push(height);
				sizes.push(beta_r / a_sum);

				num_coalescents = 0;
				r_i = 0.0;

				beta = (beta_r / a_sum) * (alpha - 1.0);
			}

			last_height = height;
		}

		(heights, sizes)
	}
}

fn log_gamma_ratio(base: f64, count: u32) -> f64 {
	(0..count).map(|count| (base + f64::from(count)).ln()).sum()
}
