use anyhow::Result;
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::coalescent::{Intervals, group_bins};
use crate::parameters::{PyDatedTree, PyReal};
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
		let intervals = Intervals::new(&tree.get().read());

		Ok(Self {
			tree,
			population_shape,
			population_mean,
			intervals,
		})
	}

	pub(crate) fn probability(&self) -> Result<f64> {
		let intervals = &mut *self.intervals.lock();
		let tree = &*self.tree.get().read();
		let population_shape =
			self.population_shape.get().read().value();
		let population_mean = self.population_mean.get().read().value();

		let alpha = population_shape;
		let mut beta = population_mean * (alpha - 1.0);

		intervals.update(tree);

		let mut out = 0.0;
		let mut q_i = 1.0_f64;
		let mut finish_interval =
			|count: u32, exposure: f64, _: f64| {
				let beta_r = beta + exposure;
				let a_sum = alpha + f64::from(count) - 1.0;
				let mean = beta_r / a_sum;

				out += log_gamma_ratio(alpha, count);
				out += alpha * beta.ln();
				out -= (a_sum + 1.0) * beta_r.ln();
				out += q_i.ln();

				q_i = 1.0;
				beta = mean * (alpha - 1.0);
			};

		group_bins(tree, intervals, 30, &mut finish_interval);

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
		let intervals = &mut *self.intervals.lock();
		let tree = &*self.tree.get().read();
		let population_shape =
			self.population_shape.get().read().value();
		let population_mean = self.population_mean.get().read().value();

		let alpha = population_shape;
		let mut beta = population_mean * (alpha - 1.0);

		intervals.update(tree);

		let mut heights = Vec::new();
		let mut sizes = Vec::new();
		let mut push_size = |count: u32, exposure: f64, height: f64| {
			let beta_r = beta + exposure;
			let a_sum = alpha + f64::from(count) - 1.0;

			heights.push(height);
			sizes.push(beta_r / a_sum);

			beta = (beta_r / a_sum) * (alpha - 1.0);
		};

		group_bins(tree, intervals, 30, &mut push_size);

		(heights, sizes)
	}
}

fn log_gamma_ratio(base: f64, count: u32) -> f64 {
	(0..count).map(|count| (base + f64::from(count)).ln()).sum()
}
