use anyhow::{Result, ensure};
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::coalescent::Intervals;
use crate::parameters::{DatedTree, PyDatedTree};
use data::tree::RootedTree;

/// Collapsed Gibbs-sampling coalescent skyline prior
///
/// Population sizes are parameterized through coalescence rates with
/// independent gamma priors (so no smoothing).  The tree density is
/// marginalized over those these rates.
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.priors", name = "CGSSKyline", frozen)]
pub struct CgsSkyline {
	#[pyo3(get)]
	tree: Py<PyDatedTree>,
	#[pyo3(get)]
	a: f64,
	#[pyo3(get)]
	b: f64,
	#[pyo3(get)]
	heights: Vec<f64>,

	intervals: Mutex<Intervals>,
}

#[pymethods]
impl CgsSkyline {
	#[new]
	fn new(
		tree: Py<PyDatedTree>,
		a: f64,
		b: f64,
		heights: Vec<f64>,
	) -> Result<Self> {
		ensure!(
			heights.first() == Some(&0.0),
			"The first skyline height must be zero"
		);
		ensure!(
			heights.windows(2).all(|window| window[0] < window[1]),
			"Skyline heights must be in ascending order"
		);

		let intervals = Intervals::new(&tree.get().read());

		Ok(Self {
			tree,
			a,
			b,
			heights,
			intervals,
		})
	}

	pub(crate) fn probability(&self) -> Result<f64> {
		let intervals = &mut *self.intervals.lock();
		let tree = &*self.tree.get().read();

		intervals.update(tree);

		let mut out = 0.0;
		let mut finish_interval = |count: u32, exposure: f64| {
			out += log_gamma_ratio(self.a, count);
			out += self.a * self.b.ln();
			out -= (self.a + f64::from(count))
				* (self.b + exposure).ln();
		};

		bins(self, tree, intervals, &mut finish_interval);

		Ok(out)
	}

	fn intervals(&self) -> Vec<f64> {
		let intervals = &mut *self.intervals.lock();
		let tree = &*self.tree.get().read();

		let mut sizes = Vec::new();
		let mut push_size = |count: u32, exposure: f64| {
			sizes.push((self.b + exposure)
				/ (self.a + f64::from(count)));
		};

		bins(self, tree, intervals, &mut push_size);

		sizes
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.tree.get().is_changed()
	}

	pub(crate) fn accept(&self) {
		self.intervals.lock().accept();
	}

	pub(crate) fn reject(&self) {
		self.intervals.lock().reject();
	}
}

fn bins(
	prior: &CgsSkyline,
	tree: &DatedTree,
	intervals: &Intervals,
	mut finish_interval: impl FnMut(u32, f64),
) {
	let mut bin = 0;
	let mut last_height = intervals.state()[0].1;
	let mut num_lineages = 1.0;
	let mut count = 0u32;
	let mut exposure = 0.0;
	for &(node, height) in intervals.state().iter().skip(1) {
		while bin + 1 < prior.heights.len()
			&& prior.heights[bin + 1] < height
		{
			let boundary = prior.heights[bin + 1];
			let num_combinations =
				(num_lineages * (num_lineages - 1.0)) / 2.0;
			exposure += num_combinations * (boundary - last_height);
			finish_interval(count, exposure);

			bin += 1;
			count = 0;
			exposure = 0.0;
			last_height = boundary;
		}

		let num_combinations =
			(num_lineages * (num_lineages - 1.0)) / 2.0;
		exposure += num_combinations * (height - last_height);
		last_height = height;

		if tree.is_internal(node) {
			count += 1;
			num_lineages -= 1.0;
		} else {
			num_lineages += 1.0;
		}
	}

	finish_interval(count, exposure);
}

fn log_gamma_ratio(base: f64, count: u32) -> f64 {
	(0..count).map(|count| (base + f64::from(count)).ln()).sum()
}
