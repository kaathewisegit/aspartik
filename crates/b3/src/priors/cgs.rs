use anyhow::Result;
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::coalescent::{Intervals, group_bins};
use crate::parameters::PyDatedTree;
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
	group_size: u32,

	intervals: Mutex<Intervals>,
}

#[pymethods]
impl CgsSkyline {
	#[new]
	#[pyo3(signature = (tree, a, b, group_size=100))]
	fn new(
		tree: Py<PyDatedTree>,
		a: f64,
		b: f64,
		group_size: u32,
	) -> Result<Self> {
		let intervals = Intervals::new(&tree.get().read());

		Ok(Self {
			tree,
			a,
			b,
			group_size,
			intervals,
		})
	}

	pub(crate) fn probability(&self) -> Result<f64> {
		let intervals = &mut *self.intervals.lock();
		let tree = &*self.tree.get().read();

		intervals.update(tree);

		let mut out = 0.0;
		let mut finish_interval =
			|count: u32, exposure: f64, _: f64| {
				out += log_gamma_ratio(self.a, count);
				out += self.a * self.b.ln();
				out -= (self.a + f64::from(count))
					* (self.b + exposure).ln();
			};

		group_bins(
			tree,
			intervals,
			self.group_size,
			&mut finish_interval,
		);

		Ok(out)
	}

	fn intervals(&self) -> (Vec<f64>, Vec<f64>) {
		let intervals = &mut *self.intervals.lock();
		let tree = &*self.tree.get().read();

		let mut heights = Vec::new();
		let mut sizes = Vec::new();
		let mut push_size = |count: u32, exposure: f64, height: f64| {
			heights.push(height);
			sizes.push((self.b + exposure)
				/ (self.a + f64::from(count)));
		};

		group_bins(tree, intervals, self.group_size, &mut push_size);

		(heights, sizes)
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

fn log_gamma_ratio(base: f64, count: u32) -> f64 {
	(0..count).map(|count| (base + f64::from(count)).ln()).sum()
}
