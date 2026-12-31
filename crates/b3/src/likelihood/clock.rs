use anyhow::{Result, ensure};
use parking_lot::Mutex;
use pyo3::prelude::*;

use crate::likelihood::ReactiveTree;
use crate::parameters::{MutableTree, PyReal, PyUndatedTree, UndatedTree};
use data::tree::RootedTree;
use distributions::ContinuousDistribution;
use sk::EpochBuf;
use util::atomic::MonotonicF64;

struct Data {
	spreads: EpochBuf<f64>,
	heights: EpochBuf<f64>,
	lengths: EpochBuf<f64>,

	internals: Vec<u32>,
	children: Vec<[u32; 2]>,
}

#[pyclass(module = "aspartik.b3.likelihoods", frozen)]
pub struct ClockLikelihood {
	tree: Py<PyUndatedTree>,
	clock_rate: Py<PyReal>,
	distribution: ContinuousDistribution,
	bias: f64,

	data: Mutex<Data>,
	cache: MonotonicF64,
	last: MonotonicF64,
}

#[pymethods]
impl ClockLikelihood {
	#[new]
	fn new(
		tree: Py<PyUndatedTree>,
		leaf_heights: Vec<f64>,
		clock_rate: Py<PyReal>,
		distribution: ContinuousDistribution,
	) -> Result<Self> {
		let num_nodes = tree.get().read().num_nodes() as usize;
		let num_leaves = tree.get().read().num_leaves() as usize;
		ensure!(
			leaf_heights.len() == num_leaves,
			"Expected {num_leaves} leaf heights, got {}",
			leaf_heights.len()
		);

		let mut heights = EpochBuf::repeat(0.0, num_nodes);
		heights[0..num_leaves].copy_from_slice(&leaf_heights);

		let data = Mutex::new(Data {
			spreads: EpochBuf::repeat(0.0, num_nodes),
			heights,
			lengths: EpochBuf::repeat(0.0, num_nodes),
			internals: Vec::new(),
			children: Vec::new(),
		});

		let out = Self {
			tree,
			clock_rate,
			distribution,
			bias: 0.5,
			data,
			cache: f64::NAN.into(),
			last: f64::NAN.into(),
		};

		out.tree.get().write().mark_all_edges_updated();
		out.likelihood()?;
		out.accept()?;

		Ok(out)
	}

	pub fn likelihood(&self) -> Result<f64> {
		let clock_changed = self.clock_rate.get().is_changed();
		if !self.tree.get().is_changed() && !clock_changed {
			let cached = self.cache.load();
			self.last.store(cached);
			return Ok(cached);
		}

		let data = &mut *self.data.lock();
		let tree = self.tree.get().read();
		let clock_rate = self.clock_rate.get().read().value();

		if clock_changed {
			update_all(data, &tree);
		} else {
			tree.partials_lists(
				&mut data.internals,
				&mut data.children,
			);
		}

		for (&internal, &children) in
			data.internals.iter().zip(&data.children)
		{
			let [left, right] = children;
			let left_height = data.heights[left as usize];
			let right_height = data.heights[right as usize];

			let edge_left = tree.edge_length(left) / clock_rate;
			let edge_right = tree.edge_length(right) / clock_rate;

			let left_p_height = left_height + edge_left;
			let right_p_height = right_height + edge_right;

			let floor = left_height.max(right_height);
			let (height, spread) = harmonize(
				self.bias,
				floor,
				left_p_height,
				right_p_height,
			);

			data.heights[internal as usize] = height;
			data.lengths[internal as usize] = edge_left
				+ edge_right
				+ data.lengths[left as usize]
				+ data.lengths[right as usize];
			data.spreads[internal as usize] = data.spreads
				[left as usize]
				+ data.spreads[right as usize]
				+ spread;
		}

		let root = tree.root().0 as usize;
		let total_spread = data.spreads[root] / data.lengths[root];
		let likelihood = self.distribution.ln_pdf(total_spread);
		self.last.store(likelihood);
		Ok(likelihood)
	}

	pub(crate) fn update(&self) -> Result<()> {
		Ok(())
	}

	pub(crate) fn accept(&self) -> Result<()> {
		self.cache.store(self.last.load());
		let data = &mut *self.data.lock();
		data.heights.accept();
		data.spreads.accept();
		data.lengths.accept();
		Ok(())
	}

	pub(crate) fn reject(&self) -> Result<()> {
		let data = &mut *self.data.lock();
		data.heights.reject();
		data.spreads.reject();
		data.lengths.reject();
		Ok(())
	}

	pub(crate) fn root_spread(&self) -> f64 {
		let data = self.data.lock();
		let tree = self.tree.get().read();
		let root = tree.root().0 as usize;
		data.spreads[root] / data.lengths[root]
	}

	pub(crate) fn root_height(&self) -> f64 {
		let data = self.data.lock();
		let tree = self.tree.get().read();
		let root = tree.root().0 as usize;
		data.heights[root]
	}
}

/// Returns a tuple of `(height, spread)`
fn harmonize(bias: f64, floor: f64, a: f64, b: f64) -> (f64, f64) {
	let (a, b) = (a.min(b), a.max(b));
	let mean = a * bias + b * (1.0 - bias);
	let height = mean.max(floor);
	let spread = b - a;
	(height, spread)
}

fn update_all(data: &mut Data, tree: &UndatedTree) {
	data.children.clear();
	data.internals.clear();

	for node in tree.postorder() {
		let Some(internal) = tree.as_internal(node) else {
			continue;
		};

		data.internals.push(internal.0);
		let [left, right] = tree.children_of(internal);
		data.children.push([left.u32(), right.u32()]);
	}
}
