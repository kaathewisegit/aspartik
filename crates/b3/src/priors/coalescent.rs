use anyhow::Result;
use bytemuck::cast_slice;
use data::tree::RootedTree;
use parking_lot::Mutex;
use pyo3::prelude::*;

use crate::parameters::{DatedTree, MutableTree, PyDatedTree, PyReal};
use data::tree::Node;

pub fn group_bins(
	tree: &DatedTree,
	intervals: &Intervals,
	group_size: u32,
	mut finish_interval: impl FnMut(u32, f64, f64),
) {
	let root = tree.root();
	let mut last_height = intervals.state()[0].1;
	let mut num_lineages = 1.0;
	let mut coalescent_count = 0u32;
	let mut exposure = 0.0;

	for &(node, height) in intervals.state().iter().skip(1) {
		let num_combinations =
			(num_lineages * (num_lineages - 1.0)) / 2.0;
		exposure += num_combinations * (height - last_height);
		last_height = height;

		if tree.is_internal(node) {
			coalescent_count += 1;
			num_lineages -= 1.0;
		} else {
			num_lineages += 1.0;
		}

		if coalescent_count >= group_size || node == *root {
			finish_interval(coalescent_count, exposure, height);
			coalescent_count = 0;
			exposure = 0.0;
		}
	}
}

#[derive(Debug)]
pub struct Intervals {
	state: Vec<(Node, f64)>,
	state_backup: Vec<(Node, f64)>,

	changed: Vec<u32>,
}

impl Intervals {
	pub fn new(tree: &DatedTree) -> Mutex<Self> {
		let num_nodes = tree.num_nodes() as usize;
		let state = Vec::<(Node, f64)>::with_capacity(num_nodes);
		let mut out = Self {
			state_backup: Vec::new(),
			state,
			changed: Vec::new(),
		};
		out.rebuild(tree);
		out.state_backup.clone_from(&out.state);
		Mutex::new(out)
	}

	// Rebuilds `nodes` and `heights` from scratch
	pub fn rebuild(&mut self, tree: &DatedTree) {
		self.state.clear();

		for node in tree.nodes() {
			let height = tree.height_of(node);
			self.state.push((node, height));
		}

		self.state
			.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
	}

	pub fn update(&mut self, tree: &DatedTree) {
		let changed_slice = tree.changed_height_nodes();
		if changed_slice.len() > 5 {
			self.rebuild(tree);
			return;
		}
		let changed = &mut self.changed;
		changed.clear();
		changed.extend(changed_slice.iter().map(|n| *n as u32));
		changed.sort_unstable();
		changed.dedup();
		let changed = cast_slice::<u32, Node>(changed);

		for node in changed.iter().copied() {
			let idx = self
				.state
				.iter()
				.position(|(n, _)| *n == node)
				// node must always be present in `nodes`
				.unwrap();

			self.state.remove(idx);
		}

		for &node in changed {
			let height = tree.height_of(node);

			let idx = self
				.state
				.binary_search_by(|probe| {
					probe.1.partial_cmp(&height).unwrap()
				})
				// both Ok and Err give us a valid insertion
				// point
				.unwrap_or_else(|e| e);
			self.state.insert(idx, (node, height));
		}
	}

	pub fn accept(&mut self) {
		self.state_backup.copy_from_slice(&self.state);
	}

	pub fn reject(&mut self) {
		self.state.copy_from_slice(&self.state_backup);
	}

	pub fn state(&self) -> &[(Node, f64)] {
		&self.state
	}
}

fn calculate(
	intervals: &Intervals,
	tree: &DatedTree,
	population_size_at: impl Fn(f64) -> f64,
	integral: impl Fn(f64, f64) -> f64,
) -> f64 {
	let mut out = 0.0; // log-likelihood
	let mut last_height = intervals.state[0].1;
	let mut num_lineages = 1.0;

	for (node, height) in intervals.state.iter().skip(1) {
		let binomial = num_lineages * (num_lineages - 1.0) / 2.0;
		let area = integral(last_height, *height);
		out -= binomial * area;

		if tree.is_internal(*node) {
			// merge event
			let pop = population_size_at(*height);
			out -= pop.ln();
			num_lineages -= 1.0;
		} else {
			// the node is a leaf, increase the number of
			// linages
			num_lineages += 1.0;
		}

		last_height = *height;
	}

	out
}

/// Constant population coalescent
#[derive(Debug)]
#[pyclass(module = "aspartik.b3.priors", frozen)]
pub struct ConstantPopulation {
	#[pyo3(get)]
	tree: Py<PyDatedTree>,
	#[pyo3(get)]
	population_size: Py<PyReal>,
	intervals: Mutex<Intervals>,
}

#[pymethods]
impl ConstantPopulation {
	#[new]
	fn new(
		tree: Py<PyDatedTree>,
		population_size: Py<PyReal>,
	) -> Result<Self> {
		let intervals = Intervals::new(&tree.get().read());
		Ok(Self {
			tree,
			population_size,
			intervals,
		})
	}

	pub(crate) fn probability(&self) -> Result<f64> {
		let mut intervals = self.intervals.lock();
		let tree = self.tree.get().read();
		let pop_size = self.population_size.get().read().value();

		intervals.update(&tree);
		Ok(calculate(
			&intervals,
			&tree,
			|_point| pop_size,
			|start, end| (end - start) / pop_size,
		))
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.tree.get().is_changed()
			|| self.population_size.get().is_changed()
	}

	pub(crate) fn accept(&self) {
		self.intervals.lock().accept();
	}
	pub(crate) fn reject(&self) {
		self.intervals.lock().reject();
	}
}

#[derive(Debug)]
#[pyclass(module = "aspartik.b3.priors", frozen)]
pub struct ExponentialGrowth {
	#[pyo3(get)]
	tree: Py<PyDatedTree>,
	#[pyo3(get)]
	population_size: Py<PyReal>,
	#[pyo3(get)]
	growth_rate: Py<PyReal>,
	intervals: Mutex<Intervals>,
}

#[pymethods]
impl ExponentialGrowth {
	#[new]
	fn new(
		tree: Py<PyDatedTree>,
		population_size: Py<PyReal>,
		growth_rate: Py<PyReal>,
	) -> Result<Self> {
		let intervals = Intervals::new(&tree.get().read());
		Ok(Self {
			tree,
			population_size,
			growth_rate,
			intervals,
		})
	}

	pub(crate) fn probability(&self) -> Result<f64> {
		let mut intervals = self.intervals.lock();
		let tree = self.tree.get().read();
		let pop = self.population_size.get().read().value();
		let gr = self.growth_rate.get().read().value();

		intervals.update(&tree);

		Ok(calculate(
			&intervals,
			&tree,
			|point| pop * (-point * gr).exp(),
			|start, end| {
				if gr == 0.0 {
					(end - start) / pop
				} else {
					((end * gr).exp() - (start * gr).exp())
						/ pop
						/ gr
				}
			},
		))
	}

	pub(crate) fn is_changed(&self) -> bool {
		self.tree.get().is_changed()
			|| self.population_size.get().is_changed()
			|| self.growth_rate.get().is_changed()
	}

	pub(crate) fn accept(&self) {
		self.intervals.lock().accept();
	}
	pub(crate) fn reject(&self) {
		self.intervals.lock().reject();
	}
}
