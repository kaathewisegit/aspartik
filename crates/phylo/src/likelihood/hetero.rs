use anyhow::{Result, ensure};
use fork_union::{SyncMutPtr, ThreadPool};
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::{deduplicate, log_sum_exp};
use crate::{
	Transitions,
	calculator::{Calculator, CalculatorConfig},
	clock::PyClock,
	parameters::{MutableTree, Parameter, PyDatedTree},
	substitution::Substitution,
};
use data::PyMsa;
use picoarrow::array::{ArrayF64, ArrayFixedSizeList, NonNullable};
use sk::SkSliceBuf;
use util::atomic::{MonotonicBool, MonotonicF64};

#[pyclass(module = "aspartik.phylo.likelihoods", frozen)]
pub struct HeteroLikelihood {
	calculators: Mutex<Vec<Box<dyn Calculator<f64> + Send + Sync>>>,

	substitutions: Mutex<Vec<Substitution>>,
	clocks: Vec<Py<PyClock>>,
	transitions: Mutex<Vec<Transitions>>,
	tree: Py<PyDatedTree>,

	weights: Vec<u32>,
	#[pyo3(get)]
	sites_to_patterns: Vec<usize>,
	likelihoods: Mutex<SkSliceBuf<f64>>,

	pool: Mutex<ThreadPool>,

	cache: MonotonicF64,
	last: MonotonicF64,
	launched_update: MonotonicBool,
}

#[pymethods]
impl HeteroLikelihood {
	#[new]
	fn new(
		msa: Py<PyMsa>,
		tree: Py<PyDatedTree>,
		substitutions: Vec<Substitution>,
		clocks: Vec<Py<PyClock>>,
		calculator: CalculatorConfig,
	) -> Result<Self> {
		let (samples, weights, sites_to_patterns) =
			deduplicate(msa.get());

		let num_categories = clocks.len();
		ensure!(num_categories >= 2, "Needs 2 or more likelihoods");
		ensure!(
			num_categories <= 32,
			"Supports no more than 32 likelihoods"
		);
		let num_patterns = weights.len();
		let likelihoods = SkSliceBuf::new(num_patterns, num_categories);

		let mut calculators = Vec::new();
		let mut transitions = Vec::new();

		let num_nodes = tree.get().num_nodes() as usize;
		for _ in 0..num_categories {
			calculators.push(calculator
				.make4(samples.clone(), num_patterns)?);

			let transition = Transitions::new(4, num_nodes);
			transitions.push(transition);
		}

		let pool = ThreadPool::try_spawn(num_categories)?;

		let out = Self {
			calculators: Mutex::new(calculators),

			clocks,
			substitutions: Mutex::new(substitutions),
			transitions: Mutex::new(transitions),
			tree,

			weights,
			sites_to_patterns,
			likelihoods: Mutex::new(likelihoods),
			pool: Mutex::new(pool),

			cache: f64::NAN.into(),
			last: f64::NAN.into(),
			launched_update: false.into(),
		};
		out.tree.get().write().mark_all_edges_updated();
		out.update()?;
		out.likelihood()?;
		// likelihood sets `last` and accept updates the cache, so
		// neither cache nor last will be NaN.
		out.accept()?;
		Ok(out)
	}

	pub fn likelihood(&self) -> Result<f64> {
		let tree = self.tree.get().read();

		if !tree.is_changed() {
			self.last.store(self.cache.load());
			return Ok(self.cache.load());
		}
		let mut transitions = self.transitions.lock();
		let mut substitutions = self.substitutions.lock();

		for ((transition, clock), substitution) in transitions
			.iter_mut()
			.zip(&self.clocks)
			.zip(substitutions.iter_mut())
		{
			let clock = clock.get().inner();
			transition.update(
				&tree,
				&mut **substitution,
				|edge| clock.get_rate(edge),
			)?;
		}

		self.launched_update.store(true);

		let calculators = &mut *self.calculators.lock();
		let calc_ptr = SyncMutPtr::new(calculators.as_mut_ptr());

		self.pool.lock().for_n(self.clocks.len(), |prong| {
			let i = prong.task_index;
			let transition = &transitions[i];

			// SAFETY: `i` is less thant `calculator.len()`,
			// all accesses will be disjoint due to `for_n`.
			let calculator = unsafe { &mut *calc_ptr.get(i) };

			calculator.propose(&*tree, transition).unwrap();
			let mut likelihoods = self.likelihoods.lock();
			likelihoods
				.update(i)
				.copy_from_slice(calculator.likelihoods());
		});

		let likelihoods = self.likelihoods.lock();
		let num_patterns = likelihoods[0].len();
		let num_categories = self.clocks.len();
		let mut out = 0.0;
		let sums = &mut [0.0; 32][..num_categories];
		for i in 0..num_patterns {
			for (c, sum) in sums.iter_mut().enumerate() {
				*sum = likelihoods[c][i];
			}
			out += log_sum_exp(sums) * f64::from(self.weights[i]);
		}

		self.last.store(out);
		Ok(out)
	}

	pub(crate) fn update(&self) -> Result<()> {
		let mut tree = self.tree.get().write();

		for clock in &self.clocks {
			let mut clock = clock.get().inner();
			clock.update(&mut tree)?;
		}

		for substitution in self.substitutions.lock().iter_mut() {
			if substitution.update()? {
				tree.mark_all_edges_updated();
			}
		}

		Ok(())
	}

	pub fn accept(&self) -> Result<()> {
		self.cache.store(self.last.load());
		self.likelihoods.lock().accept();

		if self.launched_update.load() {
			for calculator in self.calculators.lock().iter_mut() {
				calculator.accept()?;
			}
			for transition in self.transitions.lock().iter_mut() {
				transition.accept();
			}
			for substitution in self.substitutions.lock().iter_mut()
			{
				substitution.accept();
			}
			for clock in &self.clocks {
				clock.get().inner().accept();
			}
			self.launched_update.store(false);
		}
		Ok(())
	}

	pub fn reject(&self) -> Result<()> {
		self.likelihoods.lock().reject();

		if self.launched_update.load() {
			for calculator in self.calculators.lock().iter_mut() {
				calculator.reject()?;
			}
			for transition in self.transitions.lock().iter_mut() {
				transition.reject();
			}
			for substitution in self.substitutions.lock().iter_mut()
			{
				substitution.reject();
			}
			for clock in &self.clocks {
				clock.get().inner().reject();
			}
			self.launched_update.store(false);
		}
		Ok(())
	}
}

impl HeteroLikelihood {
	pub fn num_categories(&self) -> usize {
		self.clocks.len()
	}

	pub fn num_patterns(&self) -> usize {
		self.weights.len()
	}

	pub fn write_pattern_likelihoods(
		&self,
		array: &mut ArrayFixedSizeList<
			ArrayFixedSizeList<ArrayF64<NonNullable>, NonNullable>,
			NonNullable,
		>,
	) {
		let likelihoods = self.likelihoods.lock();

		array.push(|patterns| {
			for pattern in 0..self.num_patterns() {
				patterns.push(|values| {
					for category in 0..self.num_categories()
					{
						values.push(likelihoods
							[category][pattern]);
					}
				})
				.expect("wrong number of categories");
			}
		})
		.expect("wrong number of patterns");
	}
}
