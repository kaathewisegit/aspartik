use anyhow::Result;
use computare_distributions::{Continuous, Gamma};
use fork_union::{SyncMutPtr, ThreadPool};
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::{deduplicate, log_sum_exp};
use crate::{
	Transitions,
	calculator::{Calculator, CalculatorConfig},
	parameters::{Parameter, PyReal, Real, Tree},
	substitution::Substitution,
};
use data::PyMsa;
use sk::EpochBuf;
use util::atomic::{MonotonicBool, MonotonicF64};

#[pyclass(module = "aspartik.b3.likelihoods", frozen)]
pub struct GammaLikelihood {
	calculators: Mutex<Vec<Box<dyn Calculator<f64> + Send + Sync>>>,
	weights: Vec<u32>,

	clock_rate: Option<Py<PyReal>>,
	substitution: Mutex<Substitution>,
	alpha: Py<PyReal>,
	transitions: Mutex<Vec<Transitions>>,
	tree: Tree,

	categories: Mutex<EpochBuf<f64>>,

	pool: Mutex<ThreadPool>,

	cache: MonotonicF64,
	last: MonotonicF64,
	launched_update: MonotonicBool,
}

#[pymethods]
impl GammaLikelihood {
	#[allow(clippy::too_many_arguments)]
	#[new]
	fn new(
		py: Python<'_>,
		msa: Py<PyMsa>,
		tree: Py<PyAny>,
		substitution: Substitution,
		num_categories: usize,
		alpha: Py<PyReal>,
		clock_rate: Option<Py<PyReal>>,
		calculator: CalculatorConfig,
	) -> Result<Self> {
		let tree = Tree::new(py, tree)?;
		tree.ensure_clock(&clock_rate)?;
		let (samples, weights, _) = deduplicate(msa.get());

		let mut calculators = Vec::new();
		let mut transitions = Vec::new();

		let num_nodes = tree.num_nodes();

		for _ in 0..num_categories {
			calculators.push(calculator
				.make4(samples.clone(), weights.len())?);

			let transition = Transitions::new(4, num_nodes);
			transitions.push(transition);
		}

		let mut categories = EpochBuf::repeat(0.0, num_categories);
		update_categories(&alpha.get().read(), &mut categories);

		let pool = ThreadPool::try_spawn(num_categories)?;

		let out = Self {
			calculators: Mutex::new(calculators),
			weights,

			clock_rate,
			substitution: Mutex::new(substitution),
			alpha,
			transitions: Mutex::new(transitions),
			tree,

			categories: Mutex::new(categories),

			pool: Mutex::new(pool),

			cache: f64::NAN.into(),
			last: f64::NAN.into(),
			launched_update: false.into(),
		};
		out.tree.mark_all_edges_updated();
		out.update()?;
		out.likelihood()?;
		// likelihood sets `last` and accept updates the cache, so
		// neither cache nor last will be NaN.
		out.accept()?;
		Ok(out)
	}

	pub fn likelihood(&self) -> Result<f64> {
		let tree = self.tree.read();
		let alpha = self.alpha.get().read();

		let is_changed = self.tree.is_changed() || alpha.is_changed();

		if !is_changed {
			self.last.store(self.cache.load());
			return Ok(self.cache.load());
		}
		let mut transitions = self.transitions.lock();
		let mut substitution = self.substitution.lock();

		let categories = self.categories.lock();
		let num_categories = categories.len();

		for (transition, category) in
			transitions.iter_mut().zip(categories.iter())
		{
			transition.update(
				&*tree,
				&mut **substitution,
				self.clock_rate() * category,
			)?;
		}

		self.launched_update.store(true);

		let calculators = &mut *self.calculators.lock();
		let calc_ptr = SyncMutPtr::new(calculators.as_mut_ptr());

		self.pool.lock().for_n(num_categories, |prong| {
			let i = prong.task_index;
			let transition = &transitions[i];

			// SAFETY: `i` is less thant `calculator.len()`, all
			// accesses will be disjoint due to `for_n`.
			let calculator = unsafe { &mut *calc_ptr.get(i) };

			calculator.propose(&*tree, transition).unwrap();
		});

		let num_patterns = calculators[0].num_patterns();

		let mut likelihood = 0.0;
		let div = (1.0 / (num_categories as f64)).ln();
		let mut sums = vec![0.0; num_categories];
		for i in 0..num_patterns {
			for c in 0..num_categories {
				sums[c] = calculators[c].likelihoods()[i];
			}
			let sum = log_sum_exp(&sums) + div;
			likelihood += sum * f64::from(self.weights[i]);
		}

		self.last.store(likelihood);
		Ok(likelihood)
	}

	pub(crate) fn update(&self) -> Result<()> {
		let clock_update = self.clock_changed();
		let mut substitution = self.substitution.lock();
		let alpha = self.alpha.get().read();

		let substitution_update = substitution.update()?;
		if clock_update || substitution_update {
			self.tree.mark_all_edges_updated();
		}

		// recalculate categories if alpha has changed
		if alpha.is_changed() {
			self.tree.mark_all_edges_updated();
			update_categories(&alpha, &mut self.categories.lock());
		}

		Ok(())
	}

	pub fn accept(&self) -> Result<()> {
		self.cache.store(self.last.load());
		if self.launched_update.load() {
			self.categories.lock().accept();
			for calculator in self.calculators.lock().iter_mut() {
				calculator.accept()?;
			}
			for transition in self.transitions.lock().iter_mut() {
				transition.accept();
			}
			self.substitution.lock().accept();
		}
		self.launched_update.store(false);
		Ok(())
	}

	pub fn reject(&self) -> Result<()> {
		if self.launched_update.load() {
			self.categories.lock().reject();
			for calculator in self.calculators.lock().iter_mut() {
				calculator.reject()?;
			}
			for transition in self.transitions.lock().iter_mut() {
				transition.reject();
			}
			self.substitution.lock().reject();
		}
		self.launched_update.store(false);
		Ok(())
	}
}

impl GammaLikelihood {
	fn clock_rate(&self) -> f64 {
		self.clock_rate
			.as_ref()
			.map(|clock| clock.get().read().value())
			.unwrap_or(1.0)
	}

	fn clock_changed(&self) -> bool {
		self.clock_rate
			.as_ref()
			.is_some_and(|clock| clock.get().is_changed())
	}
}

fn update_categories(alpha: &Real, categories: &mut EpochBuf<f64>) {
	let alpha = alpha.value();
	let dist = Gamma::new(alpha, 1.0);
	let mut sum = 0.0;
	let num_categories = categories.len();

	for i in 0..num_categories {
		let p = (2.0 * i as f64 + 1.0) / (2.0 * num_categories as f64);
		let modifier = dist.inverse_cdf(p);
		sum += modifier;

		categories[i] = modifier;
	}

	let mean = sum / num_categories as f64;

	for i in 0..num_categories {
		let modifier = categories[i];
		categories[i] = modifier / mean;
		print!("{} ", categories[i]);
	}
	println!();
}
