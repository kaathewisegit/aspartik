use anyhow::Result;
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::{deduplicate, weighted_sum};
use crate::{
	Transitions,
	calculator::{Calculator, CalculatorConfig},
	parameters::{PyReal, Tree},
	substitution::Substitution,
};
use data::PyMsa;
use util::atomic::{MonotonicBool, MonotonicF64};

#[pyclass(name = "DNALikelihood", module = "aspartik.b3.likelihoods", frozen)]
pub struct DnaLikelihood {
	calculator: Mutex<Box<dyn Calculator<f64> + Send>>,
	weights: Vec<u32>,

	substitution: Mutex<Substitution>,
	clock_rate: Option<Py<PyReal>>,
	transitions: Mutex<Transitions>,
	tree: Tree,

	cache: MonotonicF64,
	last: MonotonicF64,
	launched_update: MonotonicBool,
}

#[pymethods]
impl DnaLikelihood {
	#[new]
	fn new(
		py: Python<'_>,
		msa: Py<PyMsa>,
		tree: Py<PyAny>,
		substitution: Substitution,
		clock_rate: Option<Py<PyReal>>,
		calculator: CalculatorConfig,
	) -> Result<Self> {
		let tree = Tree::new(py, tree)?;
		tree.ensure_clock(&clock_rate)?;
		let (samples, weights, _) = deduplicate(msa.get());
		let calculator = calculator.make4(samples, weights.len())?;

		let transitions = Transitions::new(4, tree.num_nodes());

		let out = Self {
			calculator: Mutex::new(calculator),
			weights,

			substitution: Mutex::new(substitution),
			clock_rate,
			transitions: Mutex::new(transitions),
			tree,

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

		if !self.tree.is_changed() {
			self.last.store(self.cache.load());
			return Ok(self.cache.load());
		}
		let mut substitution = self.substitution.lock();

		self.transitions.lock().update(
			&*tree,
			&mut **substitution,
			self.clock_rate(),
		)?;

		self.launched_update.store(true);
		let mut calculator = self.calculator.lock();
		calculator.propose(&*tree, &self.transitions.lock())?;
		let likelihood =
			weighted_sum(calculator.likelihoods(), &self.weights);
		self.last.store(likelihood);
		Ok(likelihood)
	}

	pub(crate) fn update(&self) -> Result<()> {
		let clock_update = self.clock_changed();
		let mut substitution = self.substitution.lock();
		let substitution_update = substitution.update()?;
		if clock_update || substitution_update {
			self.tree.mark_all_edges_updated();
		}

		Ok(())
	}

	pub fn accept(&self) -> Result<()> {
		self.cache.store(self.last.load());
		if self.launched_update.load() {
			self.calculator.lock().accept()?;
			self.transitions.lock().accept();
			self.substitution.lock().accept();
		}
		self.launched_update.store(false);
		Ok(())
	}

	pub fn reject(&self) -> Result<()> {
		if self.launched_update.load() {
			self.calculator.lock().reject()?;
			self.transitions.lock().reject();
			self.substitution.lock().reject();
		}
		self.launched_update.store(false);
		Ok(())
	}
}

impl DnaLikelihood {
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
