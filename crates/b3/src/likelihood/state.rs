use anyhow::{Result, ensure};
use parking_lot::Mutex;
use pyo3::prelude::*;

use crate::{
	Transitions,
	calculator::StateCalculator,
	parameters::{PyReal, Tree},
	substitution::Substitution,
};
use util::atomic::{MonotonicBool, MonotonicF64};

#[pyclass(module = "aspartik.b3.likelihoods", frozen)]
pub struct StateLikelihood {
	pub calculator: Mutex<StateCalculator>,

	substitution: Mutex<Substitution>,
	clock_rate: Option<Py<PyReal>>,
	transitions: Mutex<Transitions>,
	tree: Tree,

	cache: MonotonicF64,
	last: MonotonicF64,
	launched_update: MonotonicBool,
}

#[pymethods]
impl StateLikelihood {
	#[new]
	#[pyo3(signature = (
		size,
		values,
		tree,
		clock_rate,
		substitution,
		scale_ln = 30,
	))]
	fn new(
		size: usize,
		values: Vec<u8>,
		py: Python<'_>,
		tree: Py<PyAny>,
		clock_rate: Option<Py<PyReal>>,
		substitution: Substitution,
		scale_ln: u32,
	) -> Result<Self> {
		ensure!(
			(1..=usize::from(u8::MAX)).contains(&size),
			"size must be between 1 and {}, got {}",
			u8::MAX,
			size
		);
		ensure!(
			substitution.size() == size,
			"the substitution model has {} states, but the data has {size}",
			substitution.size(),
		);
		for (i, value) in values.iter().enumerate() {
			ensure!(
				usize::from(*value) < size,
				"State value {value} (index {i}) was bigger than size {size}"
			);
		}

		let calculator = StateCalculator::new(size, values, scale_ln);

		let tree = Tree::new(py, tree)?;
		tree.ensure_clock(&clock_rate)?;
		let transitions = Transitions::new(size, tree.num_nodes());

		let out = Self {
			calculator: Mutex::new(calculator),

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

		drop(substitution);

		self.launched_update.store(true);
		let likelihood = self
			.calculator
			.lock()
			.likelihood(&*tree, &self.transitions.lock())?;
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

impl StateLikelihood {
	pub fn num_states(&self) -> usize {
		self.calculator.lock().num_states()
	}

	pub fn num_internals(&self) -> usize {
		self.tree.num_internals()
	}
}

impl StateLikelihood {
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
