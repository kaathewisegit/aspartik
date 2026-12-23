use anyhow::Result;
use fork_union::{ParallelSliceMut, ThreadPool};
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::Likelihood;

#[pyclass(module = "aspartik.phylo.likelihoods", frozen)]
pub struct CompoundLikelihood {
	likelihoods: Box<[Likelihood]>,
	pool: Mutex<ThreadPool>,
}

#[pymethods]
impl CompoundLikelihood {
	#[new]
	#[pyo3(signature = (*likelihoods))]
	fn new(likelihoods: Vec<Likelihood>) -> Result<Self> {
		let pool = ThreadPool::try_spawn(likelihoods.len())?;

		Ok(Self {
			likelihoods: likelihoods.into(),
			pool: Mutex::new(pool),
		})
	}

	pub fn likelihood(&self) -> Result<f64> {
		let mut results = (0..self.likelihoods.len())
			.map(|_| Ok(0.0))
			.collect::<Vec<_>>();

		ParallelSliceMut::new(&mut results).for_each_static(
			&mut self.pool.lock(),
			|result, prong| {
				*result = self.likelihoods[prong.task_index]
					.likelihood();
			},
		);

		results.into_iter().sum()
	}

	pub(crate) fn update(&self) -> Result<()> {
		self.likelihoods.iter().try_for_each(|l| l.update())
	}

	pub fn accept(&self) -> Result<()> {
		self.likelihoods.iter().try_for_each(|l| l.accept())
	}

	pub fn reject(&self) -> Result<()> {
		self.likelihoods.iter().try_for_each(|l| l.reject())
	}
}
