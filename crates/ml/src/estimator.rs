#![expect(unused)]

use pyo3::prelude::*;

use phylo::{likelihood::Likelihood, parameters::PyParameter};
use rng::PyRng;
use util::atomic::{MonotonicF64, MonotonicUsize};

#[pyclass(module = "aspartik.ml", frozen)]
pub struct Estimator {
	prev: MonotonicF64,
	step: MonotonicUsize,
	// TODO: temperature

	// TODO: operators
	rng: Py<PyRng>,
	likelihood: Likelihood,

	parameters: Vec<PyParameter>,
}

impl Estimator {
	fn run(&self) {}
}
