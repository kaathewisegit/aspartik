use pyo3::prelude::*;

use util::atomic::MonotonicF64;

#[allow(unused)]
#[pyclass(module = "aspartik.ml", frozen)]
pub struct Searcher {
	likelihood: MonotonicF64,
}
