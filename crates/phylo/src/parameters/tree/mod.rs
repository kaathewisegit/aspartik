use anyhow::Result;
use pyo3::{prelude::*, pyclass, pymethods};
use util::atomic::MonotonicU32;

use data::tree::{Internal, Leaf, Node};

pub mod dated;
pub mod undated;

pub use dated::{DatedTree, PyDatedTree};
pub use undated::{PyUndatedTree, UndatedTree};

macro_rules! make_iterator {
	($name: ident, $t: tt) => {
		#[pyclass(frozen, module = "aspartik.phylo.tree")]
		pub(super) struct $name {
			current: MonotonicU32,
			end: u32,
		}

		impl $name {
			pub fn new(start: u32, end: u32) -> Self {
				Self {
					current: start.into(),
					end,
				}
			}
		}

		#[pymethods]
		impl $name {
			fn __iter__(this: PyRef<Self>) -> PyRef<Self> {
				this
			}

			fn __next__(&self) -> Option<$t> {
				let out = self.current.load();
				if out == self.end {
					return None;
				}
				self.current.add(1);
				Some($t(out))
			}
		}
	};
}

make_iterator!(InternalsIter, Internal);
make_iterator!(LeavesIter, Leaf);

#[pyclass(frozen, module = "aspartik.phylo.tree")]
pub(super) struct NodesIter {
	current: MonotonicU32,
	end: u32,
	num_leaves: u32,
}

impl NodesIter {
	pub fn new(start: u32, end: u32, num_leaves: u32) -> Self {
		Self {
			current: start.into(),
			end,
			num_leaves,
		}
	}
}

#[pymethods]
impl NodesIter {
	fn __iter__(this: PyRef<Self>) -> PyRef<Self> {
		this
	}

	fn __next__<'py>(
		&self,
		py: Python<'py>,
	) -> Result<Option<Bound<'py, PyAny>>> {
		let current = self.current.load();
		if current == self.end {
			return Ok(None);
		}
		let out = Node(current);

		self.current.add(1);

		out.into_pyobject(py, self.num_leaves).map(Some)
	}
}
