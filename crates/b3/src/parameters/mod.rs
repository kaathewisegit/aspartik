use anyhow::Result;
use data::tree::Node;
use parking_lot::{MappedRwLockWriteGuard, RwLockWriteGuard};
use pyo3::{ffi::PyObject, prelude::*};
use verbatim::{DynVerbatimWriter, VerbatimReader};

mod class_vector;
mod int_vector;
mod real;
mod real_vector;
mod referents;
mod tree;

pub use class_vector::{ClassVector, PyClassVector};
pub use int_vector::{IntVector, PyIntVector};
pub use real::{PyReal, Real};
pub use real_vector::{PyRealVector, RealVector};
pub use referents::{MRCA, Root};
pub use tree::{
	DatedTree, MutableTree, PyDatedTree, PyUndatedTree, Tree, UndatedTree,
};

pub trait Parameter {
	fn is_changed(&self) -> bool;

	fn accept(&mut self);

	fn reject(&mut self);

	fn load(
		&mut self,
		reader: &mut VerbatimReader<&mut &[u8]>,
	) -> Result<()>;

	fn dump(&self, writer: &mut DynVerbatimWriter<'_>) -> Result<()>;
}

#[macro_export]
macro_rules! impl_pyparameter_common {
	($pytype:ty, $type:ty, { $($rest:item)* }) => {
		impl $pytype {
			pub fn read(
				&self,
			) -> parking_lot::RwLockReadGuard<'_, $type> {
				self.inner.read()
			}

			pub fn write(
				&self,
			) -> parking_lot::RwLockWriteGuard<'_, $type> {
				self.inner.write()
			}
		}

		#[pymethods]
		impl $pytype {
			pub fn is_changed(&self) -> bool {
				self.read().is_changed()
			}

			pub fn load(&self, mut bytes: &[u8]) -> Result<()> {
				let mut reader = VerbatimReader::new(&mut bytes);
				self.write().load(&mut reader)
			}

			pub fn dump(&self) -> Result<Vec<u8>> {
				use std::io::Write;

				let mut out = Vec::new();
				let mut writer = verbatim::VerbatimWriter::<&mut dyn Write>::new(&mut out);
				self.read().dump(&mut writer)?;
				Ok(out)
			}

			pub fn accept(&self) {
				self.write().accept();
			}

			pub fn reject(&self) {
				self.write().reject();
			}

			$($rest)*
		}
	};
}

#[derive(FromPyObject, IntoPyObject)]
pub enum PyParameter {
	ClassVector(Py<PyClassVector>),
	Real(Py<PyReal>),
	RealVector(Py<PyRealVector>),
	IntVector(Py<PyIntVector>),
	DatedTree(Py<PyDatedTree>),
	UndatedTree(Py<PyUndatedTree>),
}

impl PyParameter {
	pub fn into_py_any(&self, py: Python) -> Py<PyAny> {
		match self {
			Self::ClassVector(p) => p.clone_ref(py).into(),
			Self::Real(p) => p.clone_ref(py).into(),
			Self::RealVector(p) => p.clone_ref(py).into(),
			Self::IntVector(p) => p.clone_ref(py).into(),
			Self::DatedTree(p) => p.clone_ref(py).into(),
			Self::UndatedTree(p) => p.clone_ref(py).into(),
		}
	}

	pub fn as_ptr(&self) -> *mut PyObject {
		match self {
			Self::ClassVector(p) => p.as_ptr(),
			Self::Real(p) => p.as_ptr(),
			Self::RealVector(p) => p.as_ptr(),
			Self::IntVector(p) => p.as_ptr(),
			Self::DatedTree(p) => p.as_ptr(),
			Self::UndatedTree(p) => p.as_ptr(),
		}
	}

	pub fn as_dyn(&self) -> MappedRwLockWriteGuard<'_, dyn Parameter> {
		match self {
			Self::ClassVector(p) => {
				RwLockWriteGuard::map(p.get().write(), |m| {
					m as &mut dyn Parameter
				})
			}
			Self::Real(p) => {
				RwLockWriteGuard::map(p.get().write(), |m| {
					m as &mut dyn Parameter
				})
			}
			Self::RealVector(p) => {
				RwLockWriteGuard::map(p.get().write(), |m| {
					m as &mut dyn Parameter
				})
			}
			Self::IntVector(p) => {
				RwLockWriteGuard::map(p.get().write(), |m| {
					m as &mut dyn Parameter
				})
			}
			Self::DatedTree(p) => {
				RwLockWriteGuard::map(p.get().write(), |m| {
					m as &mut dyn Parameter
				})
			}
			Self::UndatedTree(p) => {
				RwLockWriteGuard::map(p.get().write(), |m| {
					m as &mut dyn Parameter
				})
			}
		}
	}
}
