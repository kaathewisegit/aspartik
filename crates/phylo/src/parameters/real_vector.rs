use anyhow::Result;
use parking_lot::RwLock;
use pyo3::{exceptions::PyIndexError, prelude::*, types::PyType};

use std::{fmt::Write as _, ops::Index, slice::Iter};

use super::Parameter;
use crate::impl_pyparameter_common;
use sk::EpochBuf;
use util::py_bail;
use verbatim::{DynVerbatimWriter, VerbatimReader};

#[derive(Debug, Clone)]
pub struct RealVector {
	values: EpochBuf<f64>,
}

#[expect(clippy::len_without_is_empty)]
impl RealVector {
	pub fn new(values: Vec<f64>) -> Self {
		Self {
			values: values.into(),
		}
	}

	pub fn len(&self) -> usize {
		self.values.len()
	}

	pub fn set(&mut self, index: usize, value: f64) {
		self.values[index] = value;
	}

	pub fn iter(&self) -> Iter<'_, f64> {
		self.values.iter()
	}
}

impl Index<usize> for RealVector {
	type Output = f64;

	fn index(&self, index: usize) -> &f64 {
		&self.values[index]
	}
}

impl Parameter for RealVector {
	fn is_changed(&self) -> bool {
		self.values.is_changed()
	}

	fn accept(&mut self) {
		self.values.accept()
	}

	fn reject(&mut self) {
		self.values.reject()
	}

	fn load(
		&mut self,
		reader: &mut VerbatimReader<&mut &[u8]>,
	) -> Result<()> {
		for i in 0..self.len() {
			self.set(i, f64::NAN);
		}
		self.accept();

		for i in 0..self.len() {
			let value = reader.read_f64()?;
			self.set(i, value);
		}

		Ok(())
	}

	fn dump(&self, writer: &mut DynVerbatimWriter<'_>) -> Result<()> {
		for i in 0..self.len() {
			writer.write_f64(self[i])?;
		}
		Ok(())
	}
}

#[pyclass(name = "RealVector", module = "aspartik.phylo.parameters", frozen)]
pub struct PyRealVector {
	inner: RwLock<RealVector>,
}

impl_pyparameter_common!(PyRealVector, RealVector, {
	#[new]
	#[pyo3(signature = (*values))]
	fn new(values: Vec<f64>) -> Result<Self> {
		Ok(Self {
			inner: RwLock::new(RealVector::new(values)),
		})
	}

	#[classmethod]
	fn repeat(_cls: Py<PyType>, value: f64, length: usize) -> Result<Self> {
		Ok(Self {
			inner: RwLock::new(RealVector::new(vec![
				value;
				length
			])),
		})
	}

	fn is_bound(&self, lower: f64, upper: f64) -> bool {
		let this = &*self.read();
		this.values.iter().all(|&v| v >= lower)
			&& this.values.iter().all(|&v| v < upper)
	}

	fn __len__(&self) -> usize {
		self.read().len()
	}

	fn __getitem__(&self, index: usize) -> PyResult<f64> {
		let inner = &*self.read();
		if index >= inner.len() {
			py_bail!(PyIndexError, "Index out of bounds")
		}

		Ok(inner.values[index])
	}

	fn __setitem__(&self, index: usize, value: f64) {
		self.write().set(index, value);
	}

	fn __repr__(&self) -> Result<String> {
		let mut out = String::from("RealVector(");
		let inner = self.read();
		for i in 0..inner.len() {
			write!(out, "{}", inner[i])?;
			if i != inner.len() - 1 {
				write!(out, ", ")?;
			}
		}
		out.push(')');
		Ok(out)
	}

	fn __eq__(&self, other: Vec<f64>) -> bool {
		let inner = self.read();
		if inner.len() != other.len() {
			return false;
		}
		for i in 0..inner.len() {
			if inner[i] != other[i] {
				return false;
			}
		}
		true
	}
});
