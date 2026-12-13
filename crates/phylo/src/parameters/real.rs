use anyhow::Result;
use parking_lot::Mutex;
use pyo3::{basic::CompareOp, prelude::*};
use verbatim::{DynVerbatimWriter, VerbatimReader};

use super::Parameter;
use crate::impl_pyparameter_common;

#[derive(Debug, Clone, Copy)]
pub struct Real {
	value: f64,
	backup: f64,
}

impl Real {
	pub fn new(value: f64) -> Self {
		Self {
			value,
			backup: value,
		}
	}

	pub fn value(&self) -> f64 {
		self.value
	}

	pub fn set(&mut self, new_value: f64) {
		self.value = new_value;
	}

	pub fn scale(&mut self, factor: f64) -> usize {
		self.value *= factor;
		1
	}
}

impl Parameter for Real {
	fn is_changed(&self) -> bool {
		self.value != self.backup
	}

	fn accept(&mut self) {
		self.backup = self.value;
	}

	fn reject(&mut self) {
		self.value = self.backup;
	}

	fn load(
		&mut self,
		reader: &mut VerbatimReader<&mut &[u8]>,
	) -> Result<()> {
		self.value = reader.read_f64()?;
		self.backup = f64::NAN; // so that is_changed is true
		Ok(())
	}

	fn dump(&self, writer: &mut DynVerbatimWriter<'_>) -> Result<()> {
		writer.write_f64(self.value)?;
		Ok(())
	}
}

impl PartialEq for Real {
	fn eq(&self, other: &Self) -> bool {
		self.value == other.value
	}
}

impl PartialOrd for Real {
	fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
		self.value.partial_cmp(&other.value)
	}
}

#[pyclass(name = "Real", module = "aspartik.phylo.parameters", frozen)]
pub struct PyReal {
	inner: Mutex<Real>,
}

impl_pyparameter_common!(PyReal, Real, {
	#[new]
	pub fn new(value: f64) -> Self {
		Self {
			inner: Mutex::new(Real::new(value)),
		}
	}

	fn set(&self, new_value: f64) {
		self.inner().set(new_value)
	}

	fn scale(&self, factor: f64) -> usize {
		self.inner().scale(factor)
	}

	fn __richcmp__(&self, other: f64, op: CompareOp) -> bool {
		let this = self.inner().value();
		match op {
			CompareOp::Lt => this < other,
			CompareOp::Le => this <= other,
			CompareOp::Eq => this == other,
			CompareOp::Ne => this != other,
			CompareOp::Gt => this > other,
			CompareOp::Ge => this >= other,
		}
	}

	fn __float__(&self) -> f64 {
		self.inner().value()
	}

	fn __repr__(&self) -> String {
		format!("Real({})", self.inner().value())
	}
});
