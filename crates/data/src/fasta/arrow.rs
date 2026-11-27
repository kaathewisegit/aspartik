use anyhow::{Result, ensure};
use bytemuck::cast_slice;
use picoarrow::array::{Array, ArrayBinary, ArrayUtf8, NonNullable};

use std::marker::PhantomData;

use super::Record;
use crate::seq::{Character, cast_character_slice};

/// FASTA records .in an arrow format
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fastarrow<C: Character> {
	descriptions: ArrayUtf8<NonNullable>,
	// INVARIANT: all bytes are valid C characters
	sequences: ArrayBinary<NonNullable>,
	_marker: PhantomData<C>,
}

impl<C: Character> Fastarrow<C> {
	pub fn from_records<'a, I>(records: I) -> Result<Self>
	where
		I: IntoIterator<Item = &'a Record<C>>,
	{
		let mut descriptions = ArrayUtf8::<NonNullable>::new();
		let mut sequences = ArrayBinary::<NonNullable>::new();

		for record in records {
			descriptions.push(record.description())?;
			sequences.push(cast_slice(record.sequence()))?;
		}

		ensure!(descriptions.len() == sequences.len());

		Ok(Self {
			descriptions,
			sequences,
			_marker: PhantomData,
		})
	}

	pub fn len(&self) -> usize {
		self.descriptions.len()
	}

	pub fn is_empty(&self) -> bool {
		self.descriptions.is_empty()
	}

	pub fn descriptions(&self) -> &ArrayUtf8<NonNullable> {
		&self.descriptions
	}

	pub fn sequences(&self) -> &ArrayBinary<NonNullable> {
		&self.sequences
	}

	/// Returns the description the `index`th record
	///
	/// # Panics
	///
	/// Panics if `index` is out of bounds.
	pub fn description(&self, index: usize) -> &str {
		self.descriptions.get(index)
	}

	/// Returns the sequence the `index`th record
	///
	/// # Panics
	///
	/// Panics if `index` is out of bounds.
	pub fn sequence(&self, index: usize) -> Result<&[C]> {
		let bytes = self.sequences.get(index);
		cast_character_slice::<C>(bytes)
	}
}
