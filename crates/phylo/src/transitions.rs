use anyhow::Result;
use computare_linalg::MatrixRef;

use crate::{parameters::DatedTree, substitution::SubstitutionModel};
use sk::SkSliceBuf;

pub struct Transitions {
	num_states: usize,
	data: SkSliceBuf<f64>,
	frequencies: Box<[f64]>,
}

impl Transitions {
	pub fn new(num_states: usize, len: usize) -> Self {
		let data = SkSliceBuf::new(num_states * num_states, len);
		let frequencies = vec![0.0; num_states].into_boxed_slice();

		Self {
			num_states,
			data,
			frequencies,
		}
	}

	pub fn update(
		&mut self,
		tree: &mut DatedTree,
		substitution: &mut dyn SubstitutionModel,
		clock_rate: impl Fn(u32) -> f64,
	) -> Result<()> {
		let num_states = self.num_states;
		for edge in tree.edges_to_update() {
			let time_length = tree.edge_length(edge);
			let length = time_length * clock_rate(edge);

			let m_ref = MatrixRef::from_slice_mut(
				self.data.update(edge as usize),
				num_states,
				num_states,
			);
			substitution.write_transition(length, m_ref);
		}

		substitution.write_frequencies(&mut self.frequencies);

		Ok(())
	}

	pub fn frequencies(&self) -> &[f64] {
		&self.frequencies
	}

	pub fn accept(&mut self) {
		self.data.accept();
	}

	pub fn reject(&mut self) {
		self.data.reject();
	}

	/// The transition matrix of `edge`
	pub fn matrix(&self, edge: u32) -> &[f64] {
		&self.data[edge as usize]
	}

	/// Write all transition matrices for `edges` to `dst`
	pub fn write_matrices(&self, edges: &[u32], dst: &mut [f64]) {
		let ms = self.num_states * self.num_states;

		let mut offset = 0;
		for &edge in edges {
			let dst_slice = &mut dst[offset..offset + ms];
			dst_slice.copy_from_slice(&self.data[edge as usize]);
			offset += ms;
		}
	}
}
