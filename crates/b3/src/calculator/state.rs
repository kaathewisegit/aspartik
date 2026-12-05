use anyhow::Result;
use computare_buffer::Buffer;
use computare_linalg::{
	Matrix, MatrixRef, Vector,
	ops::{apply_left, scale_vec, vec_dot_u, vec_hadamard_u, vec_max_abs},
};
use parking_lot::MutexGuard;
use sk::EditBuf;

use std::slice::{from_raw_parts, from_raw_parts_mut};

use crate::{
	Transitions,
	parameters::{DatedTree, UpdateScratch},
};

pub struct StateCalculator {
	num_states: usize,
	num_leaves: u32,

	edits: EditBuf,

	/// Internal nodes updated in the current proposal
	internals: Vec<u32>,
	/// Children of `internals`
	children: Vec<[u32; 2]>,

	scratch: UpdateScratch,

	/// State of each leaf, must be less than `size`
	values: Vec<u8>,
	/// Partial likelihood vectors for internal nodes
	partials: Buffer<f64, 32>,

	likelihood: f64,

	scales: Vec<bool>,
	scale_sum: u32,
	scale_sum_backup: u32,

	/// Scaling threshold on logarithmic scale
	scale_ln: u32,
	/// `e^(-scale_ln)`
	scale_threshold: f64,
	/// `e^scale_ln`
	scale_mult: f64,
}

impl StateCalculator {
	pub fn likelihood(
		&mut self,
		tree: MutexGuard<DatedTree>,
		transitions: &Transitions,
	) -> Result<f64> {
		tree.partials_lists(
			&mut self.scratch,
			&mut self.internals,
			&mut self.children,
		);
		drop(tree);

		self.set_selectors();

		let num_states = self.num_states;
		let num_leaves = self.num_leaves;
		let values = self.values.as_slice();
		let edits = &self.edits;
		let partials = self.partials.as_mut_slice();
		let partials_ptr = partials.as_mut_ptr();
		let scales = self.scales.as_mut_slice();

		macro_rules! offset {
			($index:expr) => {{
				let index = $index as usize;
				(index * 2 + edits.offset(index)) * num_states
			}};
		}

		let mut prod_right = vec![0.0; num_states];
		let prod_right = prod_right.as_mut_slice();

		for (i, &internal) in self.internals.iter().enumerate() {
			let [left, right] = self.children[i];
			let index = internal - num_leaves;

			let offset = offset!(index);
			// SAFETY: `offset + num_states` is within `partials`
			let out = unsafe {
				from_raw_parts_mut(
					partials_ptr.add(offset),
					num_states,
				)
			};
			let (scale_new, scale_old) = {
				let (a, b) = scales[index as usize * 2..]
					.split_at_mut(1);
				if edits.offset(index as usize) == 0 {
					(&mut a[0], &b[0])
				} else {
					(&mut b[0], &a[0])
				}
			};

			let transition_left = MatrixRef::from_slice(
				transitions.matrix(left),
				num_states,
				num_states,
			);
			let transition_right = MatrixRef::from_slice(
				transitions.matrix(right),
				num_states,
				num_states,
			);

			if right < num_leaves {
				// leaves
				let left_value = values[left as usize] as usize;
				let right_value =
					values[right as usize] as usize;

				for (j, out) in out.iter_mut().enumerate() {
					*out = *transition_left
						.at(j, left_value)
						* *transition_right
							.at(j, right_value);
				}
			} else if left < num_leaves {
				// leaf/internal
				let left_value = values[left as usize] as usize;
				let right_offset = offset!(right - num_leaves);
				let partial_right = &partials[right_offset
					..right_offset + num_states];

				// SAFETY: all slices have length `size`
				unsafe {
					apply_left(
						transition_right,
						partial_right,
						out,
					);
					for j in 0..num_states {
						*out.at_mut_u(j) *=
							*transition_left.at(
								j, left_value,
							);
					}
				}
			} else {
				// internals
				let left_offset = offset!(left - num_leaves);
				let right_offset = offset!(right - num_leaves);
				let partial_left = &partials
					[left_offset..left_offset + num_states];
				let partial_right = &partials[right_offset
					..right_offset + num_states];

				// SAFETY: all slices have length `size`
				unsafe {
					apply_left(
						transition_right,
						partial_right,
						prod_right,
					);
					apply_left(
						transition_left,
						partial_left,
						out,
					);
					let out_ro = from_raw_parts(
						out.as_ptr(),
						num_states,
					);
					vec_hadamard_u(out_ro, prod_right, out);
				}
			}

			scale(
				out,
				scale_new,
				*scale_old,
				&mut self.scale_sum,
				self.scale_threshold,
				self.scale_mult,
			);
		}

		let root = *self.internals.last().unwrap();
		let offset = offset!(root - num_leaves);
		let partial_root = &partials[offset..offset + num_states];

		// SAFETY: both slices have length `size`
		let prod = unsafe {
			vec_dot_u(transitions.frequencies(), partial_root)
		};
		self.likelihood =
			prod.ln() - f64::from(self.scale_sum * self.scale_ln);

		Ok(self.likelihood)
	}

	pub fn accept(&mut self) -> Result<()> {
		self.edits.accept();
		self.scale_sum_backup = self.scale_sum;

		Ok(())
	}

	pub fn num_states(&self) -> usize {
		self.num_states
	}

	pub fn num_internals(&self) -> usize {
		self.edits.len()
	}

	pub fn write_normalized(&self, index: usize, out: &mut [f64]) {
		let offset = (index * 2 + self.edits.offset(index))
			* self.num_states;
		out.copy_from_slice(
			&self.partials.as_slice()
				[offset..offset + self.num_states],
		);

		let sum: f64 = out.iter().sum();
		if sum > 0.0 {
			scale_vec(out, 1.0 / sum);
		}
	}

	pub fn reject(&mut self) -> Result<()> {
		self.edits.reject();
		self.scale_sum = self.scale_sum_backup;

		Ok(())
	}

	fn set_selectors(&mut self) {
		for &node in &self.internals {
			let idx = node - self.num_leaves;
			self.edits.set_edited(idx as usize);
		}
	}

	pub fn new(size: usize, values: Vec<u8>, scale_ln: u32) -> Self {
		let num_leaves = values.len();
		let num_internals = num_leaves - 1;
		let num_states = size;

		let partials =
			Buffer::<_, 32>::zeroed(size * num_internals * 2);
		let scales = vec![false; num_internals * 2];

		Self {
			num_states,
			num_leaves: num_leaves as u32,

			edits: EditBuf::new(num_internals),

			internals: Vec::new(),
			children: Vec::new(),
			scratch: UpdateScratch::new(),

			values,
			partials,

			likelihood: f64::NAN,

			scales,
			scale_sum: 0,
			scale_sum_backup: 0,

			scale_ln,
			scale_threshold: (-f64::from(scale_ln)).exp(),
			scale_mult: f64::from(scale_ln).exp(),
		}
	}
}

fn scale(
	out: &mut [f64],
	scale_new: &mut bool,
	scale_old: bool,
	scale_sum: &mut u32,
	threshold: f64,
	mult: f64,
) {
	if vec_max_abs(out) < threshold {
		scale_vec(out, mult);
		if !scale_old {
			*scale_sum += 1;
		}
		*scale_new = true;
	} else {
		if scale_old {
			*scale_sum -= 1;
		}
		*scale_new = false;
	}
}
