use arbitrary::Arbitrary;
use arbtest::arbtest;

use std::ops::Index;

use sk::SkSliceBuf;

struct Model {
	values: Vec<u8>,
	backup: Vec<u8>,
	size: usize,
}

impl Model {
	fn new(size: usize, len: usize) -> Self {
		Self {
			values: vec![0; size * len],
			backup: vec![0; size * len],
			size,
		}
	}

	fn update(&mut self, index: usize, values: &[u8]) {
		let size = self.size;
		self.values[index * size..(index + 1) * size]
			.copy_from_slice(values);
	}

	fn accept(&mut self) {
		self.backup.copy_from_slice(&self.values);
	}

	fn reject(&mut self) {
		self.values.copy_from_slice(&self.backup);
	}
}

impl Index<usize> for Model {
	type Output = [u8];

	fn index(&self, index: usize) -> &[u8] {
		let size = self.size;
		&self.values[index * size..(index + 1) * size]
	}
}

#[test]
fn basic() {
	let mut buf = SkSliceBuf::<u32>::new(3, 2);

	assert_eq!(buf[0], [0; 3]);
	assert_eq!(buf[1], [0; 3]);

	buf.update(0).copy_from_slice(&[1, 2, 3]);
	assert_eq!(buf[0], [1, 2, 3]);

	buf.reject();
	assert_eq!(buf[0], [0; 3]);

	buf.update(0).copy_from_slice(&[1, 2, 3]);
	buf.accept();
	buf.update(1).copy_from_slice(&[4, 5, 6]);
	assert_eq!(buf[1], [4, 5, 6]);
	buf.reject();
	assert_eq!(buf[0], [1, 2, 3]);
	assert_eq!(buf[1], [0; 3]);
}

#[test]
fn randomized() {
	arbtest(|u| {
		let size = u.int_in_range(1..=100)?;
		let len = u.int_in_range(1..=1_000)?;
		let mut buf = SkSliceBuf::<u8>::new(size, len);
		let mut model = Model::new(size, len);

		for _ in 0..u.int_in_range(1000..=10_000)? {
			match u.arbitrary::<u8>()? {
				0..2 => {
					buf.accept();
					model.accept();
				}
				2..4 => {
					buf.reject();
					model.reject();
				}
				4.. => {
					let index = u.choose_index(len)?;
					let values = (0..size)
						.map(|_| u8::arbitrary(u))
						.collect::<Result<Vec<_>, _>>(
						)?;

					buf.update(index)
						.copy_from_slice(&values);
					model.update(index, &values);
				}
			}

			for index in 0..len {
				assert_eq!(buf[index], model[index]);
			}
		}

		Ok(())
	})
	.size_min(2u32.pow(16));
}
