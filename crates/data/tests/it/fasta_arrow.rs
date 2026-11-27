use arbtest::arbtest;
use bytemuck::cast_slice;
use picoarrow::array::Array;

use data::{
	DnaNucleotide,
	fasta::{Record, arrow::Fastarrow},
};

#[test]
fn empty() {
	let arrow = Fastarrow::<DnaNucleotide>::from_records([]).unwrap();

	assert_eq!(arrow.len(), 0);
	assert!(arrow.is_empty());
}

#[test]
fn basic() {
	let arrow = Fastarrow::from_records([
		&Record::new(">a".to_owned(), vec![DnaNucleotide::Adenine]),
		&Record::new(">b".to_owned(), vec![]),
	])
	.unwrap();

	assert_eq!(arrow.len(), 2);
	assert!(!arrow.is_empty());
	assert_eq!(arrow.description(0), ">a");
	assert_eq!(arrow.description(1), ">b");
	assert_eq!(arrow.sequence(0).unwrap(), &[DnaNucleotide::Adenine]);
	assert_eq!(arrow.sequence(1).unwrap(), &[]);
}

#[test]
fn round_trip() {
	arbtest(|u| {
		let records: Vec<Record<DnaNucleotide>> = u
			.arbitrary_iter::<Record<DnaNucleotide>>()?
			.map(Result::unwrap)
			.collect();

		let arrow = Fastarrow::from_records(&records).unwrap();

		assert_eq!(arrow.len(), records.len());
		assert_eq!(arrow.is_empty(), records.is_empty());
		assert_eq!(arrow.descriptions().len(), records.len());
		assert_eq!(arrow.sequences().len(), records.len());

		for (index, record) in records.iter().enumerate() {
			assert_eq!(
				arrow.description(index),
				record.description()
			);
			assert_eq!(
				arrow.sequence(index).unwrap(),
				record.sequence()
			);
			assert_eq!(
				arrow.descriptions().get(index),
				record.description()
			);
			assert_eq!(
				cast_slice::<DnaNucleotide, u8>(
					record.sequence()
				),
				arrow.sequences().get(index),
			);
		}

		Ok(())
	});
}
