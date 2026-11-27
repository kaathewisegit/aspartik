use arbitrary::Unstructured;
use arbtest::arbtest;
use bytemuck::cast_slice;

use data::AminoAcid;
use data::DnaNucleotide::{self, *};
use data::seq::*;

#[test]
fn cast_character_slice_empty() {
	let empty: &[u8] = &[];
	let casted: &[DnaNucleotide] = cast_character_slice(empty).unwrap();

	assert!(casted.is_empty());
}

#[test]
fn cast_character_slice_valid() {
	for bytes in [
		vec![],
		vec![0b0001],
		vec![0b0001, 0b0010, 0b0100, 0b1000],
		vec![0b1111; 100],
	] {
		let characters =
			cast_character_slice::<DnaNucleotide>(&bytes).unwrap();

		assert_eq!(
			characters,
			parse_bytes::<DnaNucleotide>(&bytes).unwrap()
		);
		assert_eq!(cast_slice::<DnaNucleotide, u8>(characters), bytes);
	}
}

#[test]
fn cast_character_slice_invalid() {
	let bytes = [0b0001, 0b0010, 0b10000, 0b0100];

	let error = cast_character_slice::<DnaNucleotide>(&bytes).unwrap_err();

	assert!(error.to_string().contains("0x10 at index 2"), "{error}");
}

#[test]
fn cast_character_slice_arbitrary_roundtrip_dna() {
	arbtest(|u: &mut Unstructured<'_>| {
		let characters: Vec<DnaNucleotide> = u.arbitrary()?;
		let bytes = cast_slice::<DnaNucleotide, u8>(&characters);

		let casted =
			cast_character_slice::<DnaNucleotide>(bytes).unwrap();

		assert_eq!(casted, characters);

		Ok(())
	});
}

#[test]
fn cast_character_slice_arbitrary_bytes_dna() {
	arbtest(|u: &mut Unstructured<'_>| {
		let bytes: Vec<u8> = u.arbitrary()?;
		let expected: Option<Vec<DnaNucleotide>> = bytes
			.iter()
			.map(|&byte| DnaNucleotide::from_byte(byte))
			.collect();

		let casted = cast_character_slice::<DnaNucleotide>(&bytes);

		match expected {
			Some(expected) => assert_eq!(casted.unwrap(), expected),
			None => assert!(casted.is_err()),
		}

		Ok(())
	});
}

#[test]
fn cast_character_slice_arbitrary_roundtrip_aa() {
	arbtest(|u: &mut Unstructured<'_>| {
		let amino_acids: Vec<AminoAcid> = u.arbitrary()?;
		let bytes = cast_slice::<AminoAcid, u8>(&amino_acids);

		let casted = cast_character_slice::<AminoAcid>(bytes).unwrap();

		assert_eq!(casted, amino_acids);

		Ok(())
	});
}

#[test]
fn parse_err() {
	parse_str::<DnaNucleotide>("ACTGxACTG").unwrap_err();
}

#[test]
fn test_count() {
	let s = dna![
		"AGCTTTTCATTCTGACTGCAACGGGCAATATGTCTCTGTGTGGATTAAAAAAAGAGTGTCTGATAGCAGC"
	];

	assert_eq!(count(&s, Adenine), 20);
	assert_eq!(count(&s, Cytosine), 12);
	assert_eq!(count(&s, Guanine), 17);
	assert_eq!(count(&s, Thymine), 21);
}

#[test]
fn dna_complement() {
	let mut s = dna!["AAAACCCGGT"];
	reverse_complement(&mut s);

	assert_eq!(s, dna!["ACCGGGTTTT"]);
}

#[test]
fn hamming() {
	let s1 = dna!["GAGCCTACTAACGGGAT"];
	let s2 = dna!["CATCGTAATGACGGCCT"];

	assert_eq!(distance::hamming(&s1, &s2).unwrap(), 7);
}

#[test]
fn index() {
	let mut s = parse_str("ACGT").unwrap();
	assert_eq!(s[0], Adenine);
	assert_eq!(s[1], Cytosine);
	assert_eq!(s[2], Guanine);
	assert_eq!(s[3], Thymine);

	s[0] = Thymine;
	s[1] = Cytosine;
	s[2] = Guanine;
	s[3] = Adenine;
	assert_eq!(s[0], Thymine);
	assert_eq!(s[1], Cytosine);
	assert_eq!(s[2], Guanine);
	assert_eq!(s[3], Adenine);
}
