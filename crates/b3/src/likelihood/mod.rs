use anyhow::Result;
use pyo3::prelude::*;

use std::collections::HashMap;

use data::{DnaNucleotide, Msa, seq::Character};

mod clock;
mod compound;
mod dna;
mod gamma;
mod hetero;
mod state;

pub use clock::ClockLikelihood;
pub use compound::CompoundLikelihood;
pub use dna::DnaLikelihood;
pub use gamma::GammaLikelihood;
pub use hetero::HeteroLikelihood;
pub use state::StateLikelihood;

/// A tree which tracks which nodes have to be recalculated
pub trait ReactiveTree: Sync {
	fn edges_to_update(&self) -> Box<dyn Iterator<Item = u32> + '_>;

	fn edge_length(&self, edge: u32) -> f64;

	/// Nodes whose children or child edges have changed
	fn partials_lists(
		&self,
		internals: &mut Vec<u32>,
		children: &mut Vec<[u32; 2]>,
	);

	/// Updated nodes whose parent edge has changed, returns the number of
	/// updated leaves
	fn propagation_lists(
		&self,
		nodes: &mut Vec<u32>,
		children: &mut Vec<[u32; 2]>,
	) -> usize;
}

#[derive(FromPyObject, IntoPyObject)]
pub enum Likelihood {
	Dna(Py<DnaLikelihood>),
	Clock(Py<ClockLikelihood>),
	Gamma(Py<GammaLikelihood>),
	Compound(Py<CompoundLikelihood>),
	Hetero(Py<HeteroLikelihood>),
	State(Py<StateLikelihood>),
}

impl Likelihood {
	pub fn update(&self) -> Result<()> {
		match self {
			Likelihood::Dna(l) => l.get().update(),
			Likelihood::Clock(l) => l.get().update(),
			Likelihood::Gamma(l) => l.get().update(),
			Likelihood::Compound(l) => l.get().update(),
			Likelihood::Hetero(l) => l.get().update(),
			Likelihood::State(l) => l.get().update(),
		}
	}

	pub fn likelihood(&self) -> Result<f64> {
		match self {
			Likelihood::Dna(l) => l.get().likelihood(),
			Likelihood::Clock(l) => l.get().likelihood(),
			Likelihood::Gamma(l) => l.get().likelihood(),
			Likelihood::Compound(l) => l.get().likelihood(),
			Likelihood::Hetero(l) => l.get().likelihood(),
			Likelihood::State(l) => l.get().likelihood(),
		}
	}

	pub fn accept(&self) -> Result<()> {
		match self {
			Likelihood::Dna(l) => l.get().accept(),
			Likelihood::Clock(l) => l.get().accept(),
			Likelihood::Gamma(l) => l.get().accept(),
			Likelihood::Compound(l) => l.get().accept(),
			Likelihood::Hetero(l) => l.get().accept(),
			Likelihood::State(l) => l.get().accept(),
		}
	}

	pub fn reject(&self) -> Result<()> {
		match self {
			Likelihood::Dna(l) => l.get().reject(),
			Likelihood::Clock(l) => l.get().reject(),
			Likelihood::Gamma(l) => l.get().reject(),
			Likelihood::Compound(l) => l.get().reject(),
			Likelihood::Hetero(l) => l.get().reject(),
			Likelihood::State(l) => l.get().reject(),
		}
	}

	pub fn clone_ref(&self, py: Python) -> Self {
		match self {
			Self::Dna(l) => Self::Dna(l.clone_ref(py)),
			Self::Clock(l) => Self::Clock(l.clone_ref(py)),
			Self::Gamma(l) => Self::Gamma(l.clone_ref(py)),
			Self::Compound(l) => Self::Compound(l.clone_ref(py)),
			Self::Hetero(l) => Self::Hetero(l.clone_ref(py)),
			Self::State(l) => Self::State(l.clone_ref(py)),
		}
	}
}

/// Deduplicates sites into unique patterns
///
/// Returns a tuple of
///
/// - A (num_sequences × num_patterns) byte vector, rows are patterns per
///   sequence
/// - Weights per pattern
/// - A vector of pattern index corresponding to each site
fn deduplicate(msa: &Msa<DnaNucleotide>) -> (Vec<u8>, Vec<u32>, Vec<usize>) {
	let mut hashes =
		Vec::<(usize, blake3::Hash)>::with_capacity(msa.num_sites());

	let mut scratch = Vec::<u8>::with_capacity(msa.num_sequences());
	let mut hasher = blake3::Hasher::new();
	for site in 0..msa.num_sites() {
		for seq in msa.sequences() {
			scratch.push(seq[site].into_byte());
		}
		hasher.update(&scratch);
		scratch.clear();

		hashes.push((site, hasher.finalize()));
		hasher.reset();
	}

	// hash -> (index, count)
	let mut map = HashMap::<blake3::Hash, (usize, u32)>::new();

	let mut num_patterns = 0;
	let mut sites_to_patterns = Vec::with_capacity(msa.num_sites());
	for (index, hash) in &hashes {
		if let Some((original, count)) = map.get_mut(hash) {
			// there's an earlier site with the same contents
			*count += 1;
			sites_to_patterns.push(sites_to_patterns[*original]);
		} else {
			map.insert(*hash, (*index, 1));
			sites_to_patterns.push(num_patterns);
			num_patterns += 1;
		}
	}

	let mut pairs: Vec<_> = map.values().collect();
	pairs.sort_by_key(|(index, _)| index);

	let (indices, weights): (Vec<_>, Vec<_>) =
		pairs.iter().copied().copied().unzip();

	let mut leaves =
		Vec::with_capacity(msa.num_sequences() * indices.len());

	fn char_to_u8(ch: DnaNucleotide) -> u8 {
		match ch {
			DnaNucleotide::Gap => 0b1111,
			ch => ch.into_byte(),
		}
	}

	for seq in msa.sequences() {
		for site in indices.iter().copied() {
			let char = seq[site];
			leaves.push(char_to_u8(char))
		}
	}

	(leaves, weights, sites_to_patterns)
}

fn weighted_sum(values: &[f64], weights: &[u32]) -> f64 {
	values.iter()
		.zip(weights)
		.map(|(likelihood, weight)| likelihood * f64::from(*weight))
		.sum()
}

fn log_sum_exp(values: &[f64]) -> f64 {
	let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

	if max == f64::NEG_INFINITY {
		return f64::NEG_INFINITY;
	}

	let sum_exp: f64 = values.iter().map(|&x| (x - max).exp()).sum();

	max + sum_exp.ln()
}
