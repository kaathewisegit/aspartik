use anyhow::{Context, Result, bail};
use data::tree::RootedTree;
use parking_lot::Mutex;
use picoarrow::{
	Field, Schema,
	array::{
		Array, ArrayF64, ArrayFixedSizeList, ArrayI64, ArrayU32,
		ArrayU64, NonNullable,
	},
	ipc::{Compression, FileWriter},
};
use pyo3::{prelude::*, types::PyDict};

use std::{
	env::consts::{ARCH, OS},
	fs::{File, OpenOptions},
	io::BufWriter,
	path::PathBuf,
};

use crate::{
	likelihood::{ClockLikelihood, HeteroLikelihood, StateLikelihood},
	parameters::{
		MutableTree, PyClassVector, PyDatedTree, PyIntVector, PyReal,
		PyRealVector, PyUndatedTree,
	},
};
use crate::{mcmc::Mcmc, priors::PyPrior};
use util::seconds_since_unix;

type NodePartials = ArrayFixedSizeList<ArrayF64<NonNullable>, NonNullable>;
type PartialsArray = ArrayFixedSizeList<NodePartials, NonNullable>;
type PatternLikelihoods =
	ArrayFixedSizeList<ArrayF64<NonNullable>, NonNullable>;
type PatternLikelihoodsArray =
	ArrayFixedSizeList<PatternLikelihoods, NonNullable>;

pub fn metadata() -> Vec<(String, String)> {
	vec![
		("aspartik".to_owned(), env!("CARGO_PKG_VERSION").to_string()),
		("os".to_owned(), OS.to_owned()),
		("arch".to_owned(), ARCH.to_owned()),
		("time".to_owned(), format!("{}", seconds_since_unix())),
	]
}

enum LoggedArray {
	Real {
		real: Py<PyReal>,
		array: ArrayF64<NonNullable>,
	},
	RealVector {
		vector: Py<PyRealVector>,
		array: ArrayFixedSizeList<ArrayF64<NonNullable>, NonNullable>,
	},
	IntVector {
		vector: Py<PyIntVector>,
		array: ArrayFixedSizeList<ArrayI64<NonNullable>, NonNullable>,
	},
	ClassVector {
		classvec: Py<PyClassVector>,
		array: ArrayFixedSizeList<ArrayU32<NonNullable>, NonNullable>,
	},
	Tree {
		tree: Py<PyDatedTree>,
		parents: ArrayFixedSizeList<ArrayU32<NonNullable>, NonNullable>,
		heights: ArrayFixedSizeList<ArrayF64<NonNullable>, NonNullable>,
		length: ArrayF64<NonNullable>,
		height: ArrayF64<NonNullable>,
	},
	UndatedTree {
		tree: Py<PyUndatedTree>,
		parents: ArrayFixedSizeList<ArrayU32<NonNullable>, NonNullable>,
		lengths: ArrayFixedSizeList<ArrayF64<NonNullable>, NonNullable>,
		length: ArrayF64<NonNullable>,
	},
	Prior {
		prior: Box<PyPrior>,
		array: ArrayF64<NonNullable>,
	},
	ClockLikelihood {
		likelihood: Py<ClockLikelihood>,
		spread: ArrayF64<NonNullable>,
		height: ArrayF64<NonNullable>,
	},
	StateLikelihood {
		likelihood: Py<StateLikelihood>,
		array: PartialsArray,
	},
	HeteroLikelihood {
		likelihood: Py<HeteroLikelihood>,
		array: PatternLikelihoodsArray,
	},
}

fn write_state_likelihood(
	likelihood: &StateLikelihood,
	array: &mut PartialsArray,
) -> Result<()> {
	let calculator = likelihood.calculator.lock();

	let mut buffer = vec![0.0; calculator.num_states()];
	array.push(|nodes| {
		for index in 0..calculator.num_internals() {
			calculator.write_normalized(index, &mut buffer);
			nodes.push(|state| state.extend_from_slice(&buffer))
				.expect("wrong number of states");
		}
	})?;

	Ok(())
}

struct Item {
	name: String,
	array: LoggedArray,
}

impl Item {
	fn update(&mut self) -> Result<()> {
		match &mut self.array {
			LoggedArray::Real { real, array } => {
				array.push(real.get().read().value());
			}
			LoggedArray::RealVector { vector, array } => {
				let vector = vector.get().read();
				array.push(|n| {
					for i in 0..vector.len() {
						n.push(vector[i]);
					}
				})?;
			}
			LoggedArray::ClassVector { classvec, array } => {
				let classvec = classvec.get().read();
				array.push(|n| {
					for i in 0..classvec.len() {
						n.push(classvec[i]);
					}
				})?;
			}
			LoggedArray::IntVector { vector, array } => {
				let vector = vector.get().read();
				array.push(|n| {
					for i in 0..vector.len() {
						n.push(vector[i]);
					}
				})?;
			}
			LoggedArray::Prior { prior, array } => {
				let value = prior.probability()?;
				array.push(value);
			}
			LoggedArray::ClockLikelihood {
				likelihood,
				spread,
				height,
			} => {
				let likelihood = likelihood.get();
				spread.push(likelihood.root_spread());
				height.push(likelihood.root_height());
			}
			LoggedArray::Tree {
				tree,
				parents,
				heights,
				length,
				height,
			} => {
				let tree = &*tree.get().read();
				length.push(tree.total_length());
				height.push(tree.height_of(*tree.root()));
				parents.push(|n| {
					n.extend_from_slice(
						tree.parents_slice(),
					)
				})?;
				heights.push(|n| {
					n.extend_from_slice(
						tree.heights_slice(),
					)
				})?;
			}
			LoggedArray::UndatedTree {
				tree,
				parents,
				lengths,
				length,
			} => {
				let tree = &*tree.get().read();
				length.push(tree.total_length());
				parents.push(|n| {
					n.extend_from_slice(
						tree.parents_slice(),
					)
				})?;
				lengths.push(|n| {
					n.extend_from_slice(
						tree.lengths_slice(),
					)
				})?;
			}
			LoggedArray::StateLikelihood { likelihood, array } => {
				write_state_likelihood(
					likelihood.get(),
					array,
				)?;
			}
			LoggedArray::HeteroLikelihood { likelihood, array } => {
				likelihood
					.get()
					.write_pattern_likelihoods(array);
			}
		}

		Ok(())
	}

	fn memory_size(&self) -> usize {
		match &self.array {
			LoggedArray::Real { array, .. } => array.memory_size(),
			LoggedArray::RealVector { array, .. } => {
				array.memory_size()
			}
			LoggedArray::IntVector { array, .. } => {
				array.memory_size()
			}
			LoggedArray::ClassVector { array, .. } => {
				array.memory_size()
			}
			LoggedArray::Prior { array, .. } => array.memory_size(),
			LoggedArray::ClockLikelihood {
				spread, height, ..
			} => spread.memory_size() + height.memory_size(),
			LoggedArray::UndatedTree {
				parents,
				lengths,
				length,
				..
			} => {
				parents.memory_size()
					+ lengths.memory_size()
					+ length.memory_size()
			}
			LoggedArray::Tree {
				parents,
				heights,
				length,
				height,
				..
			} => {
				parents.memory_size()
					+ heights.memory_size()
					+ length.memory_size()
					+ height.memory_size()
			}
			LoggedArray::StateLikelihood { array, .. } => {
				array.memory_size()
			}
			LoggedArray::HeteroLikelihood { array, .. } => {
				array.memory_size()
			}
		}
	}
}

#[pyclass(module = "aspartik.b3.callbacks", frozen)]
pub struct TraceWriter {
	items: Mutex<Vec<Item>>,

	step: Mutex<ArrayU64<NonNullable>>,
	posterior: Mutex<ArrayF64<NonNullable>>,
	prior: Mutex<ArrayF64<NonNullable>>,
	likelihood: Mutex<ArrayF64<NonNullable>>,

	writer: Mutex<FileWriter<BufWriter<File>>>,

	#[pyo3(get)]
	every: usize,
}

#[pymethods]
impl TraceWriter {
	#[new]
	#[pyo3(signature = (items, path,
		*,
        	zstd = false, overwrite = false, every
	))]
	fn new(
		items: Bound<'_, PyDict>,
		path: PathBuf,
		zstd: bool,
		overwrite: bool,
		every: usize,
	) -> Result<Self> {
		let mut items_v = Vec::new();

		for (key, val) in items {
			let name = key.extract::<String>()?;
			if matches!(
				name.as_str(),
				"step" | "posterior" | "prior" | "likelihood"
			) {
				bail!(
					"Columns cannot be named 'step', 'posterior', 'prior', or 'likelihood'"
				);
			}
			if name.contains(':') {
				bail!(
					"Column names cannot contain ':', got {name}"
				);
			}

			let array = if let Ok(real) = val.cast::<PyReal>() {
				LoggedArray::Real {
					real: real.clone().unbind(),
					array: ArrayF64::new(),
				}
			} else if let Ok(real_vector) =
				val.cast::<PyRealVector>()
			{
				let size =
					real_vector.get().read().len() as i32;
				LoggedArray::RealVector {
					vector: real_vector.clone().unbind(),
					array: ArrayFixedSizeList::new(
						ArrayF64::new(),
						size,
					),
				}
			} else if let Ok(int_vector) = val.cast::<PyIntVector>()
			{
				let size = int_vector.get().read().len() as i32;

				LoggedArray::IntVector {
					vector: int_vector.clone().unbind(),
					array: ArrayFixedSizeList::new(
						ArrayI64::new(),
						size,
					),
				}
			} else if let Ok(class_vector) =
				val.cast::<PyClassVector>()
			{
				let size =
					class_vector.get().read().len() as i32;
				LoggedArray::ClassVector {
					classvec: class_vector.clone().unbind(),
					array: ArrayFixedSizeList::new(
						ArrayU32::new(),
						size,
					),
				}
			} else if let Ok(tree) = val.cast::<PyDatedTree>() {
				let num_nodes = tree.get().num_nodes();
				LoggedArray::Tree {
					tree: tree.clone().unbind(),
					parents: ArrayFixedSizeList::new(
						ArrayU32::new(),
						num_nodes as i32,
					),
					heights: ArrayFixedSizeList::new(
						ArrayF64::new(),
						num_nodes as i32,
					),
					length: ArrayF64::new(),
					height: ArrayF64::new(),
				}
			} else if let Ok(tree) = val.cast::<PyUndatedTree>() {
				let num_nodes = tree.get().num_nodes() as i32;
				LoggedArray::UndatedTree {
					tree: tree.clone().unbind(),
					parents: ArrayFixedSizeList::new(
						ArrayU32::new(),
						num_nodes,
					),
					lengths: ArrayFixedSizeList::new(
						ArrayF64::new(),
						num_nodes,
					),
					length: ArrayF64::new(),
				}
			} else if let Ok(likelihood) =
				val.cast::<StateLikelihood>()
			{
				let num_states =
					likelihood.get().num_states() as i32;
				let num_internals =
					likelihood.get().num_internals() as i32;

				LoggedArray::StateLikelihood {
					likelihood: likelihood.clone().unbind(),
					array: ArrayFixedSizeList::new(
						ArrayFixedSizeList::new(
							ArrayF64::new(),
							num_states,
						),
						num_internals,
					),
				}
			} else if let Ok(likelihood) =
				val.cast::<HeteroLikelihood>()
			{
				let num_patterns =
					likelihood.get().num_patterns() as i32;
				let num_categories =
					likelihood.get().num_categories()
						as i32;

				LoggedArray::HeteroLikelihood {
					likelihood: likelihood.clone().unbind(),
					array: ArrayFixedSizeList::new(
						ArrayFixedSizeList::new(
							ArrayF64::new(),
							num_categories,
						),
						num_patterns,
					),
				}
			} else if let Ok(prior) = val.extract::<PyPrior>() {
				LoggedArray::Prior {
					prior: Box::new(prior),
					array: ArrayF64::new(),
				}
			} else if let Ok(likelihood) =
				val.cast::<ClockLikelihood>()
			{
				LoggedArray::ClockLikelihood {
					likelihood: likelihood.clone().unbind(),
					spread: ArrayF64::new(),
					height: ArrayF64::new(),
				}
			} else {
				bail!(
					"`TraceWriter` doesn't support type {}",
					val.get_type().name()?
				);
			};

			items_v.push(Item { name, array });
		}

		let compression = if zstd {
			Compression::Zstd(5)
		} else {
			Compression::None
		};

		if path.is_file() && path.exists() && !overwrite {
			bail!(
				"File {path:?} already exists. Add `overwrite=True` to replace it"
			);
		}

		let file = OpenOptions::new()
			.write(true)
			.create(true)
			.truncate(true)
			.create_new(!overwrite)
			.open(&path)
			.with_context(|| {
				format!(
					"Failed to create the trace file {}",
					path.display()
				)
			})?;
		let writer = BufWriter::new(file);

		let step = ArrayU64::new();
		let posterior = ArrayF64::new();
		let prior = ArrayF64::new();
		let likelihood = ArrayF64::new();

		let mut fields: Vec<Field> = vec![
			step.make_field("step"),
			posterior.make_field("posterior"),
			prior.make_field("prior"),
			likelihood.make_field("likelihood"),
		];
		items_to_fields(&items_v, &mut fields);

		let mut schema = Schema::from_fields(fields);
		schema.custom_metadata = metadata();
		let writer = FileWriter::new(writer, schema, compression)?;

		Ok(Self {
			items: Mutex::new(items_v),
			step: Mutex::new(step),
			posterior: Mutex::new(posterior),
			prior: Mutex::new(prior),
			likelihood: Mutex::new(likelihood),
			writer: Mutex::new(writer),
			every,
		})
	}

	fn call(&self, mcmc: &Mcmc) -> Result<()> {
		self.step.lock().push(mcmc.current_step() as u64);
		self.posterior.lock().push(mcmc.posterior());
		self.prior.lock().push(mcmc.prior()?);
		self.likelihood.lock().push(mcmc.likelihood_value()?);

		let mut total_mem: usize = 0;

		let mut items = self.items.lock();
		for item in &mut *items {
			item.update()?;
			total_mem += item.memory_size();
		}
		drop(items);

		if total_mem >= 100_000_000 {
			self.write_batch()?;
		}

		Ok(())
	}

	fn finish(&self, _mcmc: Py<Mcmc>) -> Result<()> {
		self.write_batch()?;
		self.writer.lock().finish()?;
		Ok(())
	}
}

impl TraceWriter {
	fn write_batch(&self) -> Result<()> {
		let mut step = self.step.lock();
		let mut posterior = self.posterior.lock();
		let mut prior = self.prior.lock();
		let mut likelihood = self.likelihood.lock();

		let mut batch_arrays: Vec<&dyn Array> = vec![
			&*step as &dyn Array,
			&*posterior as &dyn Array,
			&*prior as &dyn Array,
			&*likelihood as &dyn Array,
		];

		let mut items = self.items.lock();
		for item in items.iter() {
			match &item.array {
				LoggedArray::Real { array, .. } => {
					batch_arrays.push(array as &dyn Array)
				}
				LoggedArray::RealVector { array, .. } => {
					batch_arrays.push(array as &dyn Array)
				}
				LoggedArray::IntVector { array, .. } => {
					batch_arrays.push(array as &dyn Array)
				}
				LoggedArray::ClassVector { array, .. } => {
					batch_arrays.push(array as &dyn Array)
				}
				LoggedArray::Prior { array, .. } => {
					batch_arrays.push(array as &dyn Array)
				}
				LoggedArray::ClockLikelihood {
					spread,
					height,
					..
				} => {
					batch_arrays.push(spread as &dyn Array);
					batch_arrays.push(height as &dyn Array);
				}
				LoggedArray::UndatedTree {
					parents,
					lengths,
					length,
					..
				} => {
					batch_arrays
						.push(parents as &dyn Array);
					batch_arrays
						.push(lengths as &dyn Array);
					batch_arrays.push(length as &dyn Array);
				}
				LoggedArray::Tree {
					parents,
					heights,
					length,
					height,
					..
				} => {
					batch_arrays
						.push(parents as &dyn Array);
					batch_arrays
						.push(heights as &dyn Array);
					batch_arrays.push(length as &dyn Array);
					batch_arrays.push(height as &dyn Array);
				}
				LoggedArray::StateLikelihood {
					array, ..
				} => batch_arrays.push(array as &dyn Array),
				LoggedArray::HeteroLikelihood {
					array, ..
				} => batch_arrays.push(array as &dyn Array),
			}
		}

		let mut writer = self.writer.lock();
		writer.write_batch(batch_arrays)?;

		step.clear();
		posterior.clear();
		prior.clear();
		likelihood.clear();

		for item in items.iter_mut() {
			match &mut item.array {
				LoggedArray::Real { array, .. } => {
					array.clear();
				}
				LoggedArray::RealVector { array, .. } => {
					array.clear();
				}
				LoggedArray::IntVector { array, .. } => {
					array.clear();
				}
				LoggedArray::ClassVector { array, .. } => {
					array.clear();
				}
				LoggedArray::Prior { array, .. } => {
					array.clear();
				}
				LoggedArray::ClockLikelihood {
					spread,
					height,
					..
				} => {
					spread.clear();
					height.clear();
				}
				LoggedArray::UndatedTree {
					parents,
					lengths,
					length,
					..
				} => {
					parents.clear();
					lengths.clear();
					length.clear();
				}
				LoggedArray::Tree {
					parents,
					heights,
					length,
					height,
					..
				} => {
					parents.clear();
					heights.clear();
					length.clear();
					height.clear();
				}
				LoggedArray::StateLikelihood {
					array, ..
				} => {
					array.clear();
				}
				LoggedArray::HeteroLikelihood {
					array, ..
				} => {
					array.clear();
				}
			}
		}

		Ok(())
	}
}

fn items_to_fields(items: &[Item], fields: &mut Vec<Field>) {
	for item in items {
		match &item.array {
			LoggedArray::Real { array, .. } => {
				fields.push(array.make_field(&item.name))
			}
			LoggedArray::RealVector { array, .. } => {
				fields.push(array.make_field(&item.name))
			}
			LoggedArray::IntVector { array, .. } => {
				fields.push(array.make_field(&item.name))
			}
			LoggedArray::ClassVector { array, .. } => {
				fields.push(array.make_field(&item.name))
			}
			LoggedArray::Prior { array, .. } => {
				fields.push(array.make_field(&item.name))
			}
			LoggedArray::ClockLikelihood {
				spread, height, ..
			} => {
				fields.push(spread.make_field(&format!(
					"{}:spread",
					item.name
				)));
				fields.push(height.make_field(&format!(
					"{}:height",
					item.name
				)));
			}
			LoggedArray::UndatedTree {
				parents,
				lengths,
				length,
				..
			} => {
				fields.push(parents.make_field(&format!(
					"{}:parents",
					item.name
				)));
				fields.push(lengths.make_field(&format!(
					"{}:lengths",
					item.name
				)));
				fields.push(length.make_field(&format!(
					"{}:length",
					item.name
				)));
			}
			LoggedArray::Tree {
				parents,
				heights,
				length,
				height,
				..
			} => {
				fields.push(parents.make_field(&format!(
					"{}:parents",
					item.name
				)));
				fields.push(heights.make_field(&format!(
					"{}:heights",
					item.name
				)));
				fields.push(length.make_field(&format!(
					"{}:length",
					item.name
				)));
				fields.push(height.make_field(&format!(
					"{}:height",
					item.name
				)));
			}
			LoggedArray::StateLikelihood { array, .. } => {
				fields.push(array.make_field(&item.name))
			}
			LoggedArray::HeteroLikelihood { array, .. } => {
				fields.push(array.make_field(&item.name))
			}
		}
	}
}
