use anyhow::{Result, bail};
use bitmap::Bitmap;
use parking_lot::{MappedRwLockReadGuard, RwLockReadGuard};
use pyo3::{exceptions::PyValueError, prelude::*, pyclass, pymethods};
use rand::RngExt;
use rng::Rng;
use sk::EpochBuf;
use std::collections::VecDeque;
use util::{atomic::MonotonicU32, py_bail};

use data::tree::{BifurcatingTree, Internal, Leaf, Node, TOMBSTONE};

pub mod dated;
pub mod undated;

pub use dated::{DatedTree, PyDatedTree};
pub use undated::{PyUndatedTree, UndatedTree};

use crate::{likelihood::ReactiveTree, parameters::PyReal};

macro_rules! make_iterator {
	($name: ident, $t: tt) => {
		#[pyclass(frozen, module = "aspartik.b3.tree")]
		pub(super) struct $name {
			current: MonotonicU32,
			end: u32,
		}

		impl $name {
			pub fn new(start: u32, end: u32) -> Self {
				Self {
					current: start.into(),
					end,
				}
			}
		}

		#[pymethods]
		impl $name {
			fn __iter__(this: PyRef<Self>) -> PyRef<Self> {
				this
			}

			fn __next__(&self) -> Option<$t> {
				let out = self.current.load();
				if out == self.end {
					return None;
				}
				self.current.add(1);
				Some($t(out))
			}
		}
	};
}

pub trait MutableTree: BifurcatingTree {
	fn parents(&self) -> &EpochBuf<u32>;

	fn parents_mut(&mut self) -> &mut EpochBuf<u32>;

	fn children(&self) -> &EpochBuf<u32>;

	fn children_mut(&mut self) -> &mut EpochBuf<u32>;

	fn root_mut(&mut self) -> &mut (u32, u32);

	fn updated_edges(&self) -> &Bitmap;

	fn updated_edges_mut(&mut self) -> &mut Bitmap;

	fn updated_partials(&self) -> &Bitmap;

	fn updated_partials_mut(&mut self) -> &mut Bitmap;

	fn updated_propagations(&self) -> &Bitmap;

	fn updated_propagations_mut(&mut self) -> &mut Bitmap;

	fn edge_index(&self, child: Node) -> u32;

	/// Returns `true` if `node` is a descendant of `internal`
	fn is_descendant(&self, node: Node, internal: Internal) -> bool {
		let mut current = node;
		while let Some(parent) = self.parent_of(current) {
			if parent == internal {
				return true;
			}
			current = Node(parent.0);
		}
		false
	}

	fn edge_nodes(&self, edge: u32) -> (Node, Internal) {
		let child = Node(edge);
		let parent = self.parents()[edge as usize];

		(child, Internal(parent))
	}

	fn parents_slice(&self) -> &[u32] {
		self.parents()
	}

	/// Prunes parent of `node` and grafts it as a parent of `other`
	fn spr(&mut self, node: Node, other: Node) -> Result<()> {
		let parent = self.parent_of(node).unwrap();
		let grandparent = self.parent_of(*parent).unwrap();
		let other_parent = self.parent_of(other).unwrap();

		let sibling = self.other_child(parent, node)?;

		self.replace_child(grandparent, *parent, sibling)?;
		self.replace_child(other_parent, other, *parent)?;
		self.replace_child(parent, sibling, other)?;

		Ok(())
	}

	fn load_parents(&mut self, loaded_parents: &[u32]) -> Result<()> {
		let num_leaves = self.num_leaves();
		let num_nodes = self.num_nodes();

		let parents = loaded_parents.to_vec();
		self.parents_mut()
			.slice_mut()
			.copy_from_slice(loaded_parents);

		let children = self.children_mut().slice_mut();
		children.fill(TOMBSTONE);
		let mut root = 0;
		for node in 0..num_nodes {
			let parent = parents[node as usize];
			if parent == TOMBSTONE {
				root = node;
				continue;
			}
			let offset = (parent - num_leaves) as usize;
			if children[offset * 2] == TOMBSTONE {
				children[offset * 2] = node;
			} else {
				children[offset * 2 + 1] = node;
			}
		}

		*self.root_mut() = (root, root);

		Ok(())
	}

	fn nodes(&self) -> impl Iterator<Item = Node> + use<Self> {
		(0..self.num_nodes()).map(Node)
	}

	fn internals(&self) -> impl Iterator<Item = Internal> + use<Self> {
		(self.num_leaves()..self.num_nodes()).map(Internal)
	}

	fn leaves(&self) -> impl Iterator<Item = Leaf> + use<Self> {
		(0..self.num_leaves()).map(Leaf)
	}

	fn edges(&self) -> impl Iterator<Item = u32> + use<Self> {
		let root = self.root().0;
		(0..root).chain(root + 1..self.num_nodes())
	}

	fn mark_edge_updated(&mut self, edge: u32) {
		self.updated_edges_mut().set_on(edge as usize);
		let (child, _) = self.edge_nodes(edge);

		self.updated_propagations_mut().set_on(child.usize());

		let mut curr = child;
		while let Some(next) = self.parent_of(curr) {
			curr = *next;

			if self.updated_partials().at(curr.usize()) {
				break;
			}

			self.updated_propagations_mut().set_on(curr.usize());
			self.updated_partials_mut().set_on(curr.usize());
		}
	}

	fn mark_all_edges_updated(&mut self) {
		self.updated_edges_mut().set_all_on();
		self.updated_partials_mut().set_all_on();
		self.updated_propagations_mut().set_all_on();
	}

	fn updated_internals<'a>(
		&self,
		bitmap: &Bitmap,
		internals: &'a mut Vec<Internal>,
		queue: &mut VecDeque<Internal>,
	) -> &'a [Internal] {
		internals.clear();
		queue.clear();

		internals.push(self.root());
		queue.push_back(self.root());

		while let Some(node) = queue.pop_front() {
			let [left, right] = self.children_of(node);

			if bitmap.at(left.usize())
				&& let Some(left) = self.as_internal(left)
			{
				internals.push(left);
				queue.push_back(left);
			}
			if bitmap.at(right.usize())
				&& let Some(right) = self.as_internal(right)
			{
				internals.push(right);
				queue.push_back(right);
			}
		}

		internals.reverse();
		internals
	}

	fn children_list(
		&self,
		internals: &[Internal],
		children: &mut Vec<[u32; 2]>,
	) {
		for internal in internals {
			let [left, right] = self.children_of(*internal);
			if left < right {
				children.push([left.u32(), right.u32()]);
			} else {
				children.push([right.u32(), left.u32()]);
			}
		}
	}

	fn is_edge_updated(&self, edge: u32) -> bool {
		self.updated_edges().at(edge as usize)
	}

	fn replace_child(
		&mut self,
		parent: Internal,
		old_child: Node,
		new_child: Node,
	) -> Result<()> {
		self.parents_mut()[new_child.usize()] = parent.0;

		let [left, right] = self.children_of(parent);
		let idx = (parent.0 - self.num_leaves()) as usize * 2;

		if old_child == left {
			self.children_mut()[idx] = new_child.0;
		} else if old_child == right {
			self.children_mut()[idx + 1] = new_child.0;
		} else {
			bail!(
				"replace_child: {old_child:?} is not a child of {parent:?}"
			);
		}

		self.mark_edge_updated(self.edge_index(new_child));

		Ok(())
	}

	fn swap_parents(&mut self, a: Node, b: Node) -> Result<()> {
		let Some(a_parent) = self.parent_of(a) else {
			bail!("a must not be root");
		};
		let Some(b_parent) = self.parent_of(b) else {
			bail!("b must not be root");
		};

		self.replace_child(a_parent, a, b)?;
		self.replace_child(b_parent, b, a)?;

		Ok(())
	}

	fn other_child(&self, parent: Internal, child: Node) -> Result<Node> {
		let [left, right] = self.children_of(parent);
		if child == left {
			Ok(right)
		} else if child == right {
			Ok(left)
		} else {
			py_bail!(
				PyValueError,
				"Node {child:?} is not a child of {parent:?}",
			);
		}
	}

	fn depth(&self, mut node: Node) -> u32 {
		let mut out = 0;
		while let Some(parent) = self.parent_of(node) {
			out += 1;
			node = *parent;
		}
		out
	}

	fn is_grandparent(&self, node: Internal) -> bool {
		let [left, right] = self.children_of(node);
		self.is_internal(left) && self.is_internal(right)
	}

	fn num_grandparents(&self) -> usize {
		let mut out = 0;
		for internal in self.internals() {
			out += usize::from(self.is_grandparent(internal));
		}
		out
	}

	fn random_node(&self, rng: &mut Rng) -> Node {
		let i = rng.random_range(0..self.num_nodes());
		Node(i)
	}

	fn random_nonroot_node(&self, rng: &mut Rng) -> (Node, Internal) {
		loop {
			let node = self.random_node(rng);
			if let Some(parent) = self.parent_of(node) {
				return (node, parent);
			}
		}
	}

	fn random_internal(&self, rng: &mut Rng) -> Internal {
		let i = rng.random_range(self.num_leaves()..self.num_nodes());
		Internal(i)
	}

	fn random_nonroot_internal(
		&self,
		rng: &mut Rng,
	) -> (Internal, Internal) {
		loop {
			let node = self.random_internal(rng);
			if let Some(parent) = self.parent_of(*node) {
				return (node, parent);
			}
		}
	}
}

make_iterator!(InternalsIter, Internal);
make_iterator!(LeavesIter, Leaf);

#[pyclass(frozen, module = "aspartik.b3.tree")]
pub(super) struct NodesIter {
	current: MonotonicU32,
	end: u32,
	num_leaves: u32,
}

impl NodesIter {
	pub fn new(start: u32, end: u32, num_leaves: u32) -> Self {
		Self {
			current: start.into(),
			end,
			num_leaves,
		}
	}
}

#[pymethods]
impl NodesIter {
	fn __iter__(this: PyRef<Self>) -> PyRef<Self> {
		this
	}

	fn __next__<'py>(
		&self,
		py: Python<'py>,
	) -> Result<Option<Bound<'py, PyAny>>> {
		let current = self.current.load();
		if current == self.end {
			return Ok(None);
		}
		let out = Node(current);

		self.current.add(1);

		out.into_pyobject(py, self.num_leaves).map(Some)
	}
}

pub enum Tree {
	Dated(Py<PyDatedTree>),
	Undated(Py<PyUndatedTree>),
}

impl Tree {
	pub fn new(py: Python<'_>, tree: Py<PyAny>) -> PyResult<Self> {
		if let Ok(tree) = tree.bind(py).cast::<PyDatedTree>() {
			return Ok(Self::Dated(tree.clone().unbind()));
		}

		if let Ok(tree) = tree.bind(py).cast::<PyUndatedTree>() {
			return Ok(Self::Undated(tree.clone().unbind()));
		}

		py_bail!(
			PyValueError,
			"expected `DatedTree` or `UndatedTree`, got {}",
			tree,
		);
	}

	pub fn ensure_clock(&self, clock: &Option<Py<PyReal>>) -> Result<()> {
		let dated = matches!(self, Self::Dated(_));
		let has_clock = clock.is_some();
		if dated && !has_clock {
			bail!("a dated tree requires a clock rate");
		}
		if !dated && has_clock {
			bail!("an undated tree cannot have a clock rate");
		}
		Ok(())
	}

	pub fn num_nodes(&self) -> usize {
		match self {
			Self::Dated(tree) => tree.get().num_nodes() as usize,
			Self::Undated(tree) => tree.get().num_nodes() as usize,
		}
	}

	pub fn num_internals(&self) -> usize {
		match self {
			Self::Dated(tree) => {
				tree.get().num_internals() as usize
			}
			Self::Undated(tree) => {
				tree.get().num_internals() as usize
			}
		}
	}

	pub fn is_changed(&self) -> bool {
		match self {
			Self::Dated(tree) => tree.get().is_changed(),
			Self::Undated(tree) => tree.get().is_changed(),
		}
	}

	pub fn mark_all_edges_updated(&self) {
		match self {
			Self::Dated(tree) => {
				tree.get().write().mark_all_edges_updated()
			}
			Self::Undated(tree) => {
				tree.get().write().mark_all_edges_updated()
			}
		}
	}

	pub fn read(&self) -> MappedRwLockReadGuard<'_, dyn ReactiveTree> {
		match self {
			Self::Dated(tree) => {
				RwLockReadGuard::map(tree.get().read(), |m| {
					m as &dyn ReactiveTree
				})
			}
			Self::Undated(tree) => {
				RwLockReadGuard::map(tree.get().read(), |m| {
					m as &dyn ReactiveTree
				})
			}
		}
	}
}
