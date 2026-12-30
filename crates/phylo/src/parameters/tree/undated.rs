use anyhow::{Result, bail, ensure};
use bytemuck::cast_slice;
use parking_lot::RwLock;
use picoarrow::array::Array;
use pyo3::{buffer::PyBuffer, prelude::*, pyclass, pymethods};
use rand::{RngExt, seq::SliceRandom};

use std::{cell::RefCell, collections::VecDeque};

use super::{InternalsIter, LeavesIter, NodesIter};
use crate::{
	impl_pyparameter_common, likelihood::ReactiveTree,
	parameters::Parameter,
};
use bitmap::Bitmap;
use data::{
	PyTaxonSet, TaxonSet,
	tree::{Internal, Leaf, Node, RootedTree, TOMBSTONE},
};
use rng::{PyRng, Rng};
use sk::EpochBuf;
use verbatim::{DynVerbatimWriter, VerbatimReader};

thread_local! {
	static INTERNALS: RefCell<Vec<Internal>> =
		const { RefCell::new(Vec::new()) };
	static QUEUE: RefCell<VecDeque<Internal>> =
		const { RefCell::new(VecDeque::new()) };
}

#[derive(Debug, Clone)]
pub struct UndatedTree {
	names: TaxonSet,

	num_nodes: u32,
	num_leaves: u32,
	num_internals: u32,

	/// `(value, backup)`
	root: (u32, u32),

	children: EpochBuf<u32>,
	parents: EpochBuf<u32>,
	lengths: EpochBuf<f64>,

	updated_edges: Bitmap,
	updated_partials: Bitmap,
	updated_propagations: Bitmap,
}

impl UndatedTree {
	pub fn new(names: TaxonSet, rng: &mut Rng) -> Result<Self> {
		ensure!(
			names.len() >= 2,
			"Expected at least 2 nodes, got {}",
			names.len()
		);

		let num_leaves = names.len();
		let num_internals = num_leaves - 1;
		let num_nodes = num_leaves + num_internals;

		let mut out = Self {
			names,

			num_nodes: num_nodes as u32,
			num_leaves: num_leaves as u32,
			num_internals: num_internals as u32,

			root: (0, 0),

			children: EpochBuf::repeat(
				TOMBSTONE,
				num_internals * 2,
			),
			parents: EpochBuf::repeat(TOMBSTONE, num_nodes),
			lengths: EpochBuf::repeat(0.0, num_nodes),

			updated_edges: Bitmap::new(num_nodes),
			updated_partials: Bitmap::new(num_nodes),
			updated_propagations: Bitmap::new(num_nodes),
		};

		out.set_random_edges(rng);
		out.set_random_lengths(0.01, rng);
		Ok(out)
	}

	pub fn set_random_edges(&mut self, rng: &mut Rng) {
		let num_leaves = self.num_leaves();
		let num_internals = self.num_internals();
		let num_nodes = self.num_nodes();

		let internals = num_leaves..num_nodes;
		let mut prüfer: Vec<u32> =
			internals.clone().chain(internals).collect();
		let root = prüfer.pop().unwrap();
		prüfer.shuffle(rng);

		let mut parents = vec![TOMBSTONE; num_nodes as usize];
		let mut children =
			vec![TOMBSTONE; (2 * num_internals) as usize];

		let mut degrees = vec![1u8; num_nodes as usize];
		for internal in num_leaves..num_nodes {
			degrees[internal as usize] = 3;
		}
		degrees[root as usize] = 2;

		let mut ptr = 0;
		let mut next = ptr;
		for parent in prüfer {
			let child = next;

			parents[child as usize] = parent;

			let idx = ((parent - num_leaves) * 2) as usize
				+ degrees[parent as usize] as usize
				- 2;
			children[idx] = child;

			degrees[parent as usize] -= 1;
			degrees[child as usize] -= 1;

			if degrees[parent as usize] == 1 && parent < ptr {
				next = parent;
			} else {
				while degrees[ptr as usize] != 1
					&& ptr < num_nodes
				{
					ptr += 1;
				}
				next = ptr;
			}
		}
		let child = next;
		parents[child as usize] = root;
		children[(root - num_leaves) as usize * 2 + 1] = child;

		self.parents = parents.into();
		self.children = children.into();
		self.root = (root, root);
	}

	pub fn set_random_lengths(&mut self, diff: f64, rng: &mut Rng) {
		for node in self.nodes() {
			let length = if node == *self.root() {
				0.0
			} else {
				diff * (1.0 + rng.random::<f64>())
			};
			self.set_length(node, length);
		}

		self.accept();
	}

	pub fn names(&self) -> &TaxonSet {
		&self.names
	}

	fn clear_updated(&mut self) {
		self.updated_edges.set_all_off();
		self.updated_partials.set_all_off();
		self.updated_propagations.set_all_off();
	}

	pub fn mark_edge_updated(&mut self, edge: u32) {
		self.updated_edges.set_on(edge as usize);
		let (child, _) = self.edge_nodes(edge);

		self.updated_propagations.set_on(child.usize());

		let mut curr = child;
		while let Some(next) = self.parent_of(curr) {
			curr = *next;

			if self.updated_partials.at(curr.usize()) {
				break;
			}

			self.updated_propagations.set_on(curr.usize());
			self.updated_partials.set_on(curr.usize());
		}
	}

	pub fn mark_all_edges_updated(&mut self) {
		self.updated_edges.set_all_on();
		self.updated_partials.set_all_on();
		self.updated_propagations.set_all_on();
	}

	pub fn edges_to_update(&self) -> impl Iterator<Item = u32> + use<'_> {
		self.edges().filter(|&edge| self.is_edge_updated(edge))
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
		self.updated_edges.at(edge as usize)
	}

	pub fn replace_child(
		&mut self,
		parent: Internal,
		old_child: Node,
		new_child: Node,
	) -> Result<()> {
		self.parents[new_child.usize()] = parent.0;

		let [left, right] = self.children_of(parent);
		let idx = (parent.0 - self.num_leaves()) as usize * 2;

		if old_child == left {
			self.children[idx] = new_child.0;
		} else if old_child == right {
			self.children[idx + 1] = new_child.0;
		} else {
			bail!(
				"replace_child: {old_child:?} is not a child of {parent:?}"
			);
		}

		self.mark_edge_updated(self.edge_index(new_child));

		Ok(())
	}

	pub fn set_root(&mut self, node: Internal) {
		self.root.0 = node.0;
		self.parents[node.usize()] = TOMBSTONE;
	}

	pub fn swap_parents(&mut self, a: Node, b: Node) -> Result<()> {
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

	pub fn set_length(&mut self, node: Node, length: f64) {
		self.lengths[node.usize()] = length;

		if self.parent_of(node).is_some() {
			self.mark_edge_updated(self.edge_index(node));
		}
	}

	pub fn total_length(&self) -> f64 {
		self.edges().map(|e| self.edge_length(e)).sum()
	}

	pub fn edge_index(&self, child: Node) -> u32 {
		child.0
	}

	pub fn edge_length(&self, edge: u32) -> f64 {
		self.lengths[edge as usize]
	}

	pub fn edge_nodes(&self, edge: u32) -> (Node, Internal) {
		let child = edge;
		let parent = self.parents[child as usize];

		(Node(child), Internal(parent))
	}

	pub fn nodes(&self) -> impl Iterator<Item = Node> + use<> {
		(0..self.num_nodes()).map(Node)
	}

	pub fn edges(&self) -> impl Iterator<Item = u32> + use<> {
		let root = self.root().0;
		(0..root).chain(root + 1..self.num_nodes())
	}

	pub fn leaves(&self) -> impl Iterator<Item = Leaf> + use<> {
		(0..self.num_leaves()).map(Leaf)
	}

	pub fn parents_slice(&self) -> &[u32] {
		&self.parents
	}

	pub fn lengths_slice(&self) -> &[f64] {
		&self.lengths
	}

	fn load_parents(&mut self, loaded_parents: &[u32]) -> Result<()> {
		let num_leaves = self.num_leaves();
		let num_nodes = self.num_nodes();

		let parents = self.parents.slice_mut();
		parents.copy_from_slice(loaded_parents);

		let children = self.children.slice_mut();
		children.fill(TOMBSTONE);
		for node in 0..num_nodes {
			let parent = parents[node as usize];
			if parent == TOMBSTONE {
				self.root = (node, node);
				continue;
			}
			let offset = (parent - num_leaves) as usize;
			if children[offset * 2] == TOMBSTONE {
				children[offset * 2] = node;
			} else {
				children[offset * 2 + 1] = node;
			}
		}

		Ok(())
	}

	fn load_lengths(&mut self, lengths: &[f64]) {
		self.lengths.slice_mut().copy_from_slice(lengths);
	}
}

impl RootedTree for UndatedTree {
	fn num_nodes(&self) -> u32 {
		self.num_nodes
	}

	fn root(&self) -> Internal {
		Internal(self.root.0)
	}

	fn num_leaves(&self) -> u32 {
		self.num_leaves
	}

	fn num_internals(&self) -> u32 {
		self.num_internals
	}

	fn num_edges(&self) -> u32 {
		self.num_nodes - 1
	}

	fn is_leaf(&self, node: Node) -> bool {
		node.0 < self.num_leaves()
	}

	fn is_internal(&self, node: Node) -> bool {
		node.0 >= self.num_leaves()
	}

	fn parent_of(&self, node: Node) -> Option<Internal> {
		if self.parents[node.usize()] != TOMBSTONE {
			Some(Internal(self.parents[node.usize()]))
		} else {
			None
		}
	}

	type Children<'a> = [Node; 2];

	fn children_of(&self, node: Internal) -> [Node; 2] {
		let offset = (node.0 - self.num_leaves()) as usize * 2;
		[Node(self.children[offset]), Node(self.children[offset + 1])]
	}

	fn name_of(&self, node: Node) -> &str {
		if let Some(leaf) = self.as_leaf(node) {
			self.names.get(leaf.usize())
		} else {
			""
		}
	}

	fn edge_length(&self, node: Node) -> Option<f64> {
		Some(self.edge_length(node.0))
	}
}

impl ReactiveTree for UndatedTree {
	fn partials_lists(
		&self,
		internals: &mut Vec<u32>,
		children: &mut Vec<[u32; 2]>,
	) {
		internals.clear();
		children.clear();

		INTERNALS.with_borrow_mut(|scratch_internals| {
			QUEUE.with_borrow_mut(|queue| {
				let updated = self.updated_internals(
					&self.updated_partials,
					scratch_internals,
					queue,
				);
				self.children_list(updated, children);
				internals.extend(cast_slice::<_, u32>(updated));
			})
		});
	}

	fn propagation_lists(
		&self,
		nodes: &mut Vec<u32>,
		children: &mut Vec<[u32; 2]>,
	) -> usize {
		nodes.clear();
		children.clear();

		for leaf in self.leaves() {
			if self.updated_propagations.at(leaf.usize()) {
				nodes.push(leaf.u32());
			}
		}
		let num_updated_leaves = nodes.len();

		INTERNALS.with_borrow_mut(|internals| {
			QUEUE.with_borrow_mut(|queue| {
				let updated = self.updated_internals(
					&self.updated_propagations,
					internals,
					queue,
				);
				self.children_list(updated, children);
				nodes.extend(cast_slice::<_, u32>(updated));
			})
		});

		num_updated_leaves
	}
}

impl Parameter for UndatedTree {
	fn is_changed(&self) -> bool {
		self.updated_edges.is_any_on()
	}

	fn accept(&mut self) {
		self.children.accept();
		self.parents.accept();
		self.lengths.accept();
		self.clear_updated();
		self.root.1 = self.root.0;
	}

	fn reject(&mut self) {
		self.children.reject();
		self.parents.reject();
		self.lengths.reject();
		self.clear_updated();
		self.root.0 = self.root.1;
	}

	#[cfg(target_endian = "little")]
	fn load(
		&mut self,
		reader: &mut VerbatimReader<&mut &[u8]>,
	) -> Result<()> {
		let parents = reader.read_slice::<u32>()?;
		self.load_parents(parents)?;

		let lengths = reader.read_slice::<f64>()?;
		self.load_lengths(lengths);

		self.mark_all_edges_updated();
		Ok(())
	}

	#[cfg(target_endian = "little")]
	fn dump(&self, writer: &mut DynVerbatimWriter<'_>) -> Result<()> {
		writer.write_slice(&self.parents)?;
		writer.write_slice(&self.lengths)?;
		Ok(())
	}
}

#[derive(Debug)]
#[pyclass(name = "UndatedTree", module = "aspartik.phylo", frozen)]
pub struct PyUndatedTree {
	inner: RwLock<UndatedTree>,
}

impl_pyparameter_common!(PyUndatedTree, UndatedTree, {
	#[new]
	fn new(names: PyTaxonSet, rng: Py<PyRng>) -> Result<Self> {
		let tree = UndatedTree::new(names.0, &mut rng.get().inner())?;
		let tree = Self {
			inner: RwLock::new(tree),
		};
		Ok(tree)
	}

	/// Randomizes the tree structure
	///
	/// This methods creates a random [Prüfer sequence][wiki] and
	/// rearranges the graph according to it.  Note that it will always the
	/// internal node with the largest index (`num_nodes - 1`) the root.
	///
	/// [wiki]: https://en.wikipedia.org/wiki/Pr%C3%BCfer_sequence
	fn set_random_edges(&self, rng: Py<PyRng>) {
		self.write().set_random_edges(&mut rng.get().inner());
	}

	/// Randomizes the lengths of all edges
	///
	/// The root edge gets length 0.  Other edges get lengths distributed
	/// uniformly between `diff` and `2 * diff`.
	fn set_random_lengths(&self, diff: f64, rng: Py<PyRng>) {
		self.write()
			.set_random_lengths(diff, &mut rng.get().inner());
	}

	fn load_parts(
		&self,
		py: Python,
		parents: PyBuffer<u32>,
		lengths: PyBuffer<f64>,
	) -> Result<()> {
		let parents = parents.to_vec(py)?;
		let lengths = lengths.to_vec(py)?;

		let mut inner = self.write();
		inner.load_parents(&parents)?;
		inner.load_lengths(&lengths);

		Ok(())
	}

	/// A list of all leaf names.
	///
	/// The order is the same as leaf indices: the first name is that of
	/// `Leaf(0)`, the second one is `Leaf(1)`, and so on.
	#[getter]
	fn names(&self) -> PyTaxonSet {
		PyTaxonSet(self.read().names().clone())
	}

	fn replace_child(
		&self,
		parent: Internal,
		old_child: Node,
		new_child: Node,
	) -> Result<()> {
		self.write().replace_child(parent, old_child, new_child)
	}

	/// Sets the length of the edge ending in `node`
	fn set_length(&self, node: Node, length: f64) {
		self.write().set_length(node, length);
	}

	/// Makes `node` the root of the tree
	///
	/// As the topology can be temporarily broken while the edges are being
	/// swapped, `UndatedTree` can't automatically figure out which node is
	/// the root one.  So, operators which change the root of the tree have
	/// to update it manually.
	fn set_root(&self, node: Internal) {
		self.write().set_root(node);
	}

	/// Swaps the parents of nodes `a` and `b`
	///
	/// `a` and `b` must not be a descendant/ancestors and neither of them
	/// can be a root node.  If `a` and `b` share the same parent, they
	/// switch polarity (left child becomes the right child and visa
	/// versa).
	fn swap_parents(&self, a: Node, b: Node) -> Result<()> {
		self.write().swap_parents(a, b)
	}

	/// Total number of nodes in the tree
	#[getter]
	pub fn num_nodes(&self) -> u32 {
		self.read().num_nodes()
	}

	/// Number of internal nodes (those with children)
	#[getter]
	pub fn num_internals(&self) -> u32 {
		self.read().num_internals()
	}

	/// Number of leaf nodes
	#[getter]
	fn num_leaves(&self) -> u32 {
		self.read().num_leaves()
	}

	/// Total number of edges
	#[getter]
	pub fn num_edges(&self) -> u32 {
		self.read().num_edges()
	}

	/// Returns `True` if the node is internal
	fn is_internal(&self, node: Node) -> bool {
		self.read().is_internal(node)
	}

	/// Returns `True` if the node is a leaf
	fn is_leaf(&self, node: Node) -> bool {
		self.read().is_leaf(node)
	}

	/// Returns the root node of the tree
	///
	/// Note that the root node might change after tree has been edited, so
	/// the returned node is only guaranteed to be root as long as the tree
	/// hasn't been edited.
	#[getter]
	pub fn root(&self) -> Internal {
		self.read().root()
	}

	/// Returns the length of the edge ending in `node`
	fn length_of(&self, node: Node) -> f64 {
		self.read().edge_length(node.0)
	}

	/// Returns a tuple of the left and right children of `node`
	fn children_of<'py>(
		&self,
		py: Python<'py>,
		node: Internal,
	) -> Result<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
		let [left, right] = self.read().children_of(node);

		let num_leaves = self.num_leaves();
		let (left, right) = (
			left.into_pyobject(py, num_leaves)?,
			right.into_pyobject(py, num_leaves)?,
		);

		Ok((left, right))
	}

	/// Returns the index of an edge from `child` to its parent
	fn edge_index(&self, child: Node) -> u32 {
		self.read().edge_index(child)
	}

	/// Returns the length of `edge`
	///
	/// The length is the distance between the parent and the child nodes
	/// of that edge
	fn edge_length(&self, edge: u32) -> f64 {
		self.read().edge_length(edge)
	}

	/// Returns the `(child, parent)` tuple corresponding to an edge
	fn edge_nodes<'py>(
		&self,
		py: Python<'py>,
		edge: u32,
	) -> Result<(Bound<'py, PyAny>, Internal)> {
		let inner = self.read();
		let (node, internal) = inner.edge_nodes(edge);
		let node = node.into_pyobject(py, inner.num_leaves())?;

		Ok((node, internal))
	}

	/// Returns the parent of `node`, or `None` for the root node
	fn parent_of(&self, node: Node) -> Option<Internal> {
		self.read().parent_of(node)
	}

	/// The most recent common ancestor of `a` and `b`
	fn mrca(&self, a: Node, b: Node) -> Node {
		self.read().mrca(a, b)
	}

	/// An iterator over all of trees nodes
	///
	/// All of the `Leaf` nodes go before `Internal` ones.
	fn nodes(&self) -> NodesIter {
		let inner = self.read();
		NodesIter::new(0, inner.num_nodes(), inner.num_leaves())
	}

	/// Returns an iterator over internal nodes.
	fn internals(&self) -> InternalsIter {
		let inner = self.read();
		InternalsIter::new(inner.num_leaves(), inner.num_nodes())
	}

	/// Returns an iterator over all leaves.
	fn leaves(&self) -> LeavesIter {
		let inner = self.read();
		LeavesIter::new(0, inner.num_leaves())
	}

	/// The total length of all tree edges
	fn total_length(&self) -> f64 {
		self.read().total_length()
	}
});
