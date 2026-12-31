use anyhow::{Result, ensure};
use bytemuck::cast_slice;
use computare_buffer::Buffer;
use parking_lot::RwLock;
use picoarrow::array::{Array, ArrayUtf8, Nullable};
use pyo3::{buffer::PyBuffer, prelude::*, pyclass, pymethods};
use rand::{RngExt, seq::SliceRandom};

use std::{
	cell::RefCell,
	cmp::{max, min},
	collections::VecDeque,
};

use super::{InternalsIter, LeavesIter, MutableTree, NodesIter};
use crate::{
	impl_pyparameter_common, likelihood::ReactiveTree,
	parameters::Parameter,
};
use bitmap::Bitmap;
use data::{
	PyTaxonSet, TaxonSet,
	tree::{
		BifurcatingTree, BinaryTree, Internal, Node, RootedTree,
		TOMBSTONE, python::PyBinaryTree,
	},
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

	pub fn edges_to_update(&self) -> impl Iterator<Item = u32> + use<'_> {
		self.edges().filter(|&edge| self.is_edge_updated(edge))
	}

	pub fn set_root(&mut self, node: Internal) {
		self.root.0 = node.0;
		self.parents[node.usize()] = TOMBSTONE;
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

	pub fn edge_length(&self, edge: u32) -> f64 {
		self.lengths[edge as usize]
	}

	pub fn lengths_slice(&self) -> &[f64] {
		&self.lengths
	}

	fn load_lengths(&mut self, lengths: &[f64]) {
		self.lengths.slice_mut().copy_from_slice(lengths);
	}

	fn to_binary(&self) -> BinaryTree {
		let num_leaves = self.num_leaves();
		let num_internals = self.num_internals();

		let mut children = Buffer::from_slice(&self.children);
		let (pairs, _) = children.as_chunks_mut::<2>();
		for pair in pairs {
			*pair = [min(pair[0], pair[1]), max(pair[0], pair[1])];
		}

		let mut internal_names = ArrayUtf8::<Nullable>::new();
		internal_names.push_nulls(num_internals as usize);

		BinaryTree::new(
			num_leaves,
			self.root().0,
			children,
			Buffer::from_slice(&self.parents),
			Buffer::from_slice(&self.lengths),
			self.names.clone(),
			internal_names,
		)
	}
}

impl MutableTree for UndatedTree {
	fn parents(&self) -> &EpochBuf<u32> {
		&self.parents
	}

	fn parents_mut(&mut self) -> &mut EpochBuf<u32> {
		&mut self.parents
	}

	fn children(&self) -> &EpochBuf<u32> {
		&self.children
	}

	fn children_mut(&mut self) -> &mut EpochBuf<u32> {
		&mut self.children
	}

	fn root_mut(&mut self) -> &mut (u32, u32) {
		&mut self.root
	}

	fn updated_edges(&self) -> &Bitmap {
		&self.updated_edges
	}

	fn updated_edges_mut(&mut self) -> &mut Bitmap {
		&mut self.updated_edges
	}

	fn updated_partials(&self) -> &Bitmap {
		&self.updated_partials
	}

	fn updated_partials_mut(&mut self) -> &mut Bitmap {
		&mut self.updated_partials
	}

	fn updated_propagations(&self) -> &Bitmap {
		&self.updated_propagations
	}

	fn updated_propagations_mut(&mut self) -> &mut Bitmap {
		&mut self.updated_propagations
	}

	fn edge_index(&self, child: Node) -> u32 {
		child.0
	}
}

impl BifurcatingTree for UndatedTree {}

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
	fn edges_to_update(&self) -> Box<dyn Iterator<Item = u32> + '_> {
		Box::new(
			self.edges().filter(|&edge| self.is_edge_updated(edge)),
		)
	}

	fn edge_length(&self, edge: u32) -> f64 {
		self.edge_length(edge)
	}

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
#[pyclass(name = "UndatedTree", module = "aspartik.b3", frozen)]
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

	/// Samples a random node from the tree.
	fn random_node<'py>(
		&self,
		py: Python<'py>,
		rng: &PyRng,
	) -> Result<Bound<'py, PyAny>> {
		let node = self.read().random_node(&mut rng.inner());
		node.into_pyobject(py, self.num_leaves())
	}

	/// Samples a random non-root node
	fn random_nonroot_node(
		&self,
		py: Python,
		rng: &PyRng,
	) -> Result<(Py<PyAny>, Internal)> {
		let (node, parent) =
			self.read().random_nonroot_node(&mut rng.inner());

		let node = node.into_pyobject(py, self.num_leaves())?;

		Ok((node.unbind(), parent))
	}

	/// Samples a random internal node
	fn random_internal(&self, rng: &PyRng) -> Internal {
		self.read().random_internal(&mut rng.inner())
	}

	/// Samples a random non-root internal node
	fn random_nonroot_internal(&self, rng: &PyRng) -> (Internal, Internal) {
		self.read().random_nonroot_internal(&mut rng.inner())
	}

	/// The total length of all tree edges
	fn total_length(&self) -> f64 {
		self.read().total_length()
	}

	fn to_binary(&self) -> PyBinaryTree {
		PyBinaryTree::from(self.read().to_binary())
	}
});
