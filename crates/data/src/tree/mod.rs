mod binary;
pub mod builder;
mod distances;
mod newick;
#[cfg(feature = "python")]
pub mod python;
mod render;

pub use binary::BinaryTree;
pub use builder::TreeBuilder;
pub use distances::{
	branch_score, branch_score_matrix, robinson_foulds_matrix,
	triplet_distance_matrix,
};
pub use render::{LayoutKind, Point, SvgOptions, TreeLayout};

use bytemuck::{Pod, Zeroable};

use std::{
	cmp::{max, min},
	fmt, mem,
	ops::Deref,
};

pub const TOMBSTONE: u32 = u32::MAX;

#[derive(
	Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Zeroable, Pod,
)]
#[cfg_attr(
	feature = "python",
	pyo3::pyclass(module = "aspartik.data.tree", frozen)
)]
#[repr(transparent)]
pub struct Node(pub u32);

#[derive(
	Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Zeroable, Pod,
)]
#[cfg_attr(
	feature = "python",
	pyo3::pyclass(module = "aspartik.data.tree", frozen, from_py_object)
)]
#[repr(transparent)]
pub struct Leaf(pub u32);

#[derive(
	Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Zeroable, Pod,
)]
#[cfg_attr(
	feature = "python",
	pyo3::pyclass(module = "aspartik.data.tree", frozen, from_py_object)
)]
#[repr(transparent)]
pub struct Internal(pub u32);

impl Node {
	const TOMBSTONE: Self = Node(TOMBSTONE);
}

macro_rules! nodes_3 {
	($type:ty) => {
		impl $type {
			pub fn u32(self) -> u32 {
				self.0
			}

			pub fn usize(self) -> usize {
				self.0 as usize
			}
		}
	};
}

nodes_3!(Node);
nodes_3!(Leaf);
nodes_3!(Internal);

macro_rules! nodes_2 {
	($type:ty) => {
		impl Deref for $type {
			type Target = Node;

			fn deref<'a>(&'a self) -> &'a Node {
				// SAFETY: `Leaf`, `Internal`, and `Node` all
				// have the same layout with: `u32` with
				// `repr(transparent)`.  So, casting between
				// them while preserving the lifetimes is safe.
				unsafe {
					mem::transmute::<&'a $type, &'a Node>(
						self,
					)
				}
			}
		}

		impl From<$type> for Node {
			fn from(value: $type) -> Node {
				Node(value.0)
			}
		}
	};
}

nodes_2!(Leaf);
nodes_2!(Internal);

pub trait RootedTree {
	fn num_nodes(&self) -> u32;

	fn num_leaves(&self) -> u32;

	fn num_internals(&self) -> u32 {
		self.num_nodes() - self.num_leaves()
	}

	fn num_edges(&self) -> u32 {
		self.num_nodes() - 1
	}

	fn is_leaf(&self, node: Node) -> bool;

	fn is_internal(&self, node: Node) -> bool;

	fn as_leaf(&self, node: Node) -> Option<Leaf> {
		self.is_leaf(node).then_some(Leaf(node.0))
	}

	fn as_internal(&self, node: Node) -> Option<Internal> {
		self.is_internal(node).then_some(Internal(node.0))
	}

	fn root(&self) -> Internal;

	fn parent_of(&self, node: Node) -> Option<Internal>;

	type Children<'a>: AsRef<[Node]> + 'a
	where
		Self: 'a;

	fn children_of<'a>(&'a self, node: Internal) -> Self::Children<'a>;

	/// Name of the taxon associated with the node
	///
	/// Returns an empty string for unlabeled nodes.
	fn name_of(&self, node: Node) -> &str;

	/// Length of the node's parent edge
	///
	/// Returns `None` if the edge root
	fn edge_length(&self, node: Node) -> Option<f64>;

	fn mrca(&self, mut a: Node, mut b: Node) -> Node {
		let (orig_a, orig_b) = (a, b);
		while a != b {
			a = self.parent_of(a)
				.map(|parent| *parent)
				.unwrap_or(orig_b);
			b = self.parent_of(b)
				.map(|parent| *parent)
				.unwrap_or(orig_a);
		}
		a
	}

	fn to_newick(&self) -> String {
		struct AsDisplay<'a, T: ?Sized>(&'a T);
		impl<T: RootedTree + ?Sized> fmt::Display for AsDisplay<'_, T> {
			fn fmt(
				&self,
				f: &mut fmt::Formatter<'_>,
			) -> fmt::Result {
				newick::serialize_newick(self.0, f)
			}
		}
		AsDisplay(self).to_string()
	}

	/// Iterator which walks the tree post-order
	fn postorder(&self) -> Postorder<'_, Self>
	where
		Self: Sized,
	{
		Postorder::new(self, *self.root())
	}

	fn preorder(&self) -> Preorder<'_, Self>
	where
		Self: Sized,
	{
		Preorder::new(self, *self.root())
	}
}

pub trait BifurcatingTree
where
	for<'a> Self: 'a + RootedTree<Children<'a> = [Node; 2]>,
{
	/// Ordered leaf attachement vector
	///
	/// From [Vector Encoding of Phylogenetic Trees by Ordered Leaf
	/// Attachment][doi].
	///
	/// [doi]: https://doi.org/10.1007/s11538-026-01611-9
	fn ola(&self) -> Vec<i32>
	where
		Self: Sized,
	{
		let num_nodes = self.num_nodes();
		let num_leaves = self.num_leaves(); // n in the paper

		let mut labels = Vec::from_iter(0..num_leaves as i32);
		labels.resize(num_nodes as usize, 0);

		let mut clade_founder = vec![0; num_nodes as usize];

		for node in self.postorder() {
			if let Some(leaf) = self.as_leaf(node) {
				clade_founder[leaf.usize()] = leaf.0
			} else if let Some(internal) = self.as_internal(node) {
				let [left, right] = self.children_of(internal);
				clade_founder[internal.usize()] = min(
					clade_founder[left.usize()],
					clade_founder[right.usize()],
				);
			} else {
				unreachable!()
			}
		}

		let mut clade_splitter = vec![0; num_nodes as usize];
		let mut splitter_to_node = vec![0; num_leaves as usize];
		for node in self.preorder() {
			let Some(internal) = self.as_internal(node) else {
				continue;
			};

			let [left, right] = self.children_of(internal);

			let splitter = max(
				clade_founder[left.usize()],
				clade_founder[right.usize()],
			);
			clade_splitter[node.usize()] = splitter;
			labels[node.usize()] = -(splitter as i32);
			splitter_to_node[splitter as usize] = node.0;
		}

		let mut ola = Vec::new();
		let mut forward_to = Vec::from_iter(0..num_nodes);

		for label in (1..num_leaves).rev() {
			let splitter_node =
				Internal(splitter_to_node[label as usize]);
			let [left, right] = self.children_of(splitter_node);

			let sibling = if clade_founder[left.usize()] == label {
				right
			} else {
				left
			};

			let mut curr = sibling;
			while forward_to[curr.usize()] != curr.0 {
				curr = Node(forward_to[curr.usize()]);
			}

			ola.push(labels[curr.usize()]);
			forward_to[splitter_node.usize()] = curr.0;
		}
		ola.reverse();

		ola
	}
}

pub struct Postorder<'a, T> {
	tree: &'a T,
	stack: Vec<Node>,
	prev: Option<Node>,
}

impl<'a, T> Postorder<'a, T> {
	pub fn new(tree: &'a T, node: Node) -> Self {
		Self {
			tree,
			stack: vec![node],
			prev: None,
		}
	}
}

impl<T: RootedTree> Iterator for Postorder<'_, T> {
	type Item = Node;

	fn next(&mut self) -> Option<Node> {
		while let Some(&node) = self.stack.last() {
			if self.tree.is_leaf(node) {
				self.stack.pop();
				self.prev = Some(node);
				return Some(node);
			}

			let Some(internal) = self.tree.as_internal(node) else {
				unreachable!()
			};
			let children = self.tree.children_of(internal);
			let children = children.as_ref();

			if self.prev == children.last().copied() {
				self.stack.pop();
				self.prev = Some(node);
				return Some(node);
			} else {
				self.stack.extend(children.iter().rev());
			}
		}
		None
	}
}

pub struct Preorder<'a, T> {
	tree: &'a T,
	stack: Vec<Node>,
}

impl<'a, T> Preorder<'a, T> {
	pub fn new(tree: &'a T, node: Node) -> Self {
		Self {
			tree,
			stack: vec![node],
		}
	}
}

impl<T: RootedTree> Iterator for Preorder<'_, T> {
	type Item = Node;

	fn next(&mut self) -> Option<Node> {
		let node = self.stack.pop()?;
		if let Some(internal) = self.tree.as_internal(node) {
			self.stack.extend(self
				.tree
				.children_of(internal)
				.as_ref()
				.iter()
				.rev()
				.copied());
		}
		Some(node)
	}
}
