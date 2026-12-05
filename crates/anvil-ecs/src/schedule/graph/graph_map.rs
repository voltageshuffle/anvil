//! Directed graph whose node values are mapping keys, based on petgraph's `GraphMap`.

use alloc::{vec, vec::Vec};
use core::{fmt::Debug, hash::Hash};
use thiserror::Error;

use anvil_base::{
    collections::{HashMap, HashSet},
    hash::FixedHasher,
};
use indexmap::IndexMap;
use smallvec::SmallVec;

use Direction::{Incoming, Outgoing};

/// Types that can be used as node identifiers in a [`DiGraph`].
pub trait GraphNodeId: Copy + Eq + Hash + Ord + Debug {
    /// Packs this id with a [`Direction`] to save space in the adjacency lists.
    type Adjacent: Copy + Debug + From<(Self, Direction)> + Into<(Self, Direction)>;
    /// Packs this id with another one to save space in the edge set.
    type Edge: Copy + Eq + Hash + Debug + From<(Self, Self)> + Into<(Self, Self)>;

    /// Human-readable name of the kind of this node id, used in error messages.
    fn kind(&self) -> &'static str;
}

/// A directed graph of [`GraphNodeId`]s: an adjacency list plus an edge set for constant-time edge
/// tests. No parallel edges; self loops are allowed.
#[derive(Clone)]
pub struct DiGraph<N: GraphNodeId> {
    nodes: IndexMap<N, Vec<N::Adjacent>, FixedHasher>,
    edges: HashSet<N::Edge>,
}

impl<N: GraphNodeId> Default for DiGraph<N> {
    fn default() -> Self {
        Self::with_capacity(0, 0)
    }
}

impl<N: GraphNodeId> DiGraph<N> {
    /// Creates a graph with room for `nodes` nodes and `edges` edges.
    pub fn with_capacity(nodes: usize, edges: usize) -> Self {
        Self {
            nodes: IndexMap::with_capacity_and_hasher(nodes, FixedHasher),
            edges: HashSet::with_capacity_and_hasher(edges, FixedHasher),
        }
    }

    /// Number of nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Adds node `n` if absent.
    pub fn add_node(&mut self, n: N) {
        self.nodes.entry(n).or_default();
    }

    /// Removes node `n` and its edges. O(N).
    pub fn remove_node(&mut self, n: N) {
        let Some(links) = self.nodes.swap_remove(&n) else {
            return;
        };

        for (succ, dir) in links.into_iter().map(N::Adjacent::into) {
            let edge = if dir == Outgoing {
                (n, succ)
            } else {
                (succ, n)
            };
            self.remove_single_edge(succ, n, dir.opposite());
            self.edges.remove(&N::Edge::from(edge));
        }
    }

    /// Whether `n` is in the graph.
    pub fn contains_node(&self, n: N) -> bool {
        self.nodes.contains_key(&n)
    }

    /// Adds the edge `a -> b`, inserting the nodes if needed.
    pub fn add_edge(&mut self, a: N, b: N) {
        if self.edges.insert(N::Edge::from((a, b))) {
            self.nodes
                .entry(a)
                .or_insert_with(|| Vec::with_capacity(1))
                .push(N::Adjacent::from((b, Outgoing)));
            // self loops have no `Incoming` entry
            if a != b {
                self.nodes
                    .entry(b)
                    .or_insert_with(|| Vec::with_capacity(1))
                    .push(N::Adjacent::from((a, Incoming)));
            }
        }
    }

    fn remove_single_edge(&mut self, a: N, b: N, dir: Direction) -> bool {
        let Some(sus) = self.nodes.get_mut(&a) else {
            return false;
        };

        let Some(index) = sus
            .iter()
            .copied()
            .map(N::Adjacent::into)
            .position(|elt| elt == (b, dir))
        else {
            return false;
        };

        sus.swap_remove(index);
        true
    }

    /// Removes the edge `a -> b`; returns whether it existed.
    pub fn remove_edge(&mut self, a: N, b: N) -> bool {
        let exist1 = self.remove_single_edge(a, b, Outgoing);
        let exist2 = if a != b {
            self.remove_single_edge(b, a, Incoming)
        } else {
            exist1
        };
        let weight = self.edges.remove(&N::Edge::from((a, b)));
        debug_assert!(exist1 == exist2 && exist1 == weight);
        weight
    }

    /// Reserves room for `additional` more edges.
    pub fn reserve_edges(&mut self, additional: usize) {
        self.edges.reserve(additional);
    }

    /// Iterates the nodes in insertion order.
    pub fn nodes(&self) -> impl DoubleEndedIterator<Item = N> + ExactSizeIterator<Item = N> + '_ {
        self.nodes.keys().copied()
    }

    /// Nodes with an edge starting from `a`.
    pub fn neighbors(&self, a: N) -> impl DoubleEndedIterator<Item = N> + '_ {
        self.neighbors_directed(a, Outgoing)
    }

    /// Neighbors of `a` along edges in direction `dir` (a self loop counts in both).
    pub fn neighbors_directed(
        &self,
        a: N,
        dir: Direction,
    ) -> impl DoubleEndedIterator<Item = N> + '_ {
        let iter = match self.nodes.get(&a) {
            Some(neigh) => neigh.iter(),
            None => [].iter(),
        };

        iter.copied()
            .map(N::Adjacent::into)
            .filter_map(move |(n, d)| (d == dir || n == a).then_some(n))
    }

    /// Edges of `a` in direction `dir`, as `(from, to)` pairs.
    pub fn edges_directed(
        &self,
        a: N,
        dir: Direction,
    ) -> impl DoubleEndedIterator<Item = (N, N)> + '_ {
        self.neighbors_directed(a, dir)
            .map(move |b| if dir == Incoming { (b, a) } else { (a, b) })
    }

    /// Iterates all edges in arbitrary order.
    pub fn all_edges(&self) -> impl ExactSizeIterator<Item = (N, N)> + '_ {
        self.edges.iter().copied().map(N::Edge::into)
    }

    pub(crate) fn to_index(&self, ix: N) -> usize {
        self.nodes.get_index_of(&ix).unwrap()
    }

    /// Converts the node type; nodes must convert uniquely.
    pub fn try_convert<T>(self) -> Result<DiGraph<T>, N::Error>
    where
        N: TryInto<T>,
        T: GraphNodeId,
    {
        fn try_convert_node<N: GraphNodeId + TryInto<T>, T: GraphNodeId>(
            (key, adj): (N, Vec<N::Adjacent>),
        ) -> Result<(T, Vec<T::Adjacent>), N::Error> {
            let key = key.try_into()?;
            let adj = adj
                .into_iter()
                .map(|node| {
                    let (id, dir) = node.into();
                    Ok(T::Adjacent::from((id.try_into()?, dir)))
                })
                .collect::<Result<_, N::Error>>()?;
            Ok((key, adj))
        }
        fn try_convert_edge<N: GraphNodeId + TryInto<T>, T: GraphNodeId>(
            edge: N::Edge,
        ) -> Result<T::Edge, N::Error> {
            let (a, b) = edge.into();
            Ok(T::Edge::from((a.try_into()?, b.try_into()?)))
        }

        let nodes = self
            .nodes
            .into_iter()
            .map(try_convert_node::<N, T>)
            .collect::<Result<_, N::Error>>()?;
        let edges = self
            .edges
            .into_iter()
            .map(try_convert_edge::<N, T>)
            .collect::<Result<_, N::Error>>()?;
        Ok(DiGraph { nodes, edges })
    }

    /// Topologically sorts the graph, reusing `scratch`'s allocation.
    ///
    /// On failure returns the self-loop, or the simple cycles of each strongly-connected component.
    pub fn toposort(&self, mut scratch: Vec<N>) -> Result<Vec<N>, DiGraphToposortError<N>> {
        // `iter_sccs` does not report self loops: they form single-node components.
        if let Some((node, _)) = self.all_edges().find(|(left, right)| left == right) {
            return Err(DiGraphToposortError::Loop(node));
        }

        // Tarjan's SCC algorithm returns elements in *reverse* topological order.
        scratch.clear();
        scratch.reserve_exact(self.node_count().saturating_sub(scratch.capacity()));
        let mut top_sorted_nodes = scratch;
        let mut sccs_with_cycles = Vec::new();

        for scc in self.iter_sccs() {
            top_sorted_nodes.extend_from_slice(&scc);
            // more than one node in a component means a cycle
            if scc.len() > 1 {
                sccs_with_cycles.push(scc);
            }
        }

        if sccs_with_cycles.is_empty() {
            top_sorted_nodes.reverse();
            Ok(top_sorted_nodes)
        } else {
            let mut cycles = Vec::new();
            for scc in &sccs_with_cycles {
                cycles.append(&mut self.simple_cycles_in_component(scc));
            }

            Err(DiGraphToposortError::Cycle(cycles))
        }
    }

    /// Simple cycles of a strongly-connected component, by D. B. Johnson,
    /// ["Finding all the elementary circuits of a directed graph"](https://doi.org/10.1137/0204007).
    fn simple_cycles_in_component(&self, scc: &[N]) -> Vec<Vec<N>> {
        let mut cycles = vec![];
        let mut sccs = vec![SmallVec::<[N; 4]>::from_slice(scc)];

        while let Some(mut scc) = sccs.pop() {
            // only look at nodes and edges in this strongly-connected component
            let mut subgraph = DiGraph::<N>::with_capacity(scc.len(), 0);
            for &node in &scc {
                subgraph.add_node(node);
            }

            for &node in &scc {
                for successor in self.neighbors(node) {
                    if subgraph.contains_node(successor) {
                        subgraph.add_edge(node, successor);
                    }
                }
            }

            // path of nodes that may form a cycle
            let mut path = Vec::with_capacity(subgraph.node_count());
            // "blocked" nodes avoid finding permutations of the same cycles
            let mut blocked: HashSet<_> =
                HashSet::with_capacity_and_hasher(subgraph.node_count(), Default::default());
            // nodes along path segments that can't be part of a cycle (given current root) unblock together
            let mut unblock_together: HashMap<N, HashSet<N>> =
                HashMap::with_capacity_and_hasher(subgraph.node_count(), Default::default());
            let mut unblock_stack = Vec::with_capacity(subgraph.node_count());
            // nodes can be involved in multiple cycles
            let mut maybe_in_more_cycles: HashSet<N> =
                HashSet::with_capacity_and_hasher(subgraph.node_count(), Default::default());
            let mut stack = Vec::with_capacity(subgraph.node_count());

            // look for all cycles that begin and end at this node
            let root = scc.pop().unwrap();
            path.clear();
            path.push(root);
            blocked.insert(root);

            stack.clear();
            stack.push((root, subgraph.neighbors(root)));
            while !stack.is_empty() {
                let (node, successors) = stack.last_mut().unwrap();
                if let Some(next) = successors.next() {
                    if next == root {
                        maybe_in_more_cycles.extend(path.iter());
                        cycles.push(path.clone());
                    } else if !blocked.contains(&next) {
                        maybe_in_more_cycles.remove(&next);
                        path.push(next);
                        blocked.insert(next);
                        stack.push((next, subgraph.neighbors(next)));
                        continue;
                    }
                }

                if successors.peekable().peek().is_none() {
                    if maybe_in_more_cycles.contains(node) {
                        unblock_stack.push(*node);
                        // unblock this node's ancestors
                        while let Some(n) = unblock_stack.pop() {
                            if blocked.remove(&n) {
                                let unblock_predecessors = unblock_together.entry(n).or_default();
                                unblock_stack.extend(unblock_predecessors.iter());
                                unblock_predecessors.clear();
                            }
                        }
                    } else {
                        // if its descendants can be unblocked later, this node will be too
                        for successor in subgraph.neighbors(*node) {
                            unblock_together.entry(successor).or_default().insert(*node);
                        }
                    }

                    path.pop();
                    stack.pop();
                }
            }

            drop(stack);

            subgraph.remove_node(root);

            // divide remainder into smaller SCCs
            sccs.extend(subgraph.iter_sccs().filter(|scc| scc.len() > 1));
        }

        cycles
    }

    /// All *strongly connected components*, in reverse topological order.
    pub(crate) fn iter_sccs(&self) -> impl Iterator<Item = SmallVec<[N; 4]>> + '_ {
        super::tarjan_scc::new_tarjan_scc(self)
    }
}

/// Error returned when topologically sorting a directed graph fails.
#[derive(Error, Debug)]
pub enum DiGraphToposortError<N: GraphNodeId> {
    /// A self-loop was detected.
    #[error("self-loop detected at node `{0:?}`")]
    Loop(N),
    /// Cycles were detected.
    #[error("cycles detected: {0:?}")]
    Cycle(Vec<Vec<N>>),
}

/// Edge direction.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Ord, Eq, Hash)]
#[repr(u8)]
pub enum Direction {
    /// An outward edge *from* the current node.
    Outgoing = 0,
    /// An inbound edge *to* the current node.
    Incoming = 1,
}

impl Direction {
    /// The other direction.
    #[inline]
    pub fn opposite(self) -> Self {
        match self {
            Self::Outgoing => Self::Incoming,
            Self::Incoming => Self::Outgoing,
        }
    }
}
