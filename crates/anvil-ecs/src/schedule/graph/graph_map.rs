//! Directed graph whose node values are mapping keys, based on petgraph's `GraphMap`.
//!
//! Nodes are stored in insertion order (`keys`, `adjacent`, parallel `Vec`s) and located through
//! `slot`, a table indexed by [`GraphNodeId::dense`] holding the node's position (or [`NONE`]).
//! Node ids are small dense indices, so a lookup is one bounds check and one load; there is no hashing.
//! Removing a node moves the last node into its position. Only the edge-existence set is hashed, since
//! its key space (node pairs) is not dense.

use anvil_platform::slice::SliceExt;
use anvil_platform::{vec, vec::Vec};
use core::hash::Hash;

use anvil_base::{
    collections::{HashMap, HashSet},
    hash::FixedHasher,
};

use Direction::{Incoming, Outgoing};

/// Types that can be used as node identifiers in a [`DiGraph`].
pub trait GraphNodeId: Copy + Eq + Hash + Ord {
    type Adjacent: Copy + From<(Self, Direction)> + Into<(Self, Direction)>;
    type Edge: Copy + Eq + Hash + From<(Self, Self)> + Into<(Self, Self)>;

    fn kind(&self) -> &'static str;

    /// A unique index for this id, small and dense (ids are allocated from zero) since it addresses
    /// per-node tables.
    fn dense(self) -> usize;
}

/// `slot` entry of an absent node.
const NONE: u32 = u32::MAX;

#[derive(Clone)]
pub struct DiGraph<N: GraphNodeId> {
    keys: Vec<N>,
    adjacent: Vec<Vec<N::Adjacent>>,
    slot: Vec<u32>,
    edges: HashSet<N::Edge>,
}

impl<N: GraphNodeId> Default for DiGraph<N> {
    fn default() -> Self {
        Self::with_capacity(0, 0)
    }
}

impl<N: GraphNodeId> DiGraph<N> {
    pub fn with_capacity(nodes: usize, edges: usize) -> Self {
        Self {
            keys: Vec::with_capacity(nodes),
            adjacent: Vec::with_capacity(nodes),
            slot: Vec::new(),
            edges: HashSet::with_capacity_and_hasher(edges, FixedHasher::default()),
        }
    }

    /// The position of `n` in insertion order, if present.
    #[inline]
    fn index_of(&self, n: N) -> Option<usize> {
        match self.slot.get(n.dense()) {
            Some(&slot) if slot != NONE => Some(slot as usize),
            _ => None,
        }
    }

    /// Appends the absent node `n` with its links and returns its position.
    fn push_node(&mut self, n: N, links: Vec<N::Adjacent>) -> usize {
        debug_assert!(self.index_of(n).is_none());
        let dense = n.dense();
        if dense >= self.slot.len() {
            self.slot.resize(dense + 1, NONE);
        }
        let index = self.keys.len();
        self.slot[dense] = index as u32;
        self.keys.push(n);
        self.adjacent.push(links);
        index
    }

    /// The position of `n`, appending it without links when absent.
    #[inline]
    fn index_or_push(&mut self, n: N) -> usize {
        match self.index_of(n) {
            Some(index) => index,
            None => self.push_node(n, Vec::new()),
        }
    }

    pub fn node_count(&self) -> usize {
        self.keys.len()
    }

    pub fn add_node(&mut self, n: N) {
        self.index_or_push(n);
    }

    pub fn remove_node(&mut self, n: N) {
        let Some(index) = self.index_of(n) else {
            return;
        };
        self.slot[n.dense()] = NONE;
        self.keys.swap_remove(index);
        let links = self.adjacent.swap_remove(index);
        if let Some(&moved) = self.keys.get(index) {
            self.slot[moved.dense()] = index as u32;
        }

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

    pub fn contains_node(&self, n: N) -> bool {
        self.index_of(n).is_some()
    }

    pub fn add_edge(&mut self, a: N, b: N) {
        if self.edges.insert(N::Edge::from((a, b))) {
            let index = self.index_or_push(a);
            self.adjacent[index].push(N::Adjacent::from((b, Outgoing)));
            if a != b {
                let index = self.index_or_push(b);
                self.adjacent[index].push(N::Adjacent::from((a, Incoming)));
            }
        }
    }

    fn remove_single_edge(&mut self, a: N, b: N, dir: Direction) -> bool {
        let Some(index) = self.index_of(a) else {
            return false;
        };
        let sus = &mut self.adjacent[index];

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

    pub fn reserve_edges(&mut self, additional: usize) {
        self.edges.reserve(additional);
    }

    pub fn nodes(&self) -> impl DoubleEndedIterator<Item = N> + ExactSizeIterator<Item = N> + '_ {
        self.keys.iter().copied()
    }

    pub fn neighbors(&self, a: N) -> impl DoubleEndedIterator<Item = N> + '_ {
        self.neighbors_directed(a, Outgoing)
    }

    pub fn neighbors_directed(
        &self,
        a: N,
        dir: Direction,
    ) -> impl DoubleEndedIterator<Item = N> + '_ {
        let iter = match self.index_of(a) {
            Some(index) => self.adjacent[index].iter(),
            None => [].iter(),
        };

        iter.copied()
            .map(N::Adjacent::into)
            .filter_map(move |(n, d)| (d == dir || n == a).then_some(n))
    }

    pub fn edges_directed(
        &self,
        a: N,
        dir: Direction,
    ) -> impl DoubleEndedIterator<Item = (N, N)> + '_ {
        self.neighbors_directed(a, dir)
            .map(move |b| if dir == Incoming { (b, a) } else { (a, b) })
    }

    pub fn all_edges(&self) -> impl ExactSizeIterator<Item = (N, N)> + '_ {
        self.edges.iter().copied().map(N::Edge::into)
    }

    /// The position of `ix` in [`DiGraph::nodes`] order; `ix` must be a node of this graph.
    #[inline]
    pub(crate) fn to_index(&self, ix: N) -> usize {
        debug_assert!(self.index_of(ix).is_some());
        // SAFETY: the caller passes a node of this graph (edges only join present nodes), so
        // `dense()` is within `slot` and the entry is set.
        unsafe { *self.slot.get_unchecked(ix.dense()) as usize }
    }

    pub fn try_convert<T>(self) -> Result<DiGraph<T>, N::Error>
    where
        N: TryInto<T>,
        T: GraphNodeId,
    {
        fn try_convert_adjacent<N: GraphNodeId + TryInto<T>, T: GraphNodeId>(
            adj: Vec<N::Adjacent>,
        ) -> Result<Vec<T::Adjacent>, N::Error> {
            adj.into_iter()
                .map(|node| {
                    let (id, dir) = node.into();
                    Ok(T::Adjacent::from((id.try_into()?, dir)))
                })
                .collect()
        }
        fn try_convert_edge<N: GraphNodeId + TryInto<T>, T: GraphNodeId>(
            edge: N::Edge,
        ) -> Result<T::Edge, N::Error> {
            let (a, b) = edge.into();
            Ok(T::Edge::from((a.try_into()?, b.try_into()?)))
        }

        let mut converted = DiGraph::<T>::with_capacity(self.keys.len(), 0);
        for (key, adj) in self.keys.into_iter().zip(self.adjacent) {
            let key: T = key.try_into()?;
            converted.push_node(key, try_convert_adjacent::<N, T>(adj)?);
        }
        converted.edges = self
            .edges
            .into_iter()
            .map(try_convert_edge::<N, T>)
            .collect::<Result<_, N::Error>>()?;
        Ok(converted)
    }

    pub fn toposort(&self, mut scratch: Vec<N>) -> Result<Vec<N>, DiGraphToposortError<N>> {
        if let Some((node, _)) = self.all_edges().find(|(left, right)| left == right) {
            return Err(DiGraphToposortError::Loop(node));
        }

        scratch.clear();
        scratch.reserve_exact(self.node_count().saturating_sub(scratch.capacity()));
        let mut top_sorted_nodes = scratch;
        let mut sccs_with_cycles = Vec::new();

        self.for_each_scc(|scc| {
            top_sorted_nodes.extend_from_slice(scc);
            if scc.len() > 1 {
                sccs_with_cycles.push(scc.to_vec());
            }
        });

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

    fn simple_cycles_in_component(&self, scc: &[N]) -> Vec<Vec<N>> {
        let mut cycles = vec![];
        let mut sccs = vec![scc.to_vec()];

        while let Some(mut scc) = sccs.pop() {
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

            let mut path = Vec::with_capacity(subgraph.node_count());
            let mut blocked: HashSet<_> =
                HashSet::with_capacity_and_hasher(subgraph.node_count(), Default::default());
            let mut unblock_together: HashMap<N, HashSet<N>> =
                HashMap::with_capacity_and_hasher(subgraph.node_count(), Default::default());
            let mut unblock_stack = Vec::with_capacity(subgraph.node_count());
            let mut maybe_in_more_cycles: HashSet<N> =
                HashSet::with_capacity_and_hasher(subgraph.node_count(), Default::default());
            let mut stack = Vec::with_capacity(subgraph.node_count());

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
                        while let Some(n) = unblock_stack.pop() {
                            if blocked.remove(&n) {
                                let unblock_predecessors = unblock_together.entry(n).or_default();
                                unblock_stack.extend(unblock_predecessors.iter());
                                unblock_predecessors.clear();
                            }
                        }
                    } else {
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

            subgraph.for_each_scc(|scc| {
                if scc.len() > 1 {
                    sccs.push(scc.to_vec());
                }
            });
        }

        cycles
    }

    pub(crate) fn for_each_scc(&self, f: impl FnMut(&[N])) {
        super::tarjan_scc::for_each_scc(self, f);
    }
}

/// Error returned when topologically sorting a directed graph fails: a self-loop node, or the simple cycles.
pub enum DiGraphToposortError<N: GraphNodeId> {
    Loop(N),
    Cycle(Vec<Vec<N>>),
}

/// Edge direction.
#[derive(Clone, Copy, PartialEq, PartialOrd, Ord, Eq, Hash)]
#[repr(u8)]
pub enum Direction {
    Outgoing = 0,
    Incoming = 1,
}

impl Direction {
    #[inline]
    pub fn opposite(self) -> Self {
        match self {
            Self::Outgoing => Self::Incoming,
            Self::Incoming => Self::Outgoing,
        }
    }
}
