use alloc::vec::Vec;
use core::{
    hash::Hash,
    ops::{Deref, DerefMut},
};

use anvil_base::collections::{HashMap, HashSet};
use anvil_base::hash::FixedHasher;
use fixedbitset::FixedBitSet;
use indexmap::IndexSet;
use thiserror::Error;

use crate::{
    error::Result,
    schedule::graph::{
        DiGraph, DiGraphToposortError,
        Direction::{Incoming, Outgoing},
        GraphNodeId, index, row_col,
    },
};

/// A directed graph with a cached topological order, recomputed when the graph was modified.
#[derive(Clone)]
pub struct Dag<N: GraphNodeId> {
    graph: DiGraph<N>,
    /// Not valid while `dirty`.
    toposort: Vec<N>,
    dirty: bool,
}

impl<N: GraphNodeId> Dag<N> {
    /// The underlying graph.
    #[must_use]
    pub fn graph(&self) -> &DiGraph<N> {
        &self.graph
    }

    /// Mutable access to the underlying graph; marks the toposort dirty.
    #[must_use = "This function marks the graph as dirty, so it should be used."]
    pub fn graph_mut(&mut self) -> &mut DiGraph<N> {
        self.dirty = true;
        &mut self.graph
    }

    /// Recomputes the toposort if the graph is dirty.
    pub fn ensure_toposorted(&mut self) -> Result<(), DiGraphToposortError<N>> {
        if self.dirty {
            // reuses the existing allocation
            self.toposort = self.graph.toposort(core::mem::take(&mut self.toposort))?;
            self.dirty = false;
        }
        Ok(())
    }

    /// The cached toposort, `None` if the graph is dirty.
    #[must_use = "This method only returns a cached value and does not compute anything."]
    pub fn get_toposort(&self) -> Option<&[N]> {
        if self.dirty {
            None
        } else {
            Some(&self.toposort)
        }
    }

    /// The topological ordering and the graph (one borrow), computed if dirty.
    pub fn toposort_and_graph(&mut self) -> Result<(&[N], &DiGraph<N>), DiGraphToposortError<N>> {
        self.ensure_toposorted()?;
        Ok((&self.toposort, &self.graph))
    }

    /// Computes the [`DagAnalysis`], toposorting first if dirty.
    pub fn analyze(&mut self) -> Result<DagAnalysis<N>, DiGraphToposortError<N>> {
        let (toposort, graph) = self.toposort_and_graph()?;
        Ok(DagAnalysis::new(graph, toposort))
    }

    /// Replaces the graph with its transitive reduction; `analysis` must come from this DAG.
    pub fn remove_redundant_edges(&mut self, analysis: &DagAnalysis<N>) {
        // the reduction keeps the same topological ordering, so the graph stays clean
        self.graph = analysis.transitive_reduction.clone();
    }

    /// Groups nodes by key type `K`, collecting value nodes `V` under all of their ancestor keys.
    /// `N` converts into either `K` or `V`; `num_groups` is a capacity hint.
    pub fn group_by_key<K, V>(
        &mut self,
        num_groups: usize,
    ) -> Result<DagGroups<K, V>, DiGraphToposortError<N>>
    where
        N: TryInto<K, Error = V>,
        K: Eq + Hash,
        V: Clone + Eq + Hash,
    {
        let (toposort, graph) = self.toposort_and_graph()?;
        Ok(DagGroups::with_capacity(num_groups, graph, toposort))
    }
}

impl<N: GraphNodeId> Deref for Dag<N> {
    type Target = DiGraph<N>;

    fn deref(&self) -> &Self::Target {
        self.graph()
    }
}

impl<N: GraphNodeId> DerefMut for Dag<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.graph_mut()
    }
}

impl<N: GraphNodeId> Default for Dag<N> {
    fn default() -> Self {
        Self {
            graph: Default::default(),
            toposort: Default::default(),
            dirty: false,
        }
    }
}

/// Results of [`Dag::analyze`].
pub struct DagAnalysis<N: GraphNodeId> {
    /// Reachability matrix, row-major over toposorted node indices.
    reachable: FixedBitSet,
    /// Pairs of nodes that have a path connecting them.
    connected: HashSet<(N, N)>,
    /// Edges that are redundant because a longer path exists.
    transitive_edges: Vec<(N, N)>,
    /// The graph without redundant edges.
    transitive_reduction: DiGraph<N>,
}

impl<N: GraphNodeId> DagAnalysis<N> {
    /// Computes the transitive reduction, the reachability matrix and the connected pairs, after
    /// Habib, Morvan and Rampon, ["On the calculation of transitive reduction-closure of orders"](https://doi.org/10.1016/0012-365X(93)90164-O).
    pub fn new(graph: &DiGraph<N>, topological_order: &[N]) -> Self {
        if graph.node_count() == 0 {
            return DagAnalysis::default();
        }
        let n = graph.node_count();

        // a copy of the graph where the nodes and edges appear in topsorted order
        let mut map = <HashMap<_, _>>::with_capacity_and_hasher(n, Default::default());
        let mut topsorted =
            DiGraph::<N>::with_capacity(topological_order.len(), graph.edge_count());

        for (i, &node) in topological_order.iter().enumerate() {
            map.insert(node, i);
            topsorted.add_node(node);
            // insert nodes as successors to their predecessors
            for pred in graph.neighbors_directed(node, Incoming) {
                topsorted.add_edge(pred, node);
            }
        }

        let mut reachable = FixedBitSet::with_capacity(n * n);
        let mut connected = HashSet::default();
        let mut transitive_edges = Vec::default();
        let mut transitive_reduction = DiGraph::with_capacity(topsorted.node_count(), 0);
        let mut transitive_closure = DiGraph::with_capacity(topsorted.node_count(), 0);

        let mut visited = FixedBitSet::with_capacity(n);

        for node in topsorted.nodes() {
            transitive_reduction.add_node(node);
            transitive_closure.add_node(node);
        }

        // iterate nodes in reverse topological order
        for a in topsorted.nodes().rev() {
            let index_a = *map.get(&a).unwrap();
            // iterate their successors in topological order
            for b in topsorted.neighbors_directed(a, Outgoing) {
                let index_b = *map.get(&b).unwrap();
                debug_assert!(index_a < index_b);
                if !visited[index_b] {
                    // edge <a, b> is not redundant
                    transitive_reduction.add_edge(a, b);
                    transitive_closure.add_edge(a, b);
                    reachable.insert(index(index_a, index_b, n));

                    let successors = transitive_closure
                        .neighbors_directed(b, Outgoing)
                        .collect::<Vec<_>>();
                    for c in successors {
                        let index_c = *map.get(&c).unwrap();
                        debug_assert!(index_b < index_c);
                        if !visited[index_c] {
                            visited.insert(index_c);
                            transitive_closure.add_edge(a, c);
                            reachable.insert(index(index_a, index_c, n));
                        }
                    }
                } else {
                    // edge <a, b> is redundant
                    transitive_edges.push((a, b));
                }
            }

            visited.clear();
        }

        // `reachable` is upper triangular because the nodes were topsorted
        for i in 0..(n - 1) {
            for index in index(i, i + 1, n)..=index(i, n - 1, n) {
                if reachable[index] {
                    let (a, b) = row_col(index, n);
                    connected.insert((topological_order[a], topological_order[b]));
                }
            }
        }

        DagAnalysis {
            reachable,
            connected,
            transitive_edges,
            transitive_reduction,
        }
    }

    /// The reachability matrix.
    pub fn reachable(&self) -> &FixedBitSet {
        &self.reachable
    }

    /// Errors if the graph has any redundant (transitive) edges, listing them.
    pub fn check_for_redundant_edges(&self) -> Result<(), DagRedundancyError<N>> {
        if self.transitive_edges.is_empty() {
            Ok(())
        } else {
            Err(DagRedundancyError(self.transitive_edges.clone()))
        }
    }

    /// Errors with the first node pair connected by a path in both this graph and `other`.
    pub fn check_for_cross_dependencies(
        &self,
        other: &Self,
    ) -> Result<(), DagCrossDependencyError<N>> {
        for &(a, b) in &self.connected {
            if other.connected.contains(&(a, b)) || other.connected.contains(&(b, a)) {
                return Err(DagCrossDependencyError(a, b));
            }
        }

        Ok(())
    }

    /// Errors with the first pair of connected key nodes whose groups overlap.
    pub fn check_for_overlapping_groups<K, V>(
        &self,
        groups: &DagGroups<K, V>,
    ) -> Result<(), DagOverlappingGroupError<K>>
    where
        N: TryInto<K>,
        K: Eq + Hash,
        V: Eq + Hash,
    {
        for &(a, b) in &self.connected {
            let (Ok(a_key), Ok(b_key)) = (a.try_into(), b.try_into()) else {
                continue;
            };
            let a_group = groups.get(&a_key).unwrap();
            let b_group = groups.get(&b_key).unwrap();
            if !a_group.is_disjoint(b_group) {
                return Err(DagOverlappingGroupError(a_key, b_key));
            }
        }
        Ok(())
    }
}

impl<N: GraphNodeId> Default for DagAnalysis<N> {
    fn default() -> Self {
        Self {
            reachable: Default::default(),
            connected: Default::default(),
            transitive_edges: Default::default(),
            transitive_reduction: Default::default(),
        }
    }
}

/// A mapping of keys to groups of values in a [`Dag`].
pub struct DagGroups<K, V>(HashMap<K, IndexSet<V, FixedHasher>>);

impl<K: Eq + Hash, V: Clone + Eq + Hash> DagGroups<K, V> {
    /// Groups nodes by key type `K`, collecting value nodes `V` under all of their ancestor keys.
    /// `N` converts into either `K` or `V`; `capacity` is a hint for the group count.
    pub fn with_capacity<N>(capacity: usize, graph: &DiGraph<N>, toposort: &[N]) -> Self
    where
        N: GraphNodeId + TryInto<K, Error = V>,
    {
        let mut groups: HashMap<K, IndexSet<V, FixedHasher>> =
            HashMap::with_capacity_and_hasher(capacity, Default::default());

        // Iterate in reverse topological order (bottom-up) so we hit children before parents.
        for &id in toposort.iter().rev() {
            let Ok(key) = id.try_into() else {
                continue;
            };

            let mut children = IndexSet::default();

            for node in graph.neighbors_directed(id, Outgoing) {
                match node.try_into() {
                    // a key child: this key inherits all of its children
                    Ok(key) => {
                        let key_children = groups.get(&key).unwrap();
                        children.extend(key_children.iter().cloned());
                    }
                    Err(value) => {
                        children.insert(value);
                    }
                }
            }

            groups.insert(key, children);
        }

        Self(groups)
    }
}

impl<K: GraphNodeId, V: GraphNodeId> DagGroups<K, V> {
    /// Replaces key nodes (`K`) in `dag` by their value nodes (`V`): edges to / from a key are
    /// redirected to its values. `collapse_group` is called for each key first and may push
    /// extra edges.
    pub fn flatten<N>(
        &self,
        dag: Dag<N>,
        mut collapse_group: impl FnMut(K, &IndexSet<V, FixedHasher>, &Dag<N>, &mut Vec<(N, N)>),
    ) -> Dag<V>
    where
        N: GraphNodeId + TryInto<V, Error = K> + From<K> + From<V>,
    {
        let mut flattening = dag;
        let mut temp = Vec::new();

        for (&key, values) in self.iter() {
            collapse_group(key, values, &flattening, &mut temp);

            if values.is_empty() {
                // connect the key's neighbors to each other
                for a in flattening.neighbors_directed(N::from(key), Incoming) {
                    for b in flattening.neighbors_directed(N::from(key), Outgoing) {
                        temp.push((a, b));
                    }
                }
            } else {
                for a in flattening.neighbors_directed(N::from(key), Incoming) {
                    for &value in values {
                        temp.push((a, N::from(value)));
                    }
                }
                for b in flattening.neighbors_directed(N::from(key), Outgoing) {
                    for &value in values {
                        temp.push((N::from(value), b));
                    }
                }
            }

            flattening.remove_node(N::from(key));
            flattening.reserve_edges(temp.len());
            for (a, b) in temp.drain(..) {
                flattening.add_edge(a, b);
            }
        }

        // all keys are removed by now, so the conversion cannot fail
        flattening
            .graph
            .try_convert::<V>()
            .map(|graph| Dag {
                graph,
                toposort: Vec::new(),
                dirty: true,
            })
            .unwrap_or_else(|n| unreachable!("Flattened graph has a leftover key {n:?}"))
    }
}

impl<K, V> Deref for DagGroups<K, V> {
    type Target = HashMap<K, IndexSet<V, FixedHasher>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<K, V> Default for DagGroups<K, V> {
    fn default() -> Self {
        Self(Default::default())
    }
}

/// The graph has redundant edges.
#[derive(Error, Debug)]
#[error("DAG has redundant edges: {0:?}")]
pub struct DagRedundancyError<N: GraphNodeId>(pub Vec<(N, N)>);

/// Two graphs both have a dependency between the same nodes.
#[derive(Error, Debug)]
#[error("DAG has a cross-dependency between nodes {0:?} and {1:?}")]
pub struct DagCrossDependencyError<N>(pub N, pub N);

/// The graph has overlapping groups between two keys.
#[derive(Error, Debug)]
#[error("DAG has overlapping groups between keys {0:?} and {1:?}")]
pub struct DagOverlappingGroupError<K>(pub K, pub K);
