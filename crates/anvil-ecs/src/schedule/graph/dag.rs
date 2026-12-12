use alloc::vec::Vec;
use core::{
    hash::Hash,
    ops::{Deref, DerefMut},
};

use anvil_base::collections::HashMap;
use anvil_base::hash::FixedHasher;
use fixedbitset::FixedBitSet;
use indexmap::IndexSet;

use crate::schedule::graph::{
    DiGraph, DiGraphToposortError,
    Direction::{Incoming, Outgoing},
    GraphNodeId,
};

/// A directed graph with a cached topological order, recomputed when the graph was modified.
#[derive(Clone)]
pub struct Dag<N: GraphNodeId> {
    graph: DiGraph<N>,
    toposort: Vec<N>,
    dirty: bool,
}

impl<N: GraphNodeId> Dag<N> {
    #[must_use]
    pub fn graph(&self) -> &DiGraph<N> {
        &self.graph
    }

    #[must_use = "This function marks the graph as dirty, so it should be used."]
    pub fn graph_mut(&mut self) -> &mut DiGraph<N> {
        self.dirty = true;
        &mut self.graph
    }

    pub fn ensure_toposorted(&mut self) -> Result<(), DiGraphToposortError<N>> {
        if self.dirty {
            self.toposort = self.graph.toposort(core::mem::take(&mut self.toposort))?;
            self.dirty = false;
        }
        Ok(())
    }

    #[must_use = "This method only returns a cached value and does not compute anything."]
    pub fn get_toposort(&self) -> Option<&[N]> {
        if self.dirty {
            None
        } else {
            Some(&self.toposort)
        }
    }

    pub fn toposort_and_graph(&mut self) -> Result<(&[N], &DiGraph<N>), DiGraphToposortError<N>> {
        self.ensure_toposorted()?;
        Ok((&self.toposort, &self.graph))
    }

    pub fn reachability(&mut self) -> Result<Reachability, DiGraphToposortError<N>> {
        let (toposort, graph) = self.toposort_and_graph()?;
        let n = toposort.len();
        let position: HashMap<N, usize> = toposort
            .iter()
            .enumerate()
            .map(|(i, &node)| (node, i))
            .collect();
        let mut rows: Vec<FixedBitSet> = (0..n).map(|_| FixedBitSet::with_capacity(n)).collect();
        for a in (0..n).rev() {
            for b in graph.neighbors_directed(toposort[a], Outgoing) {
                let b = position[&b];
                debug_assert!(a < b);
                let (head, tail) = rows.split_at_mut(a + 1);
                head[a].insert(b);
                head[a].union_with(&tail[b - a - 1]);
            }
        }
        Ok(Reachability(rows))
    }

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

/// Results of [`Dag::reachability`].
pub struct Reachability(Vec<FixedBitSet>);

impl Reachability {
    pub fn contains(&self, from: usize, to: usize) -> bool {
        self.0[from].contains(to)
    }
}

/// A mapping of keys to groups of values in a [`Dag`].
pub struct DagGroups<K, V>(HashMap<K, IndexSet<V, FixedHasher>>);

impl<K: Eq + Hash, V: Clone + Eq + Hash> DagGroups<K, V> {
    pub fn with_capacity<N>(capacity: usize, graph: &DiGraph<N>, toposort: &[N]) -> Self
    where
        N: GraphNodeId + TryInto<K, Error = V>,
    {
        let mut groups: HashMap<K, IndexSet<V, FixedHasher>> =
            HashMap::with_capacity_and_hasher(capacity, Default::default());

        for &id in toposort.iter().rev() {
            let Ok(key) = id.try_into() else {
                continue;
            };

            let mut children = IndexSet::default();

            for node in graph.neighbors_directed(id, Outgoing) {
                match node.try_into() {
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
