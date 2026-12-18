use anvil_platform::{vec, vec::Vec};
use core::ops::{Deref, DerefMut};

use crate::bitset::BitSet;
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
        // Toposort position by dense node index.
        let table = toposort
            .iter()
            .map(|node| node.dense())
            .max()
            .map_or(0, |max| max + 1);
        let mut position = vec![0u32; table];
        for (i, &node) in toposort.iter().enumerate() {
            position[node.dense()] = i as u32;
        }
        let words = n.div_ceil(64);
        let mut rows = vec![0u64; n * words];
        for a in (0..n).rev() {
            for b in graph.neighbors_directed(toposort[a], Outgoing) {
                let b = position[b.dense()] as usize;
                debug_assert!(a < b);
                let (head, tail) = rows.split_at_mut((a + 1) * words);
                let row_a = &mut head[a * words..];
                row_a[b >> 6] |= 1 << (b & 63);
                let row_b = &tail[(b - a - 1) * words..][..words];
                for (x, y) in row_a.iter_mut().zip(row_b) {
                    *x |= *y;
                }
            }
        }
        Ok(Reachability { words, rows })
    }

    pub fn group_by_key<K, V>(
        &mut self,
        num_groups: usize,
    ) -> Result<DagGroups<K, V>, DiGraphToposortError<N>>
    where
        N: TryInto<K, Error = V>,
        K: GraphNodeId,
        V: GraphNodeId,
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
pub struct Reachability {
    /// `u64` words per row.
    words: usize,
    /// Row-major bit matrix, one row per toposort position.
    rows: Vec<u64>,
}

impl Reachability {
    pub fn contains(&self, from: usize, to: usize) -> bool {
        (self.rows[from * self.words + (to >> 6)] >> (to & 63)) & 1 != 0
    }
}

/// A mapping of keys to groups of values in a [`Dag`].
///
/// Each group lists the distinct values reachable from its key through other keys, in first-seen
/// order; groups are kept in build order (reverse toposort), so iteration is deterministic.
/// Groups live in one flat `values` array; `spans` give each group's range and `slot` finds a key's
/// group by its dense index.
pub struct DagGroups<K, V> {
    keys: Vec<K>,
    /// `(start, end)` into `values`, parallel to `keys`.
    spans: Vec<(u32, u32)>,
    values: Vec<V>,
    /// Group position by dense key index, `u32::MAX` when absent.
    slot: Vec<u32>,
}

impl<K: GraphNodeId, V: GraphNodeId> DagGroups<K, V> {
    pub fn with_capacity<N>(capacity: usize, graph: &DiGraph<N>, toposort: &[N]) -> Self
    where
        N: GraphNodeId + TryInto<K, Error = V>,
    {
        let mut groups = Self {
            keys: Vec::with_capacity(capacity),
            spans: Vec::with_capacity(capacity),
            values: Vec::new(),
            slot: Vec::new(),
        };
        let mut seen = BitSet::new();

        for &id in toposort.iter().rev() {
            let Ok(key) = id.try_into() else {
                continue;
            };

            let start = groups.values.len();
            for node in graph.neighbors_directed(id, Outgoing) {
                match node.try_into() {
                    Ok(child) => {
                        // Outgoing neighbours come later in the toposort, so their groups exist.
                        let child: K = child;
                        let (from, to) = groups.spans[groups.slot[child.dense()] as usize];
                        for i in from as usize..to as usize {
                            let value = groups.values[i];
                            if !seen.put(value.dense()) {
                                groups.values.push(value);
                            }
                        }
                    }
                    Err(value) => {
                        if !seen.put(value.dense()) {
                            groups.values.push(value);
                        }
                    }
                }
            }
            for value in &groups.values[start..] {
                seen.remove(value.dense());
            }

            let dense = key.dense();
            if dense >= groups.slot.len() {
                groups.slot.resize(dense + 1, u32::MAX);
            }
            debug_assert!(groups.slot[dense] == u32::MAX);
            groups.slot[dense] = groups.keys.len() as u32;
            groups.keys.push(key);
            groups
                .spans
                .push((start as u32, groups.values.len() as u32));
        }

        groups
    }

    /// `(key, values)` for every group, in build order.
    pub fn iter(&self) -> impl Iterator<Item = (K, &[V])> + '_ {
        self.keys
            .iter()
            .zip(&self.spans)
            .map(|(&key, &(from, to))| (key, &self.values[from as usize..to as usize]))
    }

    pub fn flatten<N>(&self, dag: Dag<N>) -> Dag<V>
    where
        N: GraphNodeId + TryInto<V, Error = K> + From<K> + From<V>,
    {
        let mut flattening = dag;
        let mut temp = Vec::new();

        for (key, values) in self.iter() {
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
            .unwrap_or_else(|_| unreachable!())
    }
}

impl<K, V> Default for DagGroups<K, V> {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            spans: Vec::new(),
            values: Vec::new(),
            slot: Vec::new(),
        }
    }
}
