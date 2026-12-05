use alloc::{borrow::ToOwned, boxed::Box, vec::Vec};

use anvil_base::collections::HashMap;

use crate::{
    schedule::{
        Dag, Direction, NodeId, ScheduleBuildError, ScheduleGraph, SystemKey, SystemSetKey,
        is_apply_deferred,
    },
    system::IntoSystem,
};

use super::ApplyDeferred;

impl ScheduleGraph {
    /// Inserts [`ApplyDeferred`] systems into the flattened dependency graph wherever a system with
    /// deferred buffers (like [`Commands`](crate::system::Commands)) precedes an ordered system, so
    /// the later system sees the effects. Inserted systems are shared per "sync point distance"
    /// and kept across rebuilds in `auto_sync_points`.
    pub(super) fn auto_insert_apply_deferred(
        &mut self,
        flat_dependency: &mut Dag<SystemKey>,
    ) -> Result<(), ScheduleBuildError> {
        let (topo, flat_graph) = flat_dependency
            .toposort_and_graph()
            .map_err(ScheduleBuildError::FlatDependencySort)?;
        let topo = topo.to_owned();
        let flat_graph = flat_graph.to_owned();

        fn set_has_conditions(graph: &ScheduleGraph, set: SystemSetKey) -> bool {
            graph.system_sets.has_conditions(set)
                || graph
                    .hierarchy()
                    .graph()
                    .edges_directed(NodeId::Set(set), Direction::Incoming)
                    .any(|(parent, _)| {
                        parent
                            .as_set()
                            .is_some_and(|p| set_has_conditions(graph, p))
                    })
        }

        fn system_has_conditions(graph: &ScheduleGraph, key: SystemKey) -> bool {
            graph.systems.has_conditions(key)
                || graph
                    .hierarchy()
                    .graph()
                    .edges_directed(NodeId::System(key), Direction::Incoming)
                    .any(|(parent, _)| {
                        parent
                            .as_set()
                            .is_some_and(|p| set_has_conditions(graph, p))
                    })
        }

        let mut system_has_conditions_cache = HashMap::<SystemKey, bool>::default();
        let mut is_valid_explicit_sync_point = |graph: &ScheduleGraph, key: SystemKey| {
            is_apply_deferred(&*graph.systems[key].system)
                && !*system_has_conditions_cache
                    .entry(key)
                    .or_insert_with(|| system_has_conditions(graph, key))
        };

        // The "distance" of a node is the number of sync points between it and the beginning of the graph.
        let mut distances: HashMap<SystemKey, u32> =
            HashMap::with_capacity_and_hasher(topo.len(), Default::default());

        // Explicit sync nodes by distance, reused as the sync point of automatic insertions.
        let mut distance_to_explicit_sync_node: HashMap<u32, SystemKey> = HashMap::default();

        for &key in topo.iter() {
            let node_distance = distances.get(&key).copied().unwrap_or_default();

            let node_needs_sync = if is_valid_explicit_sync_point(self, key) {
                // The distance of this sync point is final: the toposort visits it after all its predecessors.
                distance_to_explicit_sync_node.insert(node_distance, key);
                false
            } else {
                self.systems[key].system.has_deferred()
            };

            for target in flat_graph.neighbors_directed(key, Direction::Outgoing) {
                // The target distance grows if a sync point sits between it and the node, or if the
                // target is one itself (so it raises the distance of what follows).
                let weight =
                    u32::from(node_needs_sync || is_valid_explicit_sync_point(self, target));
                let target_distance = distances.entry(target).or_default();
                *target_distance = (node_distance + weight).max(*target_distance);
            }
        }

        // Edges between different distances need a sync point in between.
        for &key in topo.iter() {
            let node_distance = distances.get(&key).copied().unwrap_or_default();

            for target in flat_graph.neighbors_directed(key, Direction::Outgoing) {
                let target_distance = distances.get(&target).copied().unwrap_or_default();

                if node_distance == target_distance {
                    continue;
                }

                // `ApplyDeferred` is a sync point already.
                if is_apply_deferred(&*self.systems[target].system) {
                    continue;
                }

                let sync_point = distance_to_explicit_sync_node
                    .get(&target_distance)
                    .copied()
                    .unwrap_or_else(|| self.get_sync_point(target_distance));

                flat_dependency.add_edge(key, sync_point);
                flat_dependency.add_edge(sync_point, target);

                // The edge without the sync point is now redundant.
                flat_dependency.remove_edge(key, target);
            }
        }
        Ok(())
    }

    /// The cached automatic sync point for `distance`, created on first use.
    fn get_sync_point(&mut self, distance: u32) -> SystemKey {
        if let Some(&key) = self.auto_sync_points.get(&distance) {
            return key;
        }
        let key = self
            .systems
            .insert(Box::new(IntoSystem::into_system(ApplyDeferred)), Vec::new());
        self.auto_sync_points.insert(distance, key);
        key
    }
}
