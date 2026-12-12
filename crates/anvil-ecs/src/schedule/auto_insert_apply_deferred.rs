use alloc::{borrow::ToOwned, vec::Vec};

use anvil_base::collections::HashMap;

use crate::{
    schedule::{
        Dag, Direction, NodeId, ScheduleBuildError, ScheduleGraph, SystemKey, SystemSetKey,
    },
    system::{ErasedSystem, SystemStateFlags},
};

use super::ApplyDeferred;

impl ScheduleGraph {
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
            graph.systems.node(key).entry.is_apply_deferred()
                && !*system_has_conditions_cache
                    .entry(key)
                    .or_insert_with(|| system_has_conditions(graph, key))
        };

        let mut distances: HashMap<SystemKey, u32> =
            HashMap::with_capacity_and_hasher(topo.len(), Default::default());

        let mut distance_to_explicit_sync_node: HashMap<u32, SystemKey> = HashMap::default();

        for &key in topo.iter() {
            let node_distance = distances.get(&key).copied().unwrap_or_default();

            let node_needs_sync = if is_valid_explicit_sync_point(self, key) {
                distance_to_explicit_sync_node.insert(node_distance, key);
                false
            } else {
                self.systems
                    .node(key)
                    .flags
                    .contains(SystemStateFlags::DEFERRED)
            };

            for target in flat_graph.neighbors_directed(key, Direction::Outgoing) {
                let weight =
                    u32::from(node_needs_sync || is_valid_explicit_sync_point(self, target));
                let target_distance = distances.entry(target).or_default();
                *target_distance = (node_distance + weight).max(*target_distance);
            }
        }

        for &key in topo.iter() {
            let node_distance = distances.get(&key).copied().unwrap_or_default();

            for target in flat_graph.neighbors_directed(key, Direction::Outgoing) {
                let target_distance = distances.get(&target).copied().unwrap_or_default();

                if node_distance == target_distance {
                    continue;
                }

                if self.systems.node(target).entry.is_apply_deferred() {
                    continue;
                }

                let sync_point = distance_to_explicit_sync_node
                    .get(&target_distance)
                    .copied()
                    .unwrap_or_else(|| self.get_sync_point(target_distance));

                flat_dependency.add_edge(key, sync_point);
                flat_dependency.add_edge(sync_point, target);

                flat_dependency.remove_edge(key, target);
            }
        }
        Ok(())
    }

    fn get_sync_point(&mut self, distance: u32) -> SystemKey {
        if let Some(&key) = self.auto_sync_points.get(&distance) {
            return key;
        }
        let key = self
            .systems
            .insert(ErasedSystem::system(ApplyDeferred), Vec::new());
        self.auto_sync_points.insert(distance, key);
        key
    }
}
