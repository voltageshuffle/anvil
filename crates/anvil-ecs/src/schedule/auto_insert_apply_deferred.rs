use anvil_platform::{borrow::ToOwned, vec, vec::Vec};

use crate::{
    schedule::{
        Dag, Direction, GraphNodeId, NodeId, ScheduleBuildError, ScheduleGraph, SystemKey,
        SystemSetKey,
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

        // Every key below comes from `topo` / `flat_graph`, so it is below the current system count
        // (the sync points added later are never looked up). Tables are indexed by `SystemKey::dense()`.
        let sys_count = self.systems.len();
        // 0: not computed, 1: no conditions, 2: has conditions.
        let mut system_has_conditions_cache = vec![0u8; sys_count];
        let mut is_valid_explicit_sync_point = |graph: &ScheduleGraph, key: SystemKey| {
            graph.systems.node(key).entry.is_apply_deferred() && {
                let cached = &mut system_has_conditions_cache[key.dense()];
                if *cached == 0 {
                    *cached = 1 + u8::from(system_has_conditions(graph, key));
                }
                *cached == 1
            }
        };

        // Distance from the start by system, 0 until reached.
        let mut distances = vec![0u32; sys_count];

        // Explicit sync point by distance; distances are below the number of systems.
        let mut distance_to_explicit_sync_node: Vec<Option<SystemKey>> = Vec::new();

        for &key in topo.iter() {
            let node_distance = distances[key.dense()];

            let node_needs_sync = if is_valid_explicit_sync_point(self, key) {
                let at = node_distance as usize;
                if at >= distance_to_explicit_sync_node.len() {
                    distance_to_explicit_sync_node.resize(at + 1, None);
                }
                distance_to_explicit_sync_node[at] = Some(key);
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
                let target_distance = &mut distances[target.dense()];
                *target_distance = (node_distance + weight).max(*target_distance);
            }
        }

        for &key in topo.iter() {
            let node_distance = distances[key.dense()];

            for target in flat_graph.neighbors_directed(key, Direction::Outgoing) {
                let target_distance = distances[target.dense()];

                if node_distance == target_distance {
                    continue;
                }

                if self.systems.node(target).entry.is_apply_deferred() {
                    continue;
                }

                let sync_point = distance_to_explicit_sync_node
                    .get(target_distance as usize)
                    .copied()
                    .flatten()
                    .unwrap_or_else(|| self.get_sync_point(target_distance));

                flat_dependency.add_edge(key, sync_point);
                flat_dependency.add_edge(sync_point, target);

                flat_dependency.remove_edge(key, target);
            }
        }
        Ok(())
    }

    fn get_sync_point(&mut self, distance: u32) -> SystemKey {
        if let Some(&Some(key)) = self.auto_sync_points.get(distance as usize) {
            return key;
        }
        let key = self
            .systems
            .insert(ErasedSystem::system(ApplyDeferred), Vec::new());
        if distance as usize >= self.auto_sync_points.len() {
            self.auto_sync_points.resize(distance as usize + 1, None);
        }
        self.auto_sync_points[distance as usize] = Some(key);
        key
    }
}
