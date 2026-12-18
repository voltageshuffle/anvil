#![expect(
    clippy::module_inception,
    reason = "`schedule::schedule` holds the `Schedule` type"
)]
use crate::bitset::BitSet;
use anvil_platform::collections::HashSet;
use anvil_platform::slice::SliceExt;
use anvil_platform::{
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};

use crate::change_detection::CheckChangeTicks;
use crate::{
    label,
    schedule::*,
    system::{ErasedSystem, SystemStateFlags},
    world::World,
};

use Direction::{Incoming, Outgoing};

/// Resource that stores [`Schedule`]s by label id, excluding the one currently running. The id of a label is its
/// index (see [`crate::label`]); a slot is empty until a schedule with that label is inserted.
#[derive(Default)]
pub struct Schedules {
    inner: Vec<Option<Schedule>>,
}
crate::resources!(Schedules);

impl Schedules {
    pub fn insert(&mut self, schedule: Schedule) -> Option<Schedule> {
        let id = schedule.label as usize;
        if self.inner.len() <= id {
            self.inner.resize_with(id + 1, || None);
        }
        self.inner[id].replace(schedule)
    }

    pub(crate) fn take(&mut self, id: u32) -> Option<Schedule> {
        self.inner.get_mut(id as usize)?.take()
    }

    pub fn contains(&self, label: impl ScheduleLabel) -> bool {
        self.contains_id(label.schedule_id())
    }

    pub fn contains_id(&self, id: u32) -> bool {
        self.inner.get(id as usize).is_some_and(Option::is_some)
    }

    fn entry(&mut self, label: impl ScheduleLabel) -> &mut Schedule {
        let id = label.schedule_id() as usize;
        if !self.contains_id(id as u32) {
            self.insert(Schedule::new(label));
        }
        self.inner[id].as_mut().unwrap()
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        for schedule in self.inner.iter_mut().flatten() {
            schedule.check_change_ticks(check);
        }
    }

    pub fn add_systems<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        systems: impl IntoScheduleConfigs<ErasedSystem, M>,
    ) -> &mut Self {
        self.entry(schedule).add_systems(systems);

        self
    }

    #[track_caller]
    pub fn configure_sets<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        sets: impl IntoScheduleConfigs<u32, M>,
    ) -> &mut Self {
        self.entry(schedule).configure_sets(sets);

        self
    }
}

pub struct Schedule {
    label: u32,
    graph: ScheduleGraph,
    executable: SystemSchedule,
    executor: Executor,
}

impl Schedule {
    pub fn new(label: impl ScheduleLabel) -> Self {
        Self {
            label: label.schedule_id(),
            graph: ScheduleGraph::default(),
            executable: SystemSchedule::default(),
            executor: Executor::new(),
        }
    }

    pub fn add_systems<M>(
        &mut self,
        systems: impl IntoScheduleConfigs<ErasedSystem, M>,
    ) -> &mut Self {
        self.graph.process_configs(systems.into_configs(), false);
        self
    }

    #[track_caller]
    pub fn configure_sets<M>(&mut self, sets: impl IntoScheduleConfigs<u32, M>) -> &mut Self {
        self.graph.configure_sets(sets);
        self
    }

    pub fn run(&mut self, world: &mut World) {
        world.check_change_ticks();
        self.initialize(world).unwrap_or_else(|e| {
            anvil_platform::log::error!(e.describe(&self.graph));
            panic!()
        });

        let arena = self.graph.systems.arena_base();
        #[cfg(feature = "systime")]
        {
            self.executor.times.label = self.label;
        }
        self.executor.run(&self.executable, arena, world);
    }

    fn initialize(&mut self, world: &mut World) -> Result<(), ScheduleBuildError> {
        if self.graph.changed {
            self.graph.initialize(world);
            self.graph.update_schedule(world, &mut self.executable)?;
            self.graph.changed = false;
            self.executor.init(&self.executable);
        }

        Ok(())
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        self.graph
            .systems
            .check_change_ticks(&self.executable.systems, check);
        self.graph
            .systems
            .check_change_ticks(&self.executable.condition_entries, check);
    }
}

#[derive(Default)]
pub struct ScheduleGraph {
    pub(super) systems: Systems,
    pub(super) system_sets: SystemSets,
    hierarchy: Dag<NodeId>,
    dependency: Dag<NodeId>,
    set_systems: DagGroups<SystemSetKey, SystemKey>,
    anonymous_sets: u32,
    changed: bool,
    /// Auto-inserted sync point by distance (dense, `None` until made).
    pub(super) auto_sync_points: Vec<Option<SystemKey>>,
}

impl ScheduleGraph {
    pub(crate) fn hierarchy(&self) -> &Dag<NodeId> {
        &self.hierarchy
    }

    fn process_config<T: ProcessScheduleConfig>(
        &mut self,
        config: ScheduleConfig<T>,
        collect_nodes: bool,
    ) -> ProcessConfigsResult {
        ProcessConfigsResult {
            densely_chained: true,
            nodes: collect_nodes
                .then_some(T::process_config(self, config))
                .into_iter()
                .collect(),
        }
    }

    fn apply_collective_conditions<T: ProcessScheduleConfig>(
        &mut self,
        configs: &mut [ScheduleConfigs<T>],
        collective_conditions: Vec<ErasedSystem>,
    ) {
        if !collective_conditions.is_empty() {
            if let [config] = configs {
                for condition in collective_conditions {
                    config.push_condition(condition);
                }
            } else {
                let set = self.create_anonymous_set();
                for config in configs.iter_mut() {
                    config.in_set_inner(set);
                }
                let mut set_config = set.into_config();
                set_config.conditions.extend(collective_conditions);
                self.configure_set_inner(set_config);
            }
        }
    }

    #[track_caller]
    fn process_configs<T: ProcessScheduleConfig>(
        &mut self,
        configs: ScheduleConfigs<T>,
        collect_nodes: bool,
    ) -> ProcessConfigsResult {
        match configs {
            ScheduleConfigs::ScheduleConfig(config) => self.process_config(config, collect_nodes),
            ScheduleConfigs::Configs {
                chained: is_chained,
                mut configs,
                collective_conditions,
            } => {
                self.apply_collective_conditions(&mut configs, collective_conditions);

                let mut densely_chained = is_chained || configs.len() == 1;
                let mut configs = configs.into_iter();
                let mut nodes = Vec::new();

                let Some(first) = configs.next() else {
                    return ProcessConfigsResult {
                        nodes: Vec::new(),
                        densely_chained,
                    };
                };
                let mut previous_result = self.process_configs(first, collect_nodes || is_chained);
                densely_chained &= previous_result.densely_chained;

                for current in configs {
                    let current_result = self.process_configs(current, collect_nodes || is_chained);
                    densely_chained &= current_result.densely_chained;

                    if is_chained {
                        let current_nodes = if current_result.densely_chained {
                            &current_result.nodes[..1]
                        } else {
                            &current_result.nodes
                        };
                        let previous_nodes = if previous_result.densely_chained {
                            &previous_result.nodes[previous_result.nodes.len() - 1..]
                        } else {
                            &previous_result.nodes
                        };

                        self.dependency
                            .reserve_edges(previous_nodes.len() * current_nodes.len());
                        for previous_node in previous_nodes {
                            for current_node in current_nodes {
                                self.dependency.add_edge(*previous_node, *current_node);
                            }
                        }
                    }
                    if collect_nodes {
                        nodes.append(&mut previous_result.nodes);
                    }

                    previous_result = current_result;
                }
                if collect_nodes {
                    nodes.append(&mut previous_result.nodes);
                }

                ProcessConfigsResult {
                    nodes,
                    densely_chained,
                }
            }
        }
    }

    fn add_system_inner(&mut self, config: ScheduleConfig<ErasedSystem>) -> SystemKey {
        let key = self.systems.insert(config.node, config.conditions);

        self.update_graphs(NodeId::System(key), config.metadata);

        key
    }

    #[track_caller]
    fn configure_sets<M>(&mut self, sets: impl IntoScheduleConfigs<u32, M>) {
        self.process_configs(sets.into_configs(), false);
    }

    fn configure_set_inner(&mut self, config: ScheduleConfig<u32>) -> SystemSetKey {
        let conditions = config
            .conditions
            .into_iter()
            .map(|condition| self.systems.adopt(condition))
            .collect();
        let key = self.system_sets.insert(config.node, conditions);

        self.update_graphs(NodeId::Set(key), config.metadata);

        key
    }

    fn create_anonymous_set(&mut self) -> u32 {
        let id = self.anonymous_sets;
        self.anonymous_sets += 1;
        AnonymousSet::new(id).set_id()
    }

    fn update_graphs(&mut self, id: NodeId, graph_info: GraphInfo) {
        self.changed = true;

        let GraphInfo {
            hierarchy: sets,
            dependencies,
        } = graph_info;

        self.hierarchy.add_node(id);
        self.dependency.add_node(id);

        for key in sets
            .into_iter()
            .map(|set| self.system_sets.get_key_or_insert(set))
        {
            self.hierarchy.add_edge(NodeId::Set(key), id);

            self.dependency.add_node(NodeId::Set(key));
        }

        for (kind, key) in dependencies
            .into_iter()
            .map(|Dependency { kind, set }| (kind, self.system_sets.get_key_or_insert(set)))
        {
            let (lhs, rhs) = match kind {
                DependencyKind::Before => (id, NodeId::Set(key)),
                DependencyKind::After => (NodeId::Set(key), id),
            };
            self.dependency.add_edge(lhs, rhs);

            self.hierarchy.add_node(NodeId::Set(key));
        }
    }

    fn initialize(&mut self, world: &mut World) {
        self.systems.initialize(world);
        self.system_sets.initialize(&mut self.systems, world);
    }

    fn build_schedule(&mut self, world: &mut World) -> Result<SystemSchedule, ScheduleBuildError> {
        let hierarchy_reachability = self
            .hierarchy
            .reachability()
            .map_err(ScheduleBuildError::HierarchySort)?;

        self.dependency
            .ensure_toposorted()
            .map_err(ScheduleBuildError::DependencySort)?;

        self.set_systems = self
            .hierarchy
            .group_by_key(self.system_sets.len())
            .map_err(ScheduleBuildError::HierarchySort)?;
        let mut flat_dependency = self.set_systems.flatten(self.dependency.clone());

        self.auto_insert_apply_deferred(&mut flat_dependency)?;

        self.systems.initialize(world);

        flat_dependency
            .ensure_toposorted()
            .map_err(ScheduleBuildError::FlatDependencySort)?;

        Ok(self.build_schedule_inner(flat_dependency, hierarchy_reachability))
    }

    fn build_schedule_inner(
        &self,
        flat_dependency: Dag<SystemKey>,
        hierarchy_reachability: Reachability,
    ) -> SystemSchedule {
        let dg_system_ids = flat_dependency.get_toposort().unwrap().to_vec();
        // Position in the dependency toposort by `SystemKey::dense()`; keys are indices into `systems`.
        let sys_count = self.systems.len();
        let mut dg_system_idx = vec![u32::MAX; sys_count];
        for (i, id) in dg_system_ids.iter().enumerate() {
            dg_system_idx[id.dense()] = i as u32;
        }

        let hierarchy_toposort = self.hierarchy.get_toposort().unwrap();
        let hg_systems = hierarchy_toposort
            .iter()
            .cloned()
            .enumerate()
            .filter_map(|(i, id)| Some((i, id.as_system()?)))
            .collect::<Vec<_>>();
        let (hg_set_with_conditions_idxs, hg_set_ids): (Vec<_>, Vec<_>) = hierarchy_toposort
            .iter()
            .cloned()
            .enumerate()
            .filter_map(|(i, id)| {
                let key = id.as_set()?;
                self.system_sets.has_conditions(key).then_some((i, key))
            })
            .unzip();

        let set_with_conditions_count = hg_set_ids.len();

        let words = sys_count.div_ceil(64);
        let mut systems_in_sets_with_conditions = vec![0u64; set_with_conditions_count * words];
        for (i, &row) in hg_set_with_conditions_idxs.iter().enumerate() {
            let bits = &mut systems_in_sets_with_conditions[i * words..(i + 1) * words];
            for &(col, sys_key) in &hg_systems {
                let idx = dg_system_idx[sys_key.dense()] as usize;
                if hierarchy_reachability.contains(row, col) {
                    bits[idx / 64] |= 1 << (idx % 64);
                }
            }
        }

        // Conditioned sets containing each system, as (system position, set index) pairs, then
        // counting-sorted by system position into `system_set_offsets` / `system_set_ids`
        // (set indices stay ascending within a system).
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for &(col, sys_key) in &hg_systems {
            let i = dg_system_idx[sys_key.dense()];
            for (idx, &row) in hg_set_with_conditions_idxs
                .iter()
                .enumerate()
                .take_while(|&(_idx, &row)| row < col)
            {
                if hierarchy_reachability.contains(row, col) {
                    pairs.push((i, idx as u32));
                }
            }
        }
        let mut system_set_offsets = vec![0u32; sys_count + 1];
        for &(i, _) in &pairs {
            system_set_offsets[i as usize + 1] += 1;
        }
        let mut running = 0;
        for offset in &mut system_set_offsets {
            running += *offset;
            *offset = running;
        }
        let mut system_set_ids = vec![0u32; pairs.len()];
        let mut cursor = system_set_offsets.clone();
        for &(i, set) in &pairs {
            let at = &mut cursor[i as usize];
            system_set_ids[*at as usize] = set;
            *at += 1;
        }

        SystemSchedule {
            systems: Vec::with_capacity(sys_count),
            system_conditions: Vec::with_capacity(sys_count),
            sync_points: BitSet::with_bits(sys_count),
            deferred: BitSet::with_bits(sys_count),
            set_conditions: Vec::with_capacity(set_with_conditions_count),
            condition_entries: Vec::new(),
            system_ids: dg_system_ids,
            set_ids: hg_set_ids,
            system_set_offsets,
            system_set_ids,
            systems_in_sets_with_conditions,
            systems_in_sets_words: words,
        }
    }

    fn update_schedule(
        &mut self,
        world: &mut World,
        schedule: &mut SystemSchedule,
    ) -> Result<(), ScheduleBuildError> {
        if !self.systems.is_initialized() || !self.system_sets.is_initialized() {
            return Err(ScheduleBuildError::Uninitialized);
        }

        *schedule = self.build_schedule(world)?;

        for &key in &schedule.system_ids {
            let node = self.systems.node(key);
            let index = schedule.systems.len();
            schedule
                .sync_points
                .set_in_range(index, node.entry.is_apply_deferred());
            schedule
                .deferred
                .set_in_range(index, node.flags.contains(SystemStateFlags::DEFERRED));
            schedule.systems.push(node.entry);
            let start = schedule.condition_entries.len();
            schedule
                .condition_entries
                .extend_from_slice(self.systems.conditions(key));
            schedule
                .system_conditions
                .push(start..schedule.condition_entries.len());
        }

        for &key in &schedule.set_ids {
            let start = schedule.condition_entries.len();
            schedule
                .condition_entries
                .extend_from_slice(self.system_sets.conditions(key));
            schedule
                .set_conditions
                .push(start..schedule.condition_entries.len());
        }

        Ok(())
    }
}

struct ProcessConfigsResult {
    nodes: Vec<NodeId>,
    densely_chained: bool,
}

trait ProcessScheduleConfig: Schedulable + Sized {
    fn process_config(schedule_graph: &mut ScheduleGraph, config: ScheduleConfig<Self>) -> NodeId;
}

impl ProcessScheduleConfig for ErasedSystem {
    fn process_config(schedule_graph: &mut ScheduleGraph, config: ScheduleConfig<Self>) -> NodeId {
        NodeId::System(schedule_graph.add_system_inner(config))
    }
}

impl ProcessScheduleConfig for u32 {
    fn process_config(schedule_graph: &mut ScheduleGraph, config: ScheduleConfig<Self>) -> NodeId {
        NodeId::Set(schedule_graph.configure_set_inner(config))
    }
}

impl ScheduleGraph {
    pub(crate) fn get_node_name(&self, id: &NodeId) -> String {
        self.get_node_name_inner(id, true)
    }

    #[inline]
    fn get_node_name_inner(&self, id: &NodeId, report_sets: bool) -> String {
        match *id {
            NodeId::System(key) => {
                let name = self.systems.name(key);
                let name = name.to_string();
                if report_sets {
                    let sets = self.names_of_sets_containing_node(id);
                    if sets.is_empty() {
                        name
                    } else if sets.len() == 1 {
                        format!(name, " (in set ", sets[0], ")")
                    } else {
                        format!(name, " (in sets ", sets.join(", "), ")")
                    }
                } else {
                    name
                }
            }
            NodeId::Set(key) => {
                let set = self.system_sets.id(key);
                if is_anonymous_set(set) {
                    self.anonymous_set_name(id)
                } else {
                    label::set_name(set).to_string()
                }
            }
        }
    }

    fn anonymous_set_name(&self, id: &NodeId) -> String {
        format!(
            "(",
            self.hierarchy
                .edges_directed(*id, Outgoing)
                .map(|(_, member_id)| self.get_node_name_inner(&member_id, false))
                .reduce(|a, b| format!(a, ", ", b))
                .unwrap_or_default(),
            ")"
        )
    }

    fn traverse_sets_containing_node(&self, id: NodeId, f: &mut impl FnMut(SystemSetKey) -> bool) {
        for (set_id, _) in self.hierarchy.edges_directed(id, Incoming) {
            let NodeId::Set(set_key) = set_id else {
                continue;
            };
            if f(set_key) {
                self.traverse_sets_containing_node(NodeId::Set(set_key), f);
            }
        }
    }

    fn names_of_sets_containing_node(&self, id: &NodeId) -> Vec<String> {
        let mut sets = <HashSet<_>>::default();
        self.traverse_sets_containing_node(*id, &mut |key| {
            !is_system_type_set(self.system_sets.id(key)) && sets.insert(key)
        });
        let mut sets: Vec<_> = sets
            .into_iter()
            .map(|key| self.get_node_name(&NodeId::Set(key)))
            .collect();
        sets.sort();
        sets
    }
}
