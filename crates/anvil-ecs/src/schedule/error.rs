use anvil_platform::fmtln;
use anvil_platform::{format, string::String, vec::Vec};

use crate::schedule::{
    NodeId, ScheduleGraph, SystemKey,
    graph::{DiGraphToposortError, GraphNodeId},
};

/// Why [`Schedule::initialize`](crate::schedule::Schedule::initialize) failed; `describe` names the nodes.
#[non_exhaustive]
pub enum ScheduleBuildError {
    HierarchySort(DiGraphToposortError<NodeId>),
    DependencySort(DiGraphToposortError<NodeId>),
    FlatDependencySort(DiGraphToposortError<SystemKey>),
    Uninitialized,
}

impl ScheduleBuildError {
    pub(crate) fn describe(&self, graph: &ScheduleGraph) -> String {
        match self {
            ScheduleBuildError::HierarchySort(DiGraphToposortError::Loop(node_id)) => {
                format!(
                    node_id.kind(),
                    " `",
                    graph.get_node_name(node_id),
                    "` contains itself"
                )
            }
            ScheduleBuildError::HierarchySort(DiGraphToposortError::Cycle(cycles)) => {
                Self::cycles_to_string(cycles, graph, "in_set", "contains itself", "contains")
            }
            ScheduleBuildError::DependencySort(DiGraphToposortError::Loop(node_id)) => {
                Self::dependency_loop_to_string(node_id, graph)
            }
            ScheduleBuildError::DependencySort(DiGraphToposortError::Cycle(cycles)) => {
                Self::dependency_cycle_to_string(cycles, graph)
            }
            ScheduleBuildError::FlatDependencySort(DiGraphToposortError::Loop(node_id)) => {
                Self::dependency_loop_to_string(&NodeId::System(*node_id), graph)
            }
            ScheduleBuildError::FlatDependencySort(DiGraphToposortError::Cycle(cycles)) => {
                Self::dependency_cycle_to_string(cycles, graph)
            }
            ScheduleBuildError::Uninitialized => String::from(
                "tried to run a schedule before all of its systems have been initialized",
            ),
        }
    }

    fn dependency_loop_to_string(node_id: &NodeId, graph: &ScheduleGraph) -> String {
        format!(
            node_id.kind(),
            " `",
            graph.get_node_name(node_id),
            "` has been told to run before itself"
        )
    }

    fn dependency_cycle_to_string<N: GraphNodeId + Into<NodeId>>(
        cycles: &[Vec<N>],
        graph: &ScheduleGraph,
    ) -> String {
        Self::cycles_to_string(
            cycles,
            graph,
            "before/after",
            "must run before itself",
            "must run before",
        )
    }

    fn cycles_to_string<N: GraphNodeId + Into<NodeId>>(
        cycles: &[Vec<N>],
        graph: &ScheduleGraph,
        what: &str,
        first_link: &str,
        link: &str,
    ) -> String {
        let mut message = format!("schedule has ", cycles.len(), " ", what, " cycle(s):\n");
        for (i, cycle) in cycles.iter().enumerate() {
            let mut names = cycle
                .iter()
                .map(|&id| (id.kind(), graph.get_node_name(&id.into())));
            let (first_kind, first_name) = names.next().unwrap();
            fmtln!(
                message,
                "cycle ",
                i + 1,
                ": ",
                first_kind,
                " `",
                first_name,
                "` ",
                first_link
            );
            fmtln!(message, first_kind, " `", first_name, "`");
            for (kind, name) in names.chain(core::iter::once((first_kind, first_name))) {
                fmtln!(message, " ... which ", link, " ", kind, " `", name, "`");
            }
            fmtln!(message);
        }
        message
    }
}
