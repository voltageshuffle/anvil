use alloc::{format, string::String, vec::Vec};
use core::fmt::Write as _;

use thiserror::Error;

use crate::schedule::{
    NodeId, ScheduleGraph, SystemKey,
    graph::{DiGraphToposortError, GraphNodeId},
};

/// Why [`Schedule::initialize`](crate::schedule::Schedule::initialize) failed.
#[non_exhaustive]
#[derive(Error, Debug)]
pub enum ScheduleBuildError {
    #[error("Failed to topologically sort the hierarchy of system sets: {0}")]
    HierarchySort(DiGraphToposortError<NodeId>),
    #[error("Failed to topologically sort the dependency graph: {0}")]
    DependencySort(DiGraphToposortError<NodeId>),
    #[error("Failed to topologically sort the flattened dependency graph: {0}")]
    FlatDependencySort(DiGraphToposortError<SystemKey>),
    #[error("Tried to run a schedule before all of its systems have been initialized.")]
    Uninitialized,
}

impl ScheduleBuildError {
    pub(crate) fn describe(&self, graph: &ScheduleGraph) -> String {
        match self {
            ScheduleBuildError::HierarchySort(DiGraphToposortError::Loop(node_id)) => {
                format!(
                    "{} `{}` contains itself",
                    node_id.kind(),
                    graph.get_node_name(node_id)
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
            "{} `{}` has been told to run before itself",
            node_id.kind(),
            graph.get_node_name(node_id)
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
        let mut message = format!("schedule has {} {what} cycle(s):\n", cycles.len());
        for (i, cycle) in cycles.iter().enumerate() {
            let mut names = cycle
                .iter()
                .map(|&id| (id.kind(), graph.get_node_name(&id.into())));
            let (first_kind, first_name) = names.next().unwrap();
            writeln!(
                message,
                "cycle {}: {first_kind} `{first_name}` {first_link}",
                i + 1,
            )
            .unwrap();
            writeln!(message, "{first_kind} `{first_name}`").unwrap();
            for (kind, name) in names.chain(core::iter::once((first_kind, first_name))) {
                writeln!(message, " ... which {link} {kind} `{name}`").unwrap();
            }
            writeln!(message).unwrap();
        }
        message
    }
}
