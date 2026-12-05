use alloc::{format, string::String, vec::Vec};
use core::fmt::Write as _;

use thiserror::Error;

use crate::schedule::{
    NodeId, ScheduleGraph, SystemKey, SystemSetKey, SystemTypeSetAmbiguityError,
    graph::{DagCrossDependencyError, DagOverlappingGroupError, DiGraphToposortError, GraphNodeId},
};

/// Why [`Schedule::initialize`](crate::schedule::Schedule::initialize) failed.
#[non_exhaustive]
#[derive(Error, Debug)]
pub enum ScheduleBuildError {
    /// Tried to topologically sort the hierarchy of system sets.
    #[error("Failed to topologically sort the hierarchy of system sets: {0}")]
    HierarchySort(DiGraphToposortError<NodeId>),
    /// Tried to topologically sort the dependency graph.
    #[error("Failed to topologically sort the dependency graph: {0}")]
    DependencySort(DiGraphToposortError<NodeId>),
    /// Tried to topologically sort the flattened dependency graph.
    #[error("Failed to topologically sort the flattened dependency graph: {0}")]
    FlatDependencySort(DiGraphToposortError<SystemKey>),
    /// Tried to order a system (set) relative to a system set it belongs to.
    #[error("`{:?}` and `{:?}` have both `in_set` and `before`-`after` relationships (these might be transitive). This combination is unsolvable as a system cannot run before or after a set it belongs to.", .0.0, .0.1)]
    CrossDependency(#[from] DagCrossDependencyError<NodeId>),
    /// Tried to order system sets that share systems.
    #[error("`{:?}` and `{:?}` have a `before`-`after` relationship (which may be transitive) but share systems.", .0.0, .0.1)]
    SetsHaveOrderButIntersect(#[from] DagOverlappingGroupError<SystemSetKey>),
    /// Tried to order a system (set) relative to all instances of some system function.
    #[error(transparent)]
    SystemTypeSetAmbiguity(#[from] SystemTypeSetAmbiguityError),
    /// Tried to run a schedule before all of its systems have been initialized.
    #[error("Tried to run a schedule before all of its systems have been initialized.")]
    Uninitialized,
}

impl ScheduleBuildError {
    /// Renders the error with node ids replaced by their names, resolved in `graph` (the one the
    /// schedule was built from).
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
            ScheduleBuildError::CrossDependency(DagCrossDependencyError(a, b)) => format!(
                "{} `{}` and {} `{}` have both `in_set` and `before`-`after` relationships (these might be transitive). \
                This combination is unsolvable as a system cannot run before or after a set it belongs to.",
                a.kind(),
                graph.get_node_name(a),
                b.kind(),
                graph.get_node_name(b)
            ),
            ScheduleBuildError::SetsHaveOrderButIntersect(DagOverlappingGroupError(a, b)) => {
                format!(
                    "`{}` and `{}` have a `before`-`after` relationship (which may be transitive) but share systems.",
                    graph.get_node_name(&NodeId::Set(*a)),
                    graph.get_node_name(&NodeId::Set(*b)),
                )
            }
            ScheduleBuildError::SystemTypeSetAmbiguity(SystemTypeSetAmbiguityError(set)) => {
                let name = graph.get_node_name(&NodeId::Set(*set));
                format!(
                    "Tried to order against `{name}` in a schedule that has more than one `{name}` instance. `{name}` is a \
                    `SystemTypeSet` and cannot be used for ordering if ambiguous. Use a different set without this restriction."
                )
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

/// Renders redundant `(parent, child)` hierarchy edges for the build warning.
pub(crate) fn hierarchy_redundancy_to_string(
    transitive_edges: &[(NodeId, NodeId)],
    graph: &ScheduleGraph,
) -> String {
    let mut message = String::from("hierarchy contains redundant edge(s)");
    for (parent, child) in transitive_edges {
        writeln!(
            message,
            " -- {} `{}` cannot be child of {} `{}`, longer path exists",
            child.kind(),
            graph.get_node_name(child),
            parent.kind(),
            graph.get_node_name(parent),
        )
        .unwrap();
    }
    message
}
