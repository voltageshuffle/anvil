use anvil_platform::vec::Vec;

mod dag;
mod graph_map;
mod tarjan_scc;

pub use dag::*;
pub use graph_map::{DiGraph, DiGraphToposortError, Direction, GraphNodeId};

#[derive(Clone, Copy)]
pub(crate) enum DependencyKind {
    Before,
    After,
}

pub(crate) struct Dependency {
    pub(crate) kind: DependencyKind,
    pub(crate) set: u32,
}

/// The sets a node is in and the sets it is ordered against, by set id.
#[derive(Default)]
pub struct GraphInfo {
    pub(crate) hierarchy: Vec<u32>,
    pub(crate) dependencies: Vec<Dependency>,
}
