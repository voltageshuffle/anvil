use alloc::vec::Vec;
use core::{
    fmt::{self, Debug},
    ops::Range,
};

use anvil_base::collections::HashMap;
use anvil_utils::prelude::DebugName;
use slotmap::{Key, KeyData, SecondaryMap, SlotMap, new_key_type};

use crate::{
    change_detection::CheckChangeTicks,
    schedule::graph::{Direction, GraphNodeId},
    system::{Arena, Entry, ErasedSystem, SystemStateFlags},
    world::World,
};

new_key_type! {
    /// A unique identifier for a system in a [`ScheduleGraph`].
    pub struct SystemKey;
    /// A unique identifier for a system set in a [`ScheduleGraph`].
    pub struct SystemSetKey;
}

impl GraphNodeId for SystemKey {
    type Adjacent = (SystemKey, Direction);
    type Edge = (SystemKey, SystemKey);

    fn kind(&self) -> &'static str {
        "system"
    }
}

impl GraphNodeId for SystemSetKey {
    type Adjacent = (SystemSetKey, Direction);
    type Edge = (SystemSetKey, SystemSetKey);

    fn kind(&self) -> &'static str {
        "system set"
    }
}

impl TryFrom<NodeId> for SystemKey {
    type Error = SystemSetKey;

    fn try_from(value: NodeId) -> Result<Self, Self::Error> {
        match value {
            NodeId::System(key) => Ok(key),
            NodeId::Set(key) => Err(key),
        }
    }
}

impl TryFrom<NodeId> for SystemSetKey {
    type Error = SystemKey;

    fn try_from(value: NodeId) -> Result<Self, Self::Error> {
        match value {
            NodeId::System(key) => Err(key),
            NodeId::Set(key) => Ok(key),
        }
    }
}

/// Unique identifier for a system or system set stored in a [`ScheduleGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NodeId {
    System(SystemKey),
    Set(SystemSetKey),
}

impl NodeId {
    pub const fn is_system(&self) -> bool {
        matches!(self, NodeId::System(_))
    }

    pub const fn as_system(&self) -> Option<SystemKey> {
        match self {
            NodeId::System(system) => Some(*system),
            NodeId::Set(_) => None,
        }
    }

    pub const fn as_set(&self) -> Option<SystemSetKey> {
        match self {
            NodeId::System(_) => None,
            NodeId::Set(set) => Some(*set),
        }
    }
}

impl GraphNodeId for NodeId {
    type Adjacent = CompactNodeIdAndDirection;
    type Edge = CompactNodeIdPair;

    fn kind(&self) -> &'static str {
        match self {
            NodeId::System(n) => n.kind(),
            NodeId::Set(n) => n.kind(),
        }
    }
}

impl From<SystemKey> for NodeId {
    fn from(system: SystemKey) -> Self {
        NodeId::System(system)
    }
}

impl From<SystemSetKey> for NodeId {
    fn from(set: SystemSetKey) -> Self {
        NodeId::Set(set)
    }
}

/// Compact storage of a [`NodeId`] and a [`Direction`].
#[derive(Clone, Copy)]
pub struct CompactNodeIdAndDirection {
    key: KeyData,
    is_system: bool,
    direction: Direction,
}

impl Debug for CompactNodeIdAndDirection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tuple: (_, _) = (*self).into();
        tuple.fmt(f)
    }
}

impl From<(NodeId, Direction)> for CompactNodeIdAndDirection {
    fn from((id, direction): (NodeId, Direction)) -> Self {
        let key = match id {
            NodeId::System(key) => key.data(),
            NodeId::Set(key) => key.data(),
        };
        let is_system = id.is_system();

        Self {
            key,
            is_system,
            direction,
        }
    }
}

impl From<CompactNodeIdAndDirection> for (NodeId, Direction) {
    fn from(value: CompactNodeIdAndDirection) -> Self {
        let node = match value.is_system {
            true => NodeId::System(value.key.into()),
            false => NodeId::Set(value.key.into()),
        };

        (node, value.direction)
    }
}

/// Compact storage of a [`NodeId`] pair.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub struct CompactNodeIdPair {
    key_a: KeyData,
    key_b: KeyData,
    is_system_a: bool,
    is_system_b: bool,
}

impl Debug for CompactNodeIdPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tuple: (_, _) = (*self).into();
        tuple.fmt(f)
    }
}

impl From<(NodeId, NodeId)> for CompactNodeIdPair {
    fn from((a, b): (NodeId, NodeId)) -> Self {
        let key_a = match a {
            NodeId::System(index) => index.data(),
            NodeId::Set(index) => index.data(),
        };
        let is_system_a = a.is_system();

        let key_b = match b {
            NodeId::System(index) => index.data(),
            NodeId::Set(index) => index.data(),
        };
        let is_system_b = b.is_system();

        Self {
            key_a,
            key_b,
            is_system_a,
            is_system_b,
        }
    }
}

impl From<CompactNodeIdPair> for (NodeId, NodeId) {
    fn from(value: CompactNodeIdPair) -> Self {
        let a = match value.is_system_a {
            true => NodeId::System(value.key_a.into()),
            false => NodeId::Set(value.key_a.into()),
        };

        let b = match value.is_system_b {
            true => NodeId::System(value.key_b.into()),
            false => NodeId::Set(value.key_b.into()),
        };

        (a, b)
    }
}

/// One system of a schedule graph: its arena entry and the flags it reported when initialized.
#[derive(Clone, Copy)]
pub(crate) struct SystemNode {
    pub(crate) entry: Entry,
    pub(crate) flags: SystemStateFlags,
}

/// Container for systems in a schedule, and the arena holding the state of every system and condition
/// (system-set conditions included).
#[derive(Default)]
pub struct Systems {
    nodes: SlotMap<SystemKey, SystemNode>,
    conditions: SecondaryMap<SystemKey, Vec<Entry>>,
    arena: Arena,
    uninit: Vec<SystemKey>,
}

impl Systems {
    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub(crate) fn node(&self, key: SystemKey) -> SystemNode {
        self.nodes[key]
    }

    pub(crate) fn name(&self, key: SystemKey) -> DebugName {
        let entry = self.nodes[key].entry;
        // SAFETY: the entry's state lives in this arena.
        unsafe { (entry.cold.name)(self.arena.at_ref(entry.state)) }
    }

    pub(crate) fn has_conditions(&self, key: SystemKey) -> bool {
        self.conditions
            .get(key)
            .is_some_and(|conditions| !conditions.is_empty())
    }

    pub(crate) fn conditions(&self, key: SystemKey) -> &[Entry] {
        &self.conditions[key]
    }

    /// The start of the state arena, valid until a system is added.
    #[inline]
    pub(crate) fn arena_base(&mut self) -> *mut u8 {
        self.arena.base()
    }

    pub(crate) fn adopt(&mut self, condition: ErasedSystem) -> Entry {
        self.arena.adopt(condition)
    }

    pub(crate) fn insert(
        &mut self,
        system: ErasedSystem,
        conditions: Vec<ErasedSystem>,
    ) -> SystemKey {
        let entry = self.arena.adopt(system);
        let key = self.nodes.insert(SystemNode {
            entry,
            flags: SystemStateFlags::empty(),
        });
        let conditions = conditions
            .into_iter()
            .map(|condition| self.arena.adopt(condition))
            .collect();
        self.conditions.insert(key, conditions);
        self.uninit.push(key);
        key
    }

    pub(crate) fn is_initialized(&self) -> bool {
        self.uninit.is_empty()
    }

    pub(crate) fn initialize(&mut self, world: &mut World) {
        for key in self.uninit.drain(..) {
            let node = &mut self.nodes[key];
            // SAFETY: the entry's state lives in this arena.
            unsafe {
                (node.entry.cold.init)(self.arena.at(node.entry.state), world);
                node.flags = (node.entry.cold.flags)(self.arena.at_ref(node.entry.state));
            }
            for condition in &self.conditions[key] {
                // SAFETY: as above.
                unsafe { (condition.cold.init)(self.arena.at(condition.state), world) };
            }
        }
    }

    pub(crate) fn check_change_ticks(&mut self, entries: &[Entry], check: CheckChangeTicks) {
        let base = self.arena.base();
        for entry in entries {
            // SAFETY: the entries' states live in this arena.
            unsafe { (entry.cold.check_tick)(base.add(entry.state as usize), check) };
        }
    }
}

/// Container for system sets in a schedule: set ids and the conditions of each set.
#[derive(Default)]
pub struct SystemSets {
    sets: SlotMap<SystemSetKey, u32>,
    conditions: SecondaryMap<SystemSetKey, Vec<Entry>>,
    ids: HashMap<u32, SystemSetKey>,
    uninit: Vec<UninitializedSet>,
}

struct UninitializedSet {
    key: SystemSetKey,
    uninitialized_conditions: Range<usize>,
}

impl SystemSets {
    pub(crate) fn len(&self) -> usize {
        self.sets.len()
    }

    /// The set id of `key`.
    #[inline]
    pub(crate) fn id(&self, key: SystemSetKey) -> u32 {
        self.sets[key]
    }

    pub(crate) fn get_key_or_insert(&mut self, set: u32) -> SystemSetKey {
        *self.ids.entry(set).or_insert_with(|| {
            let key = self.sets.insert(set);
            self.conditions.insert(key, Vec::new());
            key
        })
    }

    pub(crate) fn has_conditions(&self, key: SystemSetKey) -> bool {
        self.conditions
            .get(key)
            .is_some_and(|conditions| !conditions.is_empty())
    }

    pub(crate) fn conditions(&self, key: SystemSetKey) -> &[Entry] {
        &self.conditions[key]
    }

    pub(crate) fn insert(&mut self, set: u32, new_conditions: Vec<Entry>) -> SystemSetKey {
        let key = self.get_key_or_insert(set);
        if !new_conditions.is_empty() {
            let current_conditions = &mut self.conditions[key];
            let start = current_conditions.len();
            self.uninit.push(UninitializedSet {
                key,
                uninitialized_conditions: start..(start + new_conditions.len()),
            });
            current_conditions.extend(new_conditions);
        }
        key
    }

    pub(crate) fn is_initialized(&self) -> bool {
        self.uninit.is_empty()
    }

    /// Initializes the new conditions; their state sits in `systems`' arena.
    pub(crate) fn initialize(&mut self, systems: &mut Systems, world: &mut World) {
        for uninit in self.uninit.drain(..) {
            for condition in &self.conditions[uninit.key][uninit.uninitialized_conditions] {
                // SAFETY: the entry's state lives in `systems`' arena.
                unsafe { (condition.cold.init)(systems.arena.at(condition.state), world) };
            }
        }
    }
}
