//! Dense resource storage: one [`ResourceData`] slot per resource type in a `Vec`, indexed by a `u32` that `Res` /
//! `ResMut` cache in their param state. A resource is not an entity or a component value; its slot is the only
//! place its value and ticks live.

use crate::{
    change_detection::{CheckChangeTicks, ComponentTickCells, ComponentTicks, Tick},
    component::{ComponentId, Components},
    storage::blob_array::BlobArray,
};
use anvil_platform::vec::Vec;
use anvil_ptr::{OwningPtr, Ptr, UnsafeCellDeref};
use core::cell::UnsafeCell;

/// The value and ticks of one resource type; the value is absent until inserted and after removal.
pub struct ResourceData {
    data: BlobArray,
    present: bool,
    mutable: bool,
    component: ComponentId,
    added: UnsafeCell<Tick>,
    changed: UnsafeCell<Tick>,
}

impl Drop for ResourceData {
    fn drop(&mut self) {
        // SAFETY: dropped once; the single row is initialized exactly when `present` is set.
        unsafe { self.data.drop(1, usize::from(self.present)) };
    }
}

impl ResourceData {
    const ROW: usize = 0;

    #[inline]
    pub fn is_present(&self) -> bool {
        self.present
    }

    #[inline]
    pub fn component_id(&self) -> ComponentId {
        self.component
    }

    #[inline]
    pub fn is_mutable(&self) -> bool {
        self.mutable
    }

    #[inline]
    pub fn ticks(&self) -> ComponentTicks {
        // SAFETY: ticks are written only through `&mut self` or by the unique holder of the resource's access.
        unsafe {
            ComponentTicks {
                added: *self.added.deref(),
                changed: *self.changed.deref(),
            }
        }
    }

    #[inline]
    pub(crate) fn get_with_ticks(&self) -> Option<(Ptr<'_>, ComponentTickCells<'_>)> {
        self.present.then(|| {
            (
                // SAFETY: a value is present, and there is only one row.
                unsafe { self.data.get_unchecked(Self::ROW) },
                ComponentTickCells {
                    added: &self.added,
                    changed: &self.changed,
                    summary_tick: None,
                },
            )
        })
    }

    /// Stores `value`; an existing value is replaced (and dropped) and keeps its `added` tick.
    /// # Safety
    /// `value` must be valid for the resource's type.
    #[inline]
    pub(crate) unsafe fn insert(&mut self, value: OwningPtr<'_>, change_tick: Tick) {
        if self.present {
            // SAFETY: a value is present; the caller guarantees `value`'s type.
            unsafe { self.data.replace_unchecked(Self::ROW, value) };
        } else {
            // SAFETY: the row is allocated and uninitialized; the caller guarantees `value`'s type.
            unsafe { self.data.initialize_unchecked(Self::ROW, value) };
            *self.added.get_mut() = change_tick;
            self.present = true;
        }
        *self.changed.get_mut() = change_tick;
    }

    /// Moves the value out; the caller owns it.
    #[inline]
    pub(crate) fn remove(&mut self) -> Option<OwningPtr<'_>> {
        if !self.present {
            return None;
        }
        self.present = false;
        // SAFETY: the row was initialized (`present` was set); the caller takes ownership.
        Some(unsafe { self.data.get_unchecked_mut(Self::ROW).promote() })
    }

    /// Drops the value in place; `false` when none was present.
    pub(crate) fn drop_value(&mut self) -> bool {
        if !self.present {
            return false;
        }
        self.present = false;
        // SAFETY: the row was initialized (`present` was set) and is now unreachable.
        unsafe { self.data.clear(1) };
        true
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        self.added.get_mut().check_tick(check);
        self.changed.get_mut().check_tick(check);
    }
}

const NONE: u32 = u32::MAX;

/// Every resource slot of a world and the map from component id to slot.
#[derive(Default)]
pub struct Resources {
    slots: Vec<ResourceData>,
    by_component: Vec<u32>,
}

impl Resources {
    #[inline]
    pub fn index_of(&self, component: ComponentId) -> Option<u32> {
        match self.by_component.get(component.index()) {
            Some(&index) if index != NONE => Some(index),
            _ => None,
        }
    }

    /// The slot index of `component`'s resource, created empty on first use.
    pub(crate) fn register(&mut self, component: ComponentId, components: &Components) -> u32 {
        if let Some(index) = self.index_of(component) {
            return index;
        }
        let info = components
            .get_info(component)
            .expect("resource component is registered");
        // SAFETY: `drop` is valid for the resource's values; a type's size is a multiple of its alignment.
        let data = unsafe { BlobArray::with_capacity(info.layout(), info.drop(), 1) };
        let index = self.slots.len() as u32;
        self.slots.push(ResourceData {
            data,
            present: false,
            mutable: info.mutable(),
            component,
            added: UnsafeCell::new(Tick::new(0)),
            changed: UnsafeCell::new(Tick::new(0)),
        });
        if self.by_component.len() <= component.index() {
            self.by_component.resize(component.index() + 1, NONE);
        }
        self.by_component[component.index()] = index;
        index
    }

    /// # Panics
    /// `index` was not returned by [`Self::register`] on this store (debug builds).
    #[inline]
    pub fn get(&self, index: u32) -> &ResourceData {
        debug_assert!((index as usize) < self.slots.len());
        // SAFETY: indices come from `register`, and slots are never removed.
        unsafe { self.slots.get_unchecked(index as usize) }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, index: u32) -> &mut ResourceData {
        debug_assert!((index as usize) < self.slots.len());
        // SAFETY: as for `get`.
        unsafe { self.slots.get_unchecked_mut(index as usize) }
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &ResourceData> {
        self.slots.iter()
    }

    /// Drops every value; slots and their indices stay valid.
    pub(crate) fn clear(&mut self) {
        for slot in &mut self.slots {
            slot.drop_value();
        }
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        for slot in &mut self.slots {
            slot.check_change_ticks(check);
        }
    }
}
