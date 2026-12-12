use crate::{
    change_detection::{CheckChangeTicks, ComponentTickCells, Tick},
    component::{ComponentId, Components},
    storage::{SparseSet, blob_array::BlobArray},
};
use anvil_ptr::{OwningPtr, Ptr, UnsafeCellDeref};
use anvil_utils::prelude::DebugName;
use core::cell::UnsafeCell;

// ANVIL-PATCH: thread ids from anvil_platform, so the non-send drop check works without std.
use anvil_platform::thread::ThreadId;

/// The type-erased backing storage and metadata for one instance of non send data within a [`World`].
pub struct NonSendData {
    data: BlobArray,
    is_present: bool,
    added_ticks: UnsafeCell<Tick>,
    changed_ticks: UnsafeCell<Tick>,
    type_name: DebugName,
    origin_thread_id: Option<ThreadId>,
}

impl Drop for NonSendData {
    fn drop(&mut self) {
        if self.is_present()
            && self.data.get_drop().is_some()
            && self.origin_thread_id != Some(anvil_platform::thread::current_id())
        {
            log::warn!(
                "Attempted drop non-send data {} from thread {:?} while dropping `World` in thread {:?}.  The data will be forgotten instead.",
                self.type_name,
                self.origin_thread_id,
                anvil_platform::thread::current_id()
            );
            self.is_present = false;
        }
        // SAFETY: Drop is only called once upon dropping the NonSendData.
        unsafe {
            self.data.drop(1, self.is_present().into());
        }
    }
}

impl NonSendData {
    const ROW: usize = 0;

    /// Fast-path check: systems touching non-send data run on the main thread, so this is debug-only.
    #[inline]
    fn debug_validate_access(&self) {
        debug_assert!(
            self.origin_thread_id == Some(anvil_platform::thread::current_id()),
            "non-send data {} accessed off its origin thread",
            self.type_name
        );
    }

    #[inline]
    fn validate_access(&self) {
        if self.origin_thread_id != Some(anvil_platform::thread::current_id()) {
            panic!(
                "Attempted to access or drop non-send data {} from thread {:?} on a thread {:?}. This is not allowed. Aborting.",
                self.type_name,
                self.origin_thread_id,
                anvil_platform::thread::current_id()
            );
        }
    }

    #[inline]
    pub fn is_present(&self) -> bool {
        self.is_present
    }

    #[inline]
    pub(crate) fn get_with_ticks(&self) -> Option<(Ptr<'_>, ComponentTickCells<'_>)> {
        self.is_present().then(|| {
            self.debug_validate_access();
            (
                // SAFETY: We've already checked if a value is present, and there should only be one.
                unsafe { self.data.get_unchecked(Self::ROW) },
                ComponentTickCells {
                    added: &self.added_ticks,
                    changed: &self.changed_ticks,
                    summary_tick: None,
                },
            )
        })
    }

    /// Inserts a value into the non-send data. If a value is already present
    /// # Safety
    /// - `value` must be valid for the underlying type for the data.
    #[inline]
    pub(crate) unsafe fn insert(&mut self, value: OwningPtr<'_>, change_tick: Tick) {
        if self.is_present() {
            self.validate_access();
            // SAFETY: The caller ensures that the provided value is valid for the underlying type and.
            unsafe { self.data.replace_unchecked(Self::ROW, value) };
        } else {
            {
                self.origin_thread_id = Some(anvil_platform::thread::current_id());
            }
            // SAFETY: There is only one element, and it's always allocated.
            unsafe { self.data.initialize_unchecked(Self::ROW, value) };
            *self.added_ticks.deref_mut() = change_tick;
            self.is_present = true;
        }
        *self.changed_ticks.deref_mut() = change_tick;
    }

    #[inline]
    pub(crate) fn remove(&mut self) -> Option<OwningPtr<'_>> {
        if !self.is_present() {
            return None;
        }
        self.validate_access();
        self.is_present = false;
        // SAFETY: the single row is initialized (`is_present` was set); the caller takes ownership.
        Some(unsafe { self.data.get_unchecked_mut(Self::ROW).promote() })
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        self.added_ticks.get_mut().check_tick(check);
        self.changed_ticks.get_mut().check_tick(check);
    }
}

/// The backing store for all non send data stored in the [`World`].
#[derive(Default)]
pub struct NonSends {
    non_sends: SparseSet<ComponentId, NonSendData>,
}

impl NonSends {
    #[inline]
    pub fn get(&self, component_id: ComponentId) -> Option<&NonSendData> {
        self.non_sends.get(component_id)
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, component_id: ComponentId) -> Option<&mut NonSendData> {
        self.non_sends.get_mut(component_id)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.non_sends.clear();
    }

    pub(crate) fn initialize_with(
        &mut self,
        component_id: ComponentId,
        components: &Components,
    ) -> &mut NonSendData {
        self.non_sends.get_or_insert_with(component_id, || {
            let component_info = components.get_info(component_id).unwrap();
            // SAFETY: component_info.drop() is valid for the types that will be inserted.
            let data = unsafe {
                BlobArray::with_capacity(component_info.layout(), component_info.drop(), 1)
            };
            NonSendData {
                data,
                is_present: false,
                added_ticks: UnsafeCell::new(Tick::new(0)),
                changed_ticks: UnsafeCell::new(Tick::new(0)),
                type_name: component_info.name(),
                origin_thread_id: None,
            }
        })
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        for info in self.non_sends.values_mut() {
            info.check_change_ticks(check);
        }
    }
}
