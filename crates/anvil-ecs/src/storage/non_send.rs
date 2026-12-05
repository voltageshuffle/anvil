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
///
/// Values of this type will panic if dropped from a different thread.
pub struct NonSendData {
    /// Capacity is 1, length is 1 if `is_present` and 0 otherwise.
    data: BlobArray,
    is_present: bool,
    added_ticks: UnsafeCell<Tick>,
    changed_ticks: UnsafeCell<Tick>,
    type_name: DebugName,
    origin_thread_id: Option<ThreadId>,
}

impl Drop for NonSendData {
    fn drop(&mut self) {
        // If this is running on the wrong thread to access the data
        // then it cannot be dropped and must be forgotten,
        // but the memory can still be deallocated.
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
        // SAFETY: Drop is only called once upon dropping the NonSendData
        // and is inaccessible after this as the parent NonSendData has
        // been dropped. The check above will ensure that the
        // data is only dropped on the thread it was inserted from.
        unsafe {
            self.data.drop(1, self.is_present().into());
        }
    }
}

impl NonSendData {
    /// The only row in the underlying `BlobArray`.
    const ROW: usize = 0;

    /// Validates that the access to `NonSendData` is only done on the thread they were created from.
    #[inline]
    fn validate_access(&self) {
        if self.origin_thread_id != Some(anvil_platform::thread::current_id()) {
            // Panic in tests, as testing for aborting is nearly impossible
            panic!(
                "Attempted to access or drop non-send data {} from thread {:?} on a thread {:?}. This is not allowed. Aborting.",
                self.type_name,
                self.origin_thread_id,
                anvil_platform::thread::current_id()
            );
        }
    }

    /// Returns true if the data is populated.
    #[inline]
    pub fn is_present(&self) -> bool {
        self.is_present
    }

    /// Returns references to the data and its change ticks, if it exists.
    #[inline]
    pub(crate) fn get_with_ticks(&self) -> Option<(Ptr<'_>, ComponentTickCells<'_>)> {
        self.is_present().then(|| {
            self.validate_access();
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
    /// it will be replaced.
    ///
    /// # Safety
    /// - `value` must be valid for the underlying type for the data.
    #[inline]
    pub(crate) unsafe fn insert(&mut self, value: OwningPtr<'_>, change_tick: Tick) {
        if self.is_present() {
            self.validate_access();
            // SAFETY: The caller ensures that the provided value is valid for the underlying type and
            // is properly initialized. We've ensured that a value is already present and previously
            // initialized.
            unsafe { self.data.replace_unchecked(Self::ROW, value) };
        } else {
            {
                self.origin_thread_id = Some(anvil_platform::thread::current_id());
            }
            // SAFETY:
            // - There is only one element, and it's always allocated.
            // - The caller guarantees must be valid for the underlying type and thus its
            //   layout must be identical.
            // - The value was previously not present and thus must not have been initialized.
            unsafe { self.data.initialize_unchecked(Self::ROW, value) };
            *self.added_ticks.deref_mut() = change_tick;
            self.is_present = true;
        }
        *self.changed_ticks.deref_mut() = change_tick;
    }

    /// Takes the value out, if present; the caller owns and must drop it.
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
    /// Returns true if there is no `!Send` data stored in the [`World`],
    /// false otherwise.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.non_sends.is_empty()
    }

    /// Gets read-only access to some `!Send` data, if it exists.
    #[inline]
    pub fn get(&self, component_id: ComponentId) -> Option<&NonSendData> {
        self.non_sends.get(component_id)
    }

    /// Gets mutable access to some `!Send` data, if it exists.
    #[inline]
    pub(crate) fn get_mut(&mut self, component_id: ComponentId) -> Option<&mut NonSendData> {
        self.non_sends.get_mut(component_id)
    }

    /// Clears all non send data.
    #[inline]
    pub fn clear(&mut self) {
        self.non_sends.clear();
    }

    /// Fetches or initializes new `!Send` data and returns back its underlying column.
    pub(crate) fn initialize_with(
        &mut self,
        component_id: ComponentId,
        components: &Components,
    ) -> &mut NonSendData {
        self.non_sends.get_or_insert_with(component_id, || {
            let component_info = components.get_info(component_id).unwrap();
            // SAFETY:
            // * component_info.drop() is valid for the types that will be inserted.
            // * `ComponentInfo` ensures that `layout().size()` is a multiple of `layout().align()`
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
