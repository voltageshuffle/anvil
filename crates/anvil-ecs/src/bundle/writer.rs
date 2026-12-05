use crate::{component::ComponentId, relationship::RelationshipHookMode, world::EntityWorldMut};
use alloc::vec::Vec;
use anvil_ptr::OwningPtr;
use bumpalo::Bump;
use core::ptr::NonNull;

/// Enables pushing components to internal scratch space (uses a bump allocator), which can then be
/// written as a dynamic bundle. The contents are cleared after each write and the allocated scratch
/// space is reused across writes.
///
/// Also see [`BundleWriter`].
#[derive(Default)]
pub struct BundleScratch {
    // Correctness: this should never be made public or mismatched component ids could be inserted
    component_ids: Vec<ComponentId>,
    // Correctness: this should never be made public or arbitrary non-components could be inserted
    component_ptrs: Vec<NonNull<u8>>,
    // Safety: this cannot be exposed, otherwise `alloc.reset()` could be called in arbitrary places,
    // which could invalidate the data stored in `component_ptrs`.
    alloc: Bump,
}

impl BundleScratch {
    /// Creates a new [`BundleWriter`] using this scratch space. For safety / correctness, this will
    /// clear any existing components.
    ///
    /// Note that for performance reasons this will _not_ clear the internal allocator. To avoid leaking,
    /// make sure every component pushed to the [`BundleWriter`] is followed by either a
    /// [`BundleWriter::write`] or a `BundleScratch::manual_drop`.
    #[inline]
    pub fn writer<'a>(&'a mut self) -> BundleWriter<'a> {
        // This is necessary to ensure safety / correctness is maintained in the context of catch_unwind
        // or a skipped `write`
        self.component_ids.clear();
        self.component_ptrs.clear();
        BundleWriter(self)
    }

    /// Returns true if there are currently no components stored in the scratch space.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.component_ids.is_empty()
    }
}

/// Enables pushing components to the internal [`BundleScratch`], which can then be
/// written as a dynamic bundle.
///
/// Components pushed to this writer should either be followed by a [`BundleWriter::write`] or a
/// `BundleScratch::manual_drop` to avoid leaking.
pub struct BundleWriter<'a>(&'a mut BundleScratch);

// SAFETY: The `NonNull`s in component_ptrs are always a `Component`, which is Send
unsafe impl Send for BundleScratch where Bump: Send {}

impl<'a> BundleWriter<'a> {
    /// Writes the current contents of the bundle to the given `entity` and clears the scratch space.
    ///
    /// Runs with [`RelationshipHookMode::Run`] by default.
    /// Use [`write_with_relationship_hook_insert_mode`](Self::write_with_relationship_hook_insert_mode) if you need more flexibility.
    ///
    /// # Safety
    ///
    /// `entity` must be from the same world that all `Self::push_component` or `Self::push_component_by_id` calls since the last
    /// [`Self::write`] or [`Self::write_with_relationship_hook_insert_mode`] were called with.
    #[track_caller]
    pub unsafe fn write(self, entity: &mut EntityWorldMut) {
        // SAFETY: Same preconditions
        unsafe { self.write_with_relationship_hook_insert_mode(entity, RelationshipHookMode::Run) };
    }

    /// Writes the current contents of the bundle to the given `entity` and clears the scratch space.
    ///
    /// Also accepts [`RelationshipHookMode`] as an argument. Prefer [`write`](Self::write) to this if
    /// [`RelationshipHookMode::Run`] by default is enough.
    ///
    /// # Safety
    ///
    /// `entity` must be from the same world that all `Self::push_component` or `Self::push_component_by_id` calls since the last
    ///  [`Self::write`] or [`Self::write_with_relationship_hook_insert_mode`] were called with.
    #[track_caller]
    pub unsafe fn write_with_relationship_hook_insert_mode(
        self,
        entity: &mut EntityWorldMut,
        relationship_hook_insert_mode: RelationshipHookMode,
    ) {
        // SAFETY:
        // - All `component_ids` are from the same world as `entity`
        // - All `component_data_ptrs` are valid types represented by `component_ids`
        unsafe {
            entity.insert_by_ids_internal(
                &self.0.component_ids,
                self.0
                    .component_ptrs
                    .drain(..)
                    .map(|ptr| OwningPtr::new(ptr)),
                relationship_hook_insert_mode,
            );
        }
        self.0.component_ids.clear();
        self.0.alloc.reset();
    }

    /// Returns true if there are currently no components.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.component_ids.is_empty()
    }
}
