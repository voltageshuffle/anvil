use anvil_utils::prelude::ShortName;

use crate::{
    query::{AccessConflicts, FilteredAccess, FilteredAccessSet},
    system::SystemMeta,
};

/// Represents the access a [`System`] requires to the [`World`].
///
/// [`System`]: crate::system::System
/// [`World`]: crate::world::World
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SystemAccess {
    /// The system does not access the world at all.
    #[default]
    None,
    /// The system requires shared access to the world, which means it can run
    /// in parallel with other systems that also require shared access, as long
    /// as they don't require exclusive access to the same components.
    Shared(FilteredAccessSet),
    /// The system requires exclusive access to the world, meaning no other
    /// [`Shared`] or [`Exclusive`] system can run in parallel with it.
    ///
    /// [`Shared`]: SystemAccess::Shared
    /// [`Exclusive`]: SystemAccess::Exclusive
    Exclusive,
}

impl SystemAccess {
    /// Returns true if the system does not access the world at all, so it can run
    /// in parallel with any other system.
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Returns true if the system requires exclusive access to the world.
    pub fn is_exclusive(&self) -> bool {
        matches!(self, Self::Exclusive)
    }

    /// Returns true if this system's access is compatible with the other
    /// system's access, such that they can run in parallel without conflicting
    /// with each other.
    pub fn is_compatible(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, _) | (_, Self::None) => true,
            (Self::Shared(access), Self::Shared(other_access)) => {
                access.is_compatible(other_access)
            }
            (Self::Exclusive, _) | (_, Self::Exclusive) => false,
        }
    }

    /// Returns the conflicts between the system's current access and the
    /// provided access.
    ///
    /// - If the system currently has [`None`] access, it will return an empty
    ///   [`AccessConflicts`] (i.e. no conflicts).
    /// - If the system currently has [`Shared`] access, the conflicts between
    ///   individual components or resources will be returned.
    /// - If the system currently has [`Exclusive`] access, it will return
    ///   [`AccessConflicts::All`].
    ///
    /// [`None`]: SystemAccess::None
    /// [`Shared`]: SystemAccess::Shared
    /// [`Exclusive`]: SystemAccess::Exclusive
    pub fn get_conflicts_single(&self, filtered_access: &FilteredAccess) -> AccessConflicts {
        match self {
            SystemAccess::None => AccessConflicts::empty(),
            SystemAccess::Shared(access) => access.get_conflicts_single(filtered_access),
            SystemAccess::Exclusive => AccessConflicts::All,
        }
    }

    /// Returns the conflicts between the system's current access and another
    /// system's access.
    ///
    /// - If either system has [`None`] access, it will return an empty
    ///   [`AccessConflicts`] (i.e. no conflicts).
    /// - If both systems have [`Shared`] access, the conflicts between
    ///   individual components or resources will be returned.
    /// - If either system has [`Exclusive`] access, it will return
    ///   [`AccessConflicts::All`].
    ///
    /// [`None`]: SystemAccess::None
    /// [`Shared`]: SystemAccess::Shared
    /// [`Exclusive`]: SystemAccess::Exclusive
    pub fn get_conflicts(&self, other: &Self) -> AccessConflicts {
        match (self, other) {
            (SystemAccess::None, _) | (_, SystemAccess::None) => AccessConflicts::empty(),
            (SystemAccess::Shared(access), SystemAccess::Shared(other_access)) => {
                access.get_conflicts(other_access)
            }
            (SystemAccess::Exclusive, _) | (_, SystemAccess::Exclusive) => AccessConflicts::All,
        }
    }

    /// Marks the system as requiring shared access to the world, which means it
    /// can run in parallel with other systems that also require shared access,
    /// as long as they don't require exclusive access to the same components.
    ///
    /// The provided type `T` is used for error reporting in case of access conflicts;
    /// it should be the type of the system parameter that is requesting shared access.
    ///
    /// # Panics
    ///
    /// If the system already has exclusive access, this method will panic with
    /// an error message indicating the conflict.
    ///
    /// # Examples
    ///
    /// ## Only metadata access required
    ///
    /// If a system parameter requires access to world metadata but not any
    /// particular components, you may call this function without modifying the
    /// returned [`FilteredAccessSet`]:
    pub fn require_shared_access<T>(&mut self, system_meta: &SystemMeta) -> &mut FilteredAccessSet {
        match self {
            this @ Self::None => {
                *this = Self::Shared(FilteredAccessSet::new());
                if let Self::Shared(access) = this {
                    access
                } else {
                    unreachable!()
                }
            }
            Self::Shared(access) => access,
            Self::Exclusive => panic!(
                "error[B0002]: {} in system {} conflicts with a previous system parameter.",
                ShortName::of::<T>(),
                system_meta.name()
            ),
        }
    }

    /// Marks the system as requiring exclusive access to the world, meaning no
    /// other [`Shared`] or [`Exclusive`] system can run in parallel with it.
    ///
    /// The provided type `T` is used for error reporting in case of access conflicts;
    /// it should be the type of the system parameter that is requesting exclusive access.
    ///
    /// # Panics
    ///
    /// If the system already has shared or exclusive access, this method will
    /// panic with an error message indicating the conflict.
    ///
    /// [`Shared`]: SystemAccess::Shared
    /// [`Exclusive`]: SystemAccess::Exclusive
    pub fn require_exclusive_access<T>(&mut self, system_meta: &SystemMeta) {
        if !matches!(self, Self::None) {
            panic!(
                "error[B0002]: {} in system {} conflicts with a previous system parameter.",
                ShortName::of::<T>(),
                system_meta.name()
            );
        }
        *self = Self::Exclusive;
    }

    /// Attempts to add the provided [`FilteredAccess`] to the system's current access.
    ///
    /// - If the system currently has [`None`] access, it will change this access
    ///   to [`Shared`] and add the provided [`FilteredAccess`].
    /// - If the system currently has [`Shared`] access, it will check for conflicts
    ///   with the provided [`FilteredAccess`]. If there are no conflicts, it will
    ///   add the provided [`FilteredAccess`]. If there are conflicts, it will return
    ///   an [`AccessConflicts`] error.
    /// - If the system currently has [`Exclusive`] access, it will error
    ///   with [`AccessConflicts::All`].
    ///
    /// # Errors
    ///
    /// If there are conflicts with the system's current access, an
    /// [`AccessConflicts`] error will be returned.
    ///
    /// [`None`]: SystemAccess::None
    /// [`Shared`]: SystemAccess::Shared
    /// [`Exclusive`]: SystemAccess::Exclusive
    pub fn try_add(&mut self, filtered_access: FilteredAccess) -> Result<(), AccessConflicts> {
        let conflicts = self.get_conflicts_single(&filtered_access);
        self.ensure_filtered_access(filtered_access);
        if conflicts.is_empty() {
            Ok(())
        } else {
            Err(conflicts)
        }
    }

    /// Marks the system as requiring access to certain or all components or
    /// resources in the [`World`].
    ///
    /// [`World`]: crate::world::World
    pub fn ensure_filtered_access(&mut self, filtered_access: FilteredAccess) {
        self.ensure_metadata_access();
        // If the system is `Exclusive` then we already have access to everything,
        // so we don't need to add anything.
        if let Self::Shared(access) = self {
            access.add(filtered_access);
        }
    }

    /// Marks the system as requiring access to [`World`] metadata
    /// (e.g. [`Archetypes`], [`Components`], etc.).
    ///
    /// [`World`]: crate::world::World
    /// [`Archetypes`]: crate::archetype::Archetypes
    /// [`Components`]: crate::component::Components
    pub fn ensure_metadata_access(&mut self) {
        // If the system is `Shared` or `Exclusive` then we already have access
        // to metadata, so we don't need to add anything.
        if let Self::None = self {
            *self = Self::Shared(FilteredAccessSet::new());
        }
    }

    /// Merges the provided [`SystemAccess`] into the system's current access.
    pub fn extend(&mut self, other: Self) {
        match (&mut *self, other) {
            (_, Self::None) | (Self::Exclusive, _) => {
                // Do nothing: nothing was added, or already at maximum access level
            }
            (Self::None, Self::Shared(other_access)) => {
                // Upgrade self to Shared with the other access
                *self = Self::Shared(other_access);
            }
            (Self::Shared(access), Self::Shared(other_access)) => {
                // Merge the other access into self
                access.extend(other_access);
            }
            (_, Self::Exclusive) => {
                // Upgrade self to Exclusive
                *self = Self::Exclusive;
            }
        }
    }
}
