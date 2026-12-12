use anvil_utils::prelude::ShortName;

use crate::{
    query::{AccessConflicts, FilteredAccess, FilteredAccessSet},
    system::SystemMeta,
};

/// Represents the access a [`System`] requires to the [`World`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SystemAccess {
    #[default]
    None,
    Shared(FilteredAccessSet),
    Exclusive,
}

impl SystemAccess {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub fn is_exclusive(&self) -> bool {
        matches!(self, Self::Exclusive)
    }

    pub fn get_conflicts_single(&self, filtered_access: &FilteredAccess) -> AccessConflicts {
        match self {
            SystemAccess::None => AccessConflicts::empty(),
            SystemAccess::Shared(access) => access.get_conflicts_single(filtered_access),
            SystemAccess::Exclusive => AccessConflicts::All,
        }
    }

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

    pub fn try_add(&mut self, filtered_access: FilteredAccess) -> Result<(), AccessConflicts> {
        let conflicts = self.get_conflicts_single(&filtered_access);
        self.ensure_filtered_access(filtered_access);
        if conflicts.is_empty() {
            Ok(())
        } else {
            Err(conflicts)
        }
    }

    pub fn ensure_filtered_access(&mut self, filtered_access: FilteredAccess) {
        self.ensure_metadata_access();
        if let Self::Shared(access) = self {
            access.add(filtered_access);
        }
    }

    pub fn ensure_metadata_access(&mut self) {
        if let Self::None = self {
            *self = Self::Shared(FilteredAccessSet::new());
        }
    }

    pub fn extend(&mut self, other: Self) {
        match (&mut *self, other) {
            (_, Self::None) | (Self::Exclusive, _) => {}
            (Self::None, Self::Shared(other_access)) => {
                *self = Self::Shared(other_access);
            }
            (Self::Shared(access), Self::Shared(other_access)) => {
                access.extend(other_access);
            }
            (_, Self::Exclusive) => {
                *self = Self::Exclusive;
            }
        }
    }
}
