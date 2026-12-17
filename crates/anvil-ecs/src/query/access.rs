use crate::bitset::{BitSet, Ones};
use crate::component::ComponentId;
use anvil_platform::{vec, vec::Vec};
use core::iter::FusedIterator;
use core::mem;

/// A set of bits that is either a finite set, or the set complement of a finite set.
#[derive(PartialEq, Eq, Clone)]
pub enum InvertibleComponentIdSet {
    Included(ComponentIdSet),
    Excluded(ComponentIdSet),
}

impl Default for InvertibleComponentIdSet {
    fn default() -> Self {
        Self::new()
    }
}

impl InvertibleComponentIdSet {
    #[inline]
    pub const fn new() -> Self {
        Self::Included(ComponentIdSet::new())
    }

    #[inline]
    pub const fn new_all() -> Self {
        Self::Excluded(ComponentIdSet::new())
    }

    #[inline]
    pub fn insert(&mut self, index: ComponentId) {
        match self {
            Self::Included(included) => included.insert(index),
            Self::Excluded(excluded) => excluded.remove(index),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub fn all(&mut self) {
        *self = Self::new_all();
    }

    #[inline]
    pub fn contains(&self, index: ComponentId) -> bool {
        match self {
            Self::Included(included) => included.contains(index),
            Self::Excluded(excluded) => !excluded.contains(index),
        }
    }

    #[inline]
    pub fn into_finite_set(self) -> Option<ComponentIdSet> {
        match self {
            Self::Included(included) => Some(included),
            Self::Excluded(_) => None,
        }
    }

    pub fn union_with(&mut self, other: &Self) {
        match (&mut *self, other) {
            (Self::Included(this), Self::Included(other)) => this.union_with(other),
            (Self::Included(this), Self::Excluded(other)) => {
                this.difference_from(other);
                *self = Self::Excluded(mem::take(this));
            }
            (Self::Excluded(this), Self::Included(other)) => this.difference_with(other),
            (Self::Excluded(this), Self::Excluded(other)) => this.intersect_with(other),
        }
    }

    pub fn intersect_with(&mut self, other: &Self) {
        match (&mut *self, other) {
            (Self::Included(this), Self::Included(other)) => this.intersect_with(other),
            (Self::Included(this), Self::Excluded(other)) => this.difference_with(other),
            (Self::Excluded(this), Self::Included(other)) => {
                this.difference_from(other);
                *self = Self::Included(mem::take(this));
            }
            (Self::Excluded(this), Self::Excluded(other)) => this.union_with(other),
        }
    }

    pub fn intersection(&self, other: &Self) -> Self {
        let mut result = self.clone();
        result.intersect_with(other);
        result
    }

    pub fn is_disjoint(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Included(this), Self::Included(other)) => this.is_disjoint(other),
            (Self::Included(this), Self::Excluded(other)) => this.is_subset(other),
            (Self::Excluded(this), Self::Included(other)) => other.is_subset(this),
            (Self::Excluded(_), Self::Excluded(_)) => false,
        }
    }
}

/// Tracks read and write access to specific components, to ensure soundness during system initialization and execution.
#[derive(Eq, PartialEq, Default)]
pub struct Access {
    reads: InvertibleComponentIdSet,
    writes: InvertibleComponentIdSet,
    archetypal: ComponentIdSet,
}

impl Clone for Access {
    fn clone(&self) -> Self {
        Self {
            reads: self.reads.clone(),
            writes: self.writes.clone(),
            archetypal: self.archetypal.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.reads.clone_from(&source.reads);
        self.writes.clone_from(&source.writes);
        self.archetypal.clone_from(&source.archetypal);
    }
}

impl Access {
    pub const fn new() -> Self {
        Self {
            reads: InvertibleComponentIdSet::new(),
            writes: InvertibleComponentIdSet::new(),
            archetypal: ComponentIdSet::new(),
        }
    }

    pub fn add_read(&mut self, index: ComponentId) {
        self.reads.insert(index);
    }

    pub fn add_write(&mut self, index: ComponentId) {
        self.reads.insert(index);
        self.writes.insert(index);
    }

    pub fn add_archetypal(&mut self, index: ComponentId) {
        self.archetypal.insert(index);
    }

    pub fn has_read(&self, index: ComponentId) -> bool {
        self.reads.contains(index)
    }

    pub fn has_write(&self, index: ComponentId) -> bool {
        self.writes.contains(index)
    }

    pub fn has_archetypal(&self, index: ComponentId) -> bool {
        self.archetypal.contains(index)
    }

    #[inline]
    pub fn write_all(&mut self) {
        self.reads.all();
        self.writes.all();
    }

    pub fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    pub fn extend(&mut self, other: &Access) {
        self.reads.union_with(&other.reads);
        self.writes.union_with(&other.writes);
        self.archetypal.union_with(&other.archetypal);
    }

    pub fn is_compatible(&self, other: &Access) -> bool {
        self.writes.is_disjoint(&other.reads) && other.writes.is_disjoint(&self.reads)
    }

    #[inline]
    pub fn get_conflicts(&self, other: &Access) -> AccessConflicts {
        let mut conflicts = self.writes.intersection(&other.reads);
        conflicts.union_with(&other.writes.intersection(&self.reads));
        conflicts
            .into_finite_set()
            .map_or(AccessConflicts::All, AccessConflicts::Individual)
    }
}

#[derive(Eq, PartialEq)]
pub struct FilteredAccess {
    pub(crate) access: Access,
    pub(crate) required: ComponentIdSet,
    pub(crate) filter_sets: Vec<AccessFilters>,
}

impl Clone for FilteredAccess {
    fn clone(&self) -> Self {
        Self {
            access: self.access.clone(),
            required: self.required.clone(),
            filter_sets: self.filter_sets.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.access.clone_from(&source.access);
        self.required.clone_from(&source.required);
        self.filter_sets.clone_from(&source.filter_sets);
    }
}

impl Default for FilteredAccess {
    fn default() -> Self {
        Self::matches_everything()
    }
}

impl From<FilteredAccess> for FilteredAccessSet {
    fn from(filtered_access: FilteredAccess) -> Self {
        let mut base = FilteredAccessSet::default();
        base.add(filtered_access);
        base
    }
}

#[derive(PartialEq, Eq)]
pub enum AccessConflicts {
    All,
    Individual(ComponentIdSet),
}

impl From<ComponentIdSet> for AccessConflicts {
    #[inline]
    fn from(value: ComponentIdSet) -> Self {
        Self::Individual(value)
    }
}

impl AccessConflicts {
    fn add(&mut self, other: &Self) {
        match (self, other) {
            (s, AccessConflicts::All) => {
                *s = AccessConflicts::All;
            }
            (AccessConflicts::Individual(this), AccessConflicts::Individual(other)) => {
                this.extend(other);
            }
            _ => {}
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            Self::All => false,
            Self::Individual(set) => set.is_clear(),
        }
    }

    pub(crate) fn empty() -> Self {
        Self::Individual(ComponentIdSet::new())
    }
}

impl FilteredAccess {
    pub fn matches_everything() -> Self {
        Self {
            access: Access::default(),
            required: ComponentIdSet::default(),
            filter_sets: vec![AccessFilters::default()],
        }
    }

    pub fn matches_nothing() -> Self {
        Self {
            access: Access::default(),
            required: ComponentIdSet::default(),
            filter_sets: Vec::new(),
        }
    }

    #[inline]
    pub fn access(&self) -> &Access {
        &self.access
    }

    #[inline]
    pub fn access_mut(&mut self) -> &mut Access {
        &mut self.access
    }

    // ANVIL-PATCH: the builders below are init-time only and not inlined into each query term's
    // `update_component_access`.
    #[inline(never)]
    pub fn add_read(&mut self, index: ComponentId) {
        self.access.add_read(index);
        self.add_required(index);
        self.and_with(index);
    }

    #[inline(never)]
    pub fn add_write(&mut self, index: ComponentId) {
        self.access.add_write(index);
        self.add_required(index);
        self.and_with(index);
    }

    fn add_required(&mut self, index: ComponentId) {
        self.required.insert(index);
    }

    #[inline(never)]
    pub fn and_with(&mut self, index: ComponentId) {
        for filter in &mut self.filter_sets {
            filter.with.insert(index);
        }
    }

    #[inline(never)]
    pub fn and_without(&mut self, index: ComponentId) {
        for filter in &mut self.filter_sets {
            filter.without.insert(index);
        }
    }

    pub fn append_or(&mut self, other: &FilteredAccess) {
        self.filter_sets.extend_from_slice(&other.filter_sets);
    }

    pub fn extend_access(&mut self, other: &FilteredAccess) {
        self.access.extend(&other.access);
    }

    // ANVIL-PATCH: the query terms' `update_component_access` bodies are non-generic builders here (one copy,
    // init-time only); the generic term supplies the component name and, for combinators, the sub-term closures.

    /// `&T` / `Ref<T>` / `Added<T>` / `Changed<T>`: reads `id`, which nothing earlier in the query writes.
    #[inline(never)]
    pub(crate) fn add_read_unique(&mut self, id: ComponentId) {
        if self.access.has_write(id) {
            panic!();
        }
        self.add_read(id);
    }

    /// `&mut T` / `Mut<T>`: writes `id`, which nothing earlier in the query reads.
    #[inline(never)]
    pub(crate) fn add_write_unique(&mut self, id: ComponentId) {
        if self.access.has_read(id) {
            panic!();
        }
        self.add_write(id);
    }

    /// `Option<T>`: `T`'s access (`update`) without its filters.
    #[inline(never)]
    pub(crate) fn extend_optional(&mut self, update: &dyn Fn(&mut FilteredAccess)) {
        let mut intermediate = self.clone();
        update(&mut intermediate);
        self.extend_access(&intermediate);
    }

    /// `Or<(..)>`: the filters of any one term (`updates`), the access of all of them.
    #[inline(never)]
    pub(crate) fn or_of(&mut self, updates: &[&dyn Fn(&mut FilteredAccess)]) {
        let mut new_access = FilteredAccess::matches_nothing();
        for update in updates {
            let mut intermediate = self.clone();
            update(&mut intermediate);
            new_access.append_or(&intermediate);
            new_access.extend_access(&intermediate);
        }
        new_access.required = mem::take(&mut self.required);
        *self = new_access;
    }

    /// `AnyOf<(..)>`: the filters of any one term, the access of each as an `Option`.
    #[inline(never)]
    pub(crate) fn any_of(&mut self, updates: &[&dyn Fn(&mut FilteredAccess)]) {
        let mut new_access = FilteredAccess::matches_nothing();
        for update in updates {
            let mut intermediate = self.clone();
            update(&mut intermediate);
            new_access.append_or(&intermediate);
        }
        self.filter_sets = new_access.filter_sets;
        for update in updates {
            self.extend_optional(*update);
        }
    }

    pub fn is_compatible(&self, other: &FilteredAccess) -> bool {
        if self.access.is_compatible(&other.access) {
            return true;
        }

        self.filter_sets.iter().all(|filter| {
            other
                .filter_sets
                .iter()
                .all(|other_filter| filter.is_ruled_out_by(other_filter))
        })
    }

    pub fn get_conflicts(&self, other: &FilteredAccess) -> AccessConflicts {
        if !self.is_compatible(other) {
            return self.access.get_conflicts(&other.access);
        }
        AccessConflicts::empty()
    }

    pub fn extend(&mut self, other: &FilteredAccess) {
        self.access.extend(&other.access);
        self.required.union_with(&other.required);

        if other.filter_sets.len() == 1 {
            for filter in &mut self.filter_sets {
                filter.with.union_with(&other.filter_sets[0].with);
                filter.without.union_with(&other.filter_sets[0].without);
            }
            return;
        }

        let mut new_filters = Vec::with_capacity(self.filter_sets.len() * other.filter_sets.len());
        for filter in &self.filter_sets {
            for other_filter in &other.filter_sets {
                let mut new_filter = filter.clone();
                new_filter.with.union_with(&other_filter.with);
                new_filter.without.union_with(&other_filter.without);
                new_filters.push(new_filter);
            }
        }
        self.filter_sets = new_filters;
    }

    pub fn write_all(&mut self) {
        self.access.write_all();
    }

    pub fn contains(&self, index: ComponentId) -> bool {
        self.access().has_archetypal(index)
            || self
                .filter_sets
                .iter()
                .any(|f| f.with.contains(index) || f.without.contains(index))
    }
}

/// A clause in disjunctive normal form that filters entities by their components.
#[derive(Eq, PartialEq, Default)]
pub struct AccessFilters {
    pub(crate) with: ComponentIdSet,
    pub(crate) without: ComponentIdSet,
}

impl Clone for AccessFilters {
    fn clone(&self) -> Self {
        Self {
            with: self.with.clone(),
            without: self.without.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.with.clone_from(&source.with);
        self.without.clone_from(&source.without);
    }
}

impl AccessFilters {
    fn is_ruled_out_by(&self, other: &Self) -> bool {
        !self.with.is_disjoint(&other.without) || !self.without.is_disjoint(&other.with)
    }
}

/// A collection of [`FilteredAccess`] instances: the combined access of all of them, plus each individual one.
#[derive(PartialEq, Eq, Default)]
pub struct FilteredAccessSet {
    combined_access: Access,
    filtered_accesses: Vec<FilteredAccess>,
}

impl Clone for FilteredAccessSet {
    fn clone(&self) -> Self {
        Self {
            combined_access: self.combined_access.clone(),
            filtered_accesses: self.filtered_accesses.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.combined_access.clone_from(&source.combined_access);
        self.filtered_accesses.clone_from(&source.filtered_accesses);
    }
}

impl FilteredAccessSet {
    pub const fn new() -> Self {
        Self {
            combined_access: Access::new(),
            filtered_accesses: Vec::new(),
        }
    }

    pub fn get_conflicts_single(&self, filtered_access: &FilteredAccess) -> AccessConflicts {
        let mut conflicts = AccessConflicts::empty();
        if !self.combined_access.is_compatible(filtered_access.access()) {
            for filtered in &self.filtered_accesses {
                conflicts.add(&filtered.get_conflicts(filtered_access));
            }
        }
        conflicts
    }

    pub fn add(&mut self, filtered_access: FilteredAccess) {
        self.combined_access.extend(&filtered_access.access);
        self.filtered_accesses.push(filtered_access);
    }

    pub fn extend(&mut self, filtered_access_set: FilteredAccessSet) {
        self.combined_access
            .extend(&filtered_access_set.combined_access);
        self.filtered_accesses
            .extend(filtered_access_set.filtered_accesses);
    }

    pub fn write_all(&mut self) {
        let mut filter = FilteredAccess::matches_everything();
        filter.write_all();
        self.add(filter);
    }

    pub fn clear(&mut self) {
        self.combined_access.clear();
        self.filtered_accesses.clear();
    }
}

/// A set of [`ComponentId`]s.
#[derive(Default, PartialEq, Eq, Clone)]
#[repr(transparent)]
pub struct ComponentIdSet(BitSet);

impl ComponentIdSet {
    #[inline]
    pub const fn new() -> Self {
        Self(BitSet::new())
    }

    #[inline]
    pub fn insert(&mut self, index: ComponentId) {
        self.0.insert(index.index());
    }

    #[inline]
    pub fn remove(&mut self, index: ComponentId) {
        self.0.remove(index.index());
    }

    #[inline]
    pub fn contains(&self, index: ComponentId) -> bool {
        self.0.contains(index.index())
    }

    #[inline]
    pub fn is_disjoint(&self, other: &ComponentIdSet) -> bool {
        self.0.is_disjoint(&other.0)
    }

    #[inline]
    pub fn is_subset(&self, other: &ComponentIdSet) -> bool {
        self.0.is_subset(&other.0)
    }

    #[inline]
    pub fn is_clear(&self) -> bool {
        self.0.is_clear()
    }

    #[inline]
    pub fn iter(&self) -> ComponentIdIter<Ones<'_>> {
        ComponentIdIter(self.0.ones())
    }

    #[inline]
    pub fn union_with(&mut self, other: &ComponentIdSet) {
        self.0.union_with(&other.0);
    }

    #[inline]
    pub fn intersect_with(&mut self, other: &ComponentIdSet) {
        self.0.intersect_with(&other.0);
    }

    #[inline]
    pub fn difference_with(&mut self, other: &ComponentIdSet) {
        self.0.difference_with(&other.0);
    }

    /// `self = other \ self`.
    #[inline]
    pub fn difference_from(&mut self, other: &ComponentIdSet) {
        self.0.difference_from(&other.0);
    }
}

impl<'a> IntoIterator for &'a ComponentIdSet {
    type Item = ComponentId;

    type IntoIter = ComponentIdIter<Ones<'a>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl FromIterator<ComponentId> for ComponentIdSet {
    #[inline]
    fn from_iter<T: IntoIterator<Item = ComponentId>>(iter: T) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}

impl Extend<ComponentId> for ComponentIdSet {
    #[inline]
    fn extend<T: IntoIterator<Item = ComponentId>>(&mut self, iter: T) {
        for id in iter {
            self.0.insert(id.index());
        }
    }
}

/// An iterator of [`ComponentId`]s in ascending order.
#[repr(transparent)]
pub struct ComponentIdIter<I>(I);

impl<I: Iterator<Item = usize>> Iterator for ComponentIdIter<I> {
    type Item = ComponentId;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(ComponentId::new)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<I: FusedIterator<Item = usize>> FusedIterator for ComponentIdIter<I> {}
