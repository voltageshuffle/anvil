//! Query filters: archetypal [`With`] / [`Without`], per-row [`Added`] / [`Changed`], and their combinations
//! (a tuple requires every element, [`Or`] any).
//!
//! Besides the per-row [`QueryFilter::filter_fetch`], each filter answers [`QueryFilter::may_match`] once per
//! table (dense iteration) or archetype, and iteration skips the whole storage when it is `false`.
//! [`Added`] / [`Changed`] over a component with [`Component::HAS_SUMMARY_TICK`] answer it from the column's
//! summary tick (see [`change_detection`](crate::change_detection)): when no row of the column was added or
//! changed after the system's `last_run`, the table is skipped in O(1) instead of comparing every row's tick;
//! over any other component they never skip, and one such element keeps an [`Or`] from skipping. A sparse-set
//! component's summary covers every entity holding it, so it decides for all archetypes at once. A tuple
//! skips when any element skips, an [`Or`] only when every element that applies to the storage skips.
//! [`Query::get`](crate::system::Query::get) keeps the per-row check alone (one row, already O(1)).

use crate::{
    archetype::Archetype,
    change_detection::{AtomicTick, Tick},
    component::{Component, ComponentId, StorageType},
    entity::Entity,
    query::{DebugCheckedUnwrap, FilteredAccess, StorageSwitch, WorldQuery},
    storage::{ComponentSparseSet, Table, TableRow},
    world::{World, unsafe_world_cell::UnsafeWorldCell},
};
use anvil_ptr::{ThinSlicePtr, UnsafeCellDeref};
use anvil_utils::prelude::DebugName;
use core::{cell::UnsafeCell, marker::PhantomData};
use variadics_please::all_tuples;

/// Types that filter the results of a [`Query`](crate::system::Query): [`With`], [`Without`], [`Added`], [`Changed`],
/// # Safety
///
/// The [`WorldQuery`] implementation must not take any mutable access.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid `Query` filter",
    label = "invalid `Query` filter",
    note = "a `QueryFilter` typically uses a combination of `With<T>` and `Without<T>` statements"
)]
pub unsafe trait QueryFilter: WorldQuery {
    const IS_ARCHETYPAL: bool;

    /// Returns true if the entity should be included in the query results, after the matched tables and
    /// # Safety
    ///
    /// Must be called after [`WorldQuery::set_table`] / [`WorldQuery::set_archetype`], with an `entity` and
    /// `table_row` in the current table and archetype.
    unsafe fn filter_fetch(
        state: &Self::State,
        fetch: &mut Self::Fetch<'_>,
        entity: Entity,
        table_row: TableRow,
    ) -> bool;

    /// After [`WorldQuery::set_table`] / [`WorldQuery::set_archetype`]: `false` proves no row of that storage
    /// passes [`filter_fetch`](Self::filter_fetch), so iteration skips it whole; `true` promises nothing.
    /// O(1), from what `init_fetch` / `set_table` / `set_archetype` stored.
    fn may_match(fetch: &Self::Fetch<'_>) -> bool;
}

/// Selects entities with a component `T`.
pub struct With<T>(PhantomData<T>);

// SAFETY: `update_component_access` does not add any accesses. This is sound because [`QueryFilter::filter_fetch`] does not access any components. `update_component_access` adds a `With` filter for `T`. This is sound because `matches_component_set` returns whether the set contains the component.
unsafe impl<T: Component> WorldQuery for With<T> {
    type Fetch<'w> = ();
    type State = ComponentId;

    #[inline]
    unsafe fn init_fetch(
        _world: UnsafeWorldCell,
        _state: &ComponentId,
        _last_run: Tick,
        _this_run: Tick,
    ) {
    }

    const IS_DENSE: bool = {
        match T::STORAGE_TYPE {
            StorageType::Table => true,
            StorageType::SparseSet => false,
        }
    };

    #[inline]
    unsafe fn set_archetype(
        _fetch: &mut (),
        _state: &ComponentId,
        _archetype: &Archetype,
        _table: &Table,
    ) {
    }

    #[inline]
    unsafe fn set_table(_fetch: &mut (), _state: &ComponentId, _table: &Table) {}

    #[inline]
    fn update_component_access(&id: &ComponentId, access: &mut FilteredAccess) {
        access.and_with(id);
    }

    fn init_state(world: &mut World) -> ComponentId {
        world.register_component::<T>()
    }

    fn matches_component_set(
        &id: &ComponentId,
        set_contains_id: &impl Fn(ComponentId) -> bool,
    ) -> bool {
        set_contains_id(id)
    }
}

// SAFETY: WorldQuery impl performs no access at all
unsafe impl<T: Component> QueryFilter for With<T> {
    const IS_ARCHETYPAL: bool = true;

    #[inline(always)]
    unsafe fn filter_fetch(
        _state: &Self::State,
        _fetch: &mut Self::Fetch<'_>,
        _entity: Entity,
        _table_row: TableRow,
    ) -> bool {
        true
    }

    #[inline(always)]
    fn may_match(_fetch: &Self::Fetch<'_>) -> bool {
        true
    }
}

/// Selects entities without a component `T`.
pub struct Without<T>(PhantomData<T>);

// SAFETY: `update_component_access` does not add any accesses. This is sound because [`QueryFilter::filter_fetch`] does not access any components. `update_component_access` adds a `Without` filter for `T`. This is sound because `matches_component_set` returns whether the set does not contain the component.
unsafe impl<T: Component> WorldQuery for Without<T> {
    type Fetch<'w> = ();
    type State = ComponentId;

    #[inline]
    unsafe fn init_fetch(
        _world: UnsafeWorldCell,
        _state: &ComponentId,
        _last_run: Tick,
        _this_run: Tick,
    ) {
    }

    const IS_DENSE: bool = {
        match T::STORAGE_TYPE {
            StorageType::Table => true,
            StorageType::SparseSet => false,
        }
    };

    #[inline]
    unsafe fn set_archetype(
        _fetch: &mut (),
        _state: &ComponentId,
        _archetype: &Archetype,
        _table: &Table,
    ) {
    }

    #[inline]
    unsafe fn set_table(_fetch: &mut (), _state: &Self::State, _table: &Table) {}

    #[inline]
    fn update_component_access(&id: &ComponentId, access: &mut FilteredAccess) {
        access.and_without(id);
    }

    fn init_state(world: &mut World) -> ComponentId {
        world.register_component::<T>()
    }

    fn matches_component_set(
        &id: &ComponentId,
        set_contains_id: &impl Fn(ComponentId) -> bool,
    ) -> bool {
        !set_contains_id(id)
    }
}

// SAFETY: WorldQuery impl performs no access at all
unsafe impl<T: Component> QueryFilter for Without<T> {
    const IS_ARCHETYPAL: bool = true;

    #[inline(always)]
    unsafe fn filter_fetch(
        _state: &Self::State,
        _fetch: &mut Self::Fetch<'_>,
        _entity: Entity,
        _table_row: TableRow,
    ) -> bool {
        true
    }

    #[inline(always)]
    fn may_match(_fetch: &Self::Fetch<'_>) -> bool {
        true
    }
}

/// Matches if any of the given filters apply (a tuple of filters requires all of them).
pub struct Or<T>(PhantomData<T>);

#[doc(hidden)]
pub struct OrFetch<'w, T: WorldQuery> {
    fetch: T::Fetch<'w>,
    matches: bool,
}

impl<T: WorldQuery> Clone for OrFetch<'_, T> {
    fn clone(&self) -> Self {
        Self {
            fetch: self.fetch.clone(),
            matches: self.matches,
        }
    }
}

macro_rules! impl_or_query_filter {
    ($(#[$meta:meta])* $(($filter: ident, $state: ident)),*) => {
        $(#[$meta])*
        #[allow(
            non_snake_case,
            reason = "The names of some variables are provided by the macro's caller, not by us."
        )]
        #[allow(
            unused_variables,
            reason = "Zero-length tuples won't use any of the parameters."
        )]
        #[allow(
            clippy::unused_unit,
            reason = "Zero-length tuples will generate some function bodies equivalent to `()`; however, this macro is meant for all applicable tuples, and as such it makes no sense to rewrite it just for that case."
        )]
        // SAFETY: [`QueryFilter::filter_fetch`] accesses are a subset of the subqueries' accesses This is sound because `update_component_access` adds accesses according to the implementations of all the subqueries. `update_component_access` replace the filters with a disjunction where every element is a conjunction of the previous filters and the filters of one of the subqueries. This is sound because `matches_component_set` returns a disjunction of the results of the subqueries' implementations.
        unsafe impl<$($filter: QueryFilter),*> WorldQuery for Or<($($filter,)*)> {
            type Fetch<'w> = ($(OrFetch<'w, $filter>,)*);
            type State = ($($filter::State,)*);

            const IS_DENSE: bool = true $(&& $filter::IS_DENSE)*;

            #[inline]
            unsafe fn init_fetch<'w, 's>(world: UnsafeWorldCell<'w>, state: &'s Self::State, last_run: Tick, this_run: Tick) -> Self::Fetch<'w> {
                let ($($filter,)*) = state;
                ($(OrFetch {
                    // SAFETY: The invariants are upheld by the caller.
                    fetch: unsafe { $filter::init_fetch(world, $filter, last_run, this_run) },
                    matches: false,
                },)*)
            }

            #[inline]
            unsafe fn set_table<'w, 's>(fetch: &mut Self::Fetch<'w>, state: &'s Self::State, table: &'w Table) {
                if Self::IS_ARCHETYPAL {
                    return;
                }
                let ($($filter,)*) = fetch;
                let ($($state,)*) = state;
                $(
                    $filter.matches = $filter::matches_component_set($state, &|id| table.has_column(id));
                    if $filter.matches {
                        // SAFETY: The invariants are upheld by the caller.
                        unsafe { $filter::set_table(&mut $filter.fetch, $state, table); }
                    }
                )*
            }

            #[inline]
            unsafe fn set_archetype<'w, 's>(
                fetch: &mut Self::Fetch<'w>,
                state: &'s Self::State,
                archetype: &'w Archetype,
                table: &'w Table
            ) {
                if Self::IS_ARCHETYPAL {
                    return;
                }
                let ($($filter,)*) = fetch;
                let ($($state,)*) = &state;
                $(
                    $filter.matches = $filter::matches_component_set($state, &|id| archetype.contains(id));
                    if $filter.matches {
                        // SAFETY: The invariants are upheld by the caller.
                       unsafe { $filter::set_archetype(&mut $filter.fetch, $state, archetype, table); }
                    }
                )*
            }

            fn update_component_access(state: &Self::State, access: &mut FilteredAccess) {
                let ($($filter,)*) = state;

                let mut new_access = FilteredAccess::matches_nothing();

                $(
                    let mut intermediate = access.clone();
                    $filter::update_component_access($filter, &mut intermediate);
                    new_access.append_or(&intermediate);
                    new_access.extend_access(&intermediate);
                )*

                new_access.required = core::mem::take(&mut access.required);

                *access = new_access;
            }

            fn init_state(world: &mut World) -> Self::State {
                ($($filter::init_state(world),)*)
            }

            fn matches_component_set(state: &Self::State, set_contains_id: &impl Fn(ComponentId) -> bool) -> bool {
                let ($($filter,)*) = state;
                false $(|| $filter::matches_component_set($filter, set_contains_id))*
            }

        }

        #[allow(
            non_snake_case,
            reason = "The names of some variables are provided by the macro's caller, not by us."
        )]
        #[allow(
            unused_variables,
            reason = "Zero-length tuples won't use any of the parameters."
        )]
        $(#[$meta])*
        // SAFETY: This only performs access that subqueries perform, and they impl `QueryFilter` and so perform no mutable access.
        unsafe impl<$($filter: QueryFilter),*> QueryFilter for Or<($($filter,)*)> {
            const IS_ARCHETYPAL: bool = true $(&& $filter::IS_ARCHETYPAL)*;

            #[inline(always)]
            unsafe fn filter_fetch(
                state: &Self::State,
                fetch: &mut Self::Fetch<'_>,
                entity: Entity,
                table_row: TableRow
            ) -> bool {
                let ($($state,)*) = state;
                let ($($filter,)*) = fetch;
                (Self::IS_ARCHETYPAL
                    // SAFETY: The invariants are upheld by the caller.
                    $(|| ($filter.matches && unsafe { $filter::filter_fetch($state, &mut $filter.fetch, entity, table_row) }))*
                    || !(false $(|| $filter.matches)*))
            }

            // Mirrors `filter_fetch`: an element that does not apply to the storage (`matches` false, its fetch
            // not set for it) neither admits rows nor blocks the skip.
            #[inline(always)]
            fn may_match(fetch: &Self::Fetch<'_>) -> bool {
                let ($($filter,)*) = fetch;
                Self::IS_ARCHETYPAL
                    $(|| ($filter.matches && $filter::may_match(&$filter.fetch)))*
                    || !(false $(|| $filter.matches)*)
            }
        }
    };
}

macro_rules! impl_tuple_query_filter {
    ($(#[$meta:meta])* $(($name: ident, $state: ident)),*) => {
        #[allow(
            non_snake_case,
            reason = "The names of some variables are provided by the macro's caller, not by us."
        )]
        #[allow(
            unused_variables,
            reason = "Zero-length tuples won't use any of the parameters."
        )]
        $(#[$meta])*
        // SAFETY: This only performs access that subqueries perform, and they impl `QueryFilter` and so perform no mutable access.
        unsafe impl<$($name: QueryFilter),*> QueryFilter for ($($name,)*) {
            const IS_ARCHETYPAL: bool = true $(&& $name::IS_ARCHETYPAL)*;

            #[inline(always)]
            unsafe fn filter_fetch(
                state: &Self::State,
                fetch: &mut Self::Fetch<'_>,
                entity: Entity,
                table_row: TableRow
            ) -> bool {
                let ($($state,)*) = state;
                let ($($name,)*) = fetch;
                // SAFETY: The invariants are upheld by the caller.
                true $(&& unsafe { $name::filter_fetch($state, $name, entity, table_row) })*
            }

            #[inline(always)]
            fn may_match(fetch: &Self::Fetch<'_>) -> bool {
                let ($($name,)*) = fetch;
                true $(&& $name::may_match($name))*
            }
        }
    };
}

all_tuples!(impl_tuple_query_filter, 0, 15, F, S);
all_tuples!(impl_or_query_filter, 0, 15, F, S);

/// Whether a column or sparse set of `T` whose summary tick is `summary` may hold a row added / changed in
/// `last_run..this_run`. With [`Component::HAS_SUMMARY_TICK`] the summary bounds both ticks of every row from
/// above (a row's added tick is never newer than its changed tick), so one summary serves [`Added`] and
/// [`Changed`]; without it the summary bounds nothing and every storage may match.
#[inline(always)]
fn summary_may_match<T: Component>(summary: &AtomicTick, last_run: Tick, this_run: Tick) -> bool {
    !T::HAS_SUMMARY_TICK || summary.get().is_newer_than(last_run, this_run)
}

/// The sparse set of a sparse-set component `T` (`None` for table components and for components no entity
/// ever held), and whether its summary admits a match.
///
/// # Safety
/// `id` must be `T`'s id in `world`, which may read `T`.
#[inline(always)]
unsafe fn sparse_set_and_may_match<'w, T: Component>(
    world: UnsafeWorldCell<'w>,
    id: ComponentId,
    last_run: Tick,
    this_run: Tick,
) -> (Option<&'w ComponentSparseSet>, bool) {
    match T::STORAGE_TYPE {
        StorageType::Table => (None, true),
        StorageType::SparseSet => {
            // SAFETY: The underlying type associated with `component_id` is `T`.
            let set = unsafe { world.storages().sparse_sets.get(id) };
            let may_match = set
                .is_none_or(|s| summary_may_match::<T>(s.get_summary_tick(), last_run, this_run));
            (set, may_match)
        }
    }
}

pub struct Added<T>(PhantomData<T>);

#[doc(hidden)]
pub struct AddedFetch<'w, T: Component> {
    ticks: StorageSwitch<
        T,
        Option<ThinSlicePtr<'w, UnsafeCell<Tick>>>,
        Option<&'w ComponentSparseSet>,
    >,
    /// The current table's (sparse set's) summary admits a row added in `last_run..this_run`.
    may_match: bool,
    last_run: Tick,
    this_run: Tick,
}

impl<T: Component> Clone for AddedFetch<'_, T> {
    fn clone(&self) -> Self {
        Self {
            ticks: self.ticks,
            may_match: self.may_match,
            last_run: self.last_run,
            this_run: self.this_run,
        }
    }
}

// SAFETY: [`QueryFilter::filter_fetch`] accesses a single component in a readonly way. This is sound because `update_component_access` adds read access for that component and panics when appropriate. `update_component_access` adds a `With` filter for a component. This is sound because `matches_component_set` returns whether the set contains that component.
unsafe impl<T: Component> WorldQuery for Added<T> {
    type Fetch<'w> = AddedFetch<'w, T>;
    type State = ComponentId;

    #[inline]
    unsafe fn init_fetch<'w, 's>(
        world: UnsafeWorldCell<'w>,
        &id: &'s ComponentId,
        last_run: Tick,
        this_run: Tick,
    ) -> Self::Fetch<'w> {
        // SAFETY: The caller ensures `id` is `T`'s and `world` may read it.
        let (sparse_set, may_match) =
            unsafe { sparse_set_and_may_match::<T>(world, id, last_run, this_run) };
        Self::Fetch::<'w> {
            ticks: StorageSwitch::new(|| None, || sparse_set),
            may_match,
            last_run,
            this_run,
        }
    }

    const IS_DENSE: bool = {
        match T::STORAGE_TYPE {
            StorageType::Table => true,
            StorageType::SparseSet => false,
        }
    };

    #[inline]
    unsafe fn set_archetype<'w, 's>(
        fetch: &mut Self::Fetch<'w>,
        component_id: &'s ComponentId,
        _archetype: &'w Archetype,
        table: &'w Table,
    ) {
        if Self::IS_DENSE {
            // SAFETY: `set_archetype`'s safety rules are a super set of the `set_table`'s ones.
            unsafe {
                Self::set_table(fetch, component_id, table);
            }
        }
    }

    #[inline]
    unsafe fn set_table<'w, 's>(
        fetch: &mut Self::Fetch<'w>,
        &component_id: &'s ComponentId,
        table: &'w Table,
    ) {
        let column = table.get_column(component_id).debug_checked_unwrap();
        fetch.may_match =
            summary_may_match::<T>(column.get_summary_tick(), fetch.last_run, fetch.this_run);
        // SAFETY: The table's entity count is the column's length.
        let table_ticks =
            Some(unsafe { column.get_added_ticks_slice(table.entity_count() as usize) }.into());
        // SAFETY: set_table is only called when T::STORAGE_TYPE = StorageType::Table
        unsafe { fetch.ticks.set_table(table_ticks) };
    }

    #[inline]
    fn update_component_access(&id: &ComponentId, access: &mut FilteredAccess) {
        if access.access().has_write(id) {
            panic!(
                "Added<{}> conflicts with a previous access in this query. Shared access cannot coincide with exclusive access.",
                DebugName::type_name::<T>()
            );
        }
        access.add_read(id);
    }

    fn init_state(world: &mut World) -> ComponentId {
        world.register_component::<T>()
    }

    fn matches_component_set(
        &id: &ComponentId,
        set_contains_id: &impl Fn(ComponentId) -> bool,
    ) -> bool {
        set_contains_id(id)
    }
}

// SAFETY: WorldQuery impl performs only read access on ticks
unsafe impl<T: Component> QueryFilter for Added<T> {
    const IS_ARCHETYPAL: bool = false;
    #[inline(always)]
    unsafe fn filter_fetch(
        _state: &Self::State,
        fetch: &mut Self::Fetch<'_>,
        entity: Entity,
        table_row: TableRow,
    ) -> bool {
        // SAFETY: The invariants are upheld by the caller.
        fetch.ticks.extract(
            |table| {
                // SAFETY: set_table was previously called
                let table = unsafe { table.debug_checked_unwrap() };
                // SAFETY: The caller ensures `table_row` is in range.
                let tick = unsafe { table.get_unchecked(table_row.index()) };

                tick.deref().is_newer_than(fetch.last_run, fetch.this_run)
            },
            |sparse_set| {
                // SAFETY: The caller ensures `entity` is in range.
                let tick = unsafe {
                    sparse_set
                        .debug_checked_unwrap()
                        .get_added_tick(entity)
                        .debug_checked_unwrap()
                };

                tick.deref().is_newer_than(fetch.last_run, fetch.this_run)
            },
        )
    }

    #[inline(always)]
    fn may_match(fetch: &Self::Fetch<'_>) -> bool {
        fetch.may_match
    }
}

pub struct Changed<T>(PhantomData<T>);

#[doc(hidden)]
pub struct ChangedFetch<'w, T: Component> {
    ticks: StorageSwitch<
        T,
        Option<ThinSlicePtr<'w, UnsafeCell<Tick>>>,
        Option<&'w ComponentSparseSet>,
    >,
    /// The current table's (sparse set's) summary admits a row changed in `last_run..this_run`.
    may_match: bool,
    last_run: Tick,
    this_run: Tick,
}

impl<T: Component> Clone for ChangedFetch<'_, T> {
    fn clone(&self) -> Self {
        Self {
            ticks: self.ticks,
            may_match: self.may_match,
            last_run: self.last_run,
            this_run: self.this_run,
        }
    }
}

// SAFETY: `fetch` accesses a single component in a readonly way. This is sound because `update_component_access` add read access for that component and panics when appropriate. `update_component_access` adds a `With` filter for a component. This is sound because `matches_component_set` returns whether the set contains that component.
unsafe impl<T: Component> WorldQuery for Changed<T> {
    type Fetch<'w> = ChangedFetch<'w, T>;
    type State = ComponentId;

    #[inline]
    unsafe fn init_fetch<'w, 's>(
        world: UnsafeWorldCell<'w>,
        &id: &'s ComponentId,
        last_run: Tick,
        this_run: Tick,
    ) -> Self::Fetch<'w> {
        // SAFETY: The caller ensures `id` is `T`'s and `world` may read it.
        let (sparse_set, may_match) =
            unsafe { sparse_set_and_may_match::<T>(world, id, last_run, this_run) };
        Self::Fetch::<'w> {
            ticks: StorageSwitch::new(|| None, || sparse_set),
            may_match,
            last_run,
            this_run,
        }
    }

    const IS_DENSE: bool = {
        match T::STORAGE_TYPE {
            StorageType::Table => true,
            StorageType::SparseSet => false,
        }
    };

    #[inline]
    unsafe fn set_archetype<'w, 's>(
        fetch: &mut Self::Fetch<'w>,
        component_id: &'s ComponentId,
        _archetype: &'w Archetype,
        table: &'w Table,
    ) {
        if Self::IS_DENSE {
            // SAFETY: `set_archetype`'s safety rules are a super set of the `set_table`'s ones.
            unsafe {
                Self::set_table(fetch, component_id, table);
            }
        }
    }

    #[inline]
    unsafe fn set_table<'w, 's>(
        fetch: &mut Self::Fetch<'w>,
        &component_id: &'s ComponentId,
        table: &'w Table,
    ) {
        let column = table.get_column(component_id).debug_checked_unwrap();
        fetch.may_match =
            summary_may_match::<T>(column.get_summary_tick(), fetch.last_run, fetch.this_run);
        // SAFETY: The table's entity count is the column's length.
        let table_ticks =
            Some(unsafe { column.get_changed_ticks_slice(table.entity_count() as usize) }.into());
        // SAFETY: set_table is only called when T::STORAGE_TYPE = StorageType::Table
        unsafe { fetch.ticks.set_table(table_ticks) };
    }

    #[inline]
    fn update_component_access(&id: &ComponentId, access: &mut FilteredAccess) {
        if access.access().has_write(id) {
            panic!(
                "Changed<{}> conflicts with a previous access in this query. Shared access cannot coincide with exclusive access.",
                DebugName::type_name::<T>()
            );
        }
        access.add_read(id);
    }

    fn init_state(world: &mut World) -> ComponentId {
        world.register_component::<T>()
    }

    fn matches_component_set(
        &id: &ComponentId,
        set_contains_id: &impl Fn(ComponentId) -> bool,
    ) -> bool {
        set_contains_id(id)
    }
}

// SAFETY: WorldQuery impl performs only read access on ticks
unsafe impl<T: Component> QueryFilter for Changed<T> {
    const IS_ARCHETYPAL: bool = false;

    #[inline(always)]
    unsafe fn filter_fetch(
        _state: &Self::State,
        fetch: &mut Self::Fetch<'_>,
        entity: Entity,
        table_row: TableRow,
    ) -> bool {
        // SAFETY: The invariants are upheld by the caller.
        fetch.ticks.extract(
            |table| {
                // SAFETY: set_table was previously called
                let table = unsafe { table.debug_checked_unwrap() };
                // SAFETY: The caller ensures `table_row` is in range.
                let tick = unsafe { table.get_unchecked(table_row.index()) };

                tick.deref().is_newer_than(fetch.last_run, fetch.this_run)
            },
            |sparse_set| {
                // SAFETY: The caller ensures `entity` is in range.
                let tick = unsafe {
                    sparse_set
                        .debug_checked_unwrap()
                        .get_changed_tick(entity)
                        .debug_checked_unwrap()
                };

                tick.deref().is_newer_than(fetch.last_run, fetch.this_run)
            },
        )
    }

    #[inline(always)]
    fn may_match(fetch: &Self::Fetch<'_>) -> bool {
        fetch.may_match
    }
}

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid `Query` filter based on archetype information",
    label = "invalid `Query` filter",
    note = "an `ArchetypeFilter` typically uses a combination of `With<T>` and `Without<T>` statements"
)]
pub trait ArchetypeFilter: QueryFilter {}

impl<T: Component> ArchetypeFilter for With<T> {}

impl<T: Component> ArchetypeFilter for Without<T> {}

macro_rules! impl_archetype_filter_tuple {
    ($(#[$meta:meta])* $($filter: ident),*) => {
        $(#[$meta])*
        impl<$($filter: ArchetypeFilter),*> ArchetypeFilter for ($($filter,)*) {}
    };
}

macro_rules! impl_archetype_or_filter_tuple {
    ($(#[$meta:meta])* $($filter: ident),*) => {
        $(#[$meta])*
        impl<$($filter: ArchetypeFilter),*> ArchetypeFilter for Or<($($filter,)*)> {}
    };
}

all_tuples!(impl_archetype_filter_tuple, 0, 15, F);

all_tuples!(impl_archetype_or_filter_tuple, 0, 15, F);
