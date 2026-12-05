use crate::{
    archetype::Archetype,
    change_detection::Tick,
    component::ComponentId,
    query::FilteredAccess,
    storage::Table,
    world::{World, unsafe_world_cell::UnsafeWorldCell},
};
use variadics_please::all_tuples;

/// Types that can be used as parameters in a [`Query`](crate::system::Query); implement either [`QueryData`](crate::query::QueryData)
/// or [`QueryFilter`](crate::query::QueryFilter) too.
///
/// # Safety
///
/// - `update_component_access` must add write access for each component mutably accessed by `fetch`, and read access
///   for each one read by `fetch` / `filter_fetch`, and panic if that conflicts with access already in the set
///   (including `fetch` mutably accessing the same component twice).
/// - It may only add a `Without` / `With` filter for a component if `matches_component_set` is always `false` when the
///   set contains / lacks that component.
/// - For a disjunction (such as `Or`), `matches_component_set` must be the disjunction of the elements', and
///   `update_component_access` must replace the filters with a disjunction where each element is the conjunction of the
///   element's filter and the previous `access`.
/// - `add_read` and `add_write` also add a `With` filter; `extend_access` does not change the filters.
pub unsafe trait WorldQuery {
    /// Per archetype/table state used to compute the item for each entity.
    type Fetch<'w>: Clone;

    /// State used to construct a [`Self::Fetch`](WorldQuery::Fetch); cached inside [`QueryState`](crate::query::QueryState).
    type State: Send + Sync + Sized;

    /// Creates a [`Self::Fetch`](WorldQuery::Fetch) from the [`World`] and the cached state.
    ///
    /// # Safety
    ///
    /// - `state` must have been initialized (via [`WorldQuery::init_state`]) using the same `world`.
    /// - `world` must have the right to access whatever [`WorldQuery::update_component_access`] registers.
    unsafe fn init_fetch<'w, 's>(
        world: UnsafeWorldCell<'w>,
        state: &'s Self::State,
        last_run: Tick,
        this_run: Tick,
    ) -> Self::Fetch<'w>;

    /// True if (and only if) every table of every matched archetype contains all matched components; then
    /// [`WorldQuery::set_table`] is used to iterate, otherwise [`WorldQuery::set_archetype`].
    const IS_DENSE: bool;

    /// Adjusts the fetch for the next matched [`Archetype`].
    ///
    /// # Safety
    ///
    /// - `archetype` and `tables` must be from the same [`World`] that [`WorldQuery::init_state`] was called on.
    /// - `table` must correspond to `archetype`.
    /// - `state` must be the [`State`](Self::State) that `fetch` was initialized with.
    unsafe fn set_archetype<'w, 's>(
        fetch: &mut Self::Fetch<'w>,
        state: &'s Self::State,
        archetype: &'w Archetype,
        table: &'w Table,
    );

    /// Adjusts the fetch for the next matched [`Table`].
    ///
    /// # Safety
    ///
    /// - `table` must be from the same [`World`] that [`WorldQuery::init_state`] was called on.
    /// - `state` must be the [`State`](Self::State) that `fetch` was initialized with.
    unsafe fn set_table<'w, 's>(
        fetch: &mut Self::Fetch<'w>,
        state: &'s Self::State,
        table: &'w Table,
    );

    /// Adds the component accesses to the current entity to `access`, to check which queries are disjoint.
    fn update_component_access(state: &Self::State, access: &mut FilteredAccess);

    /// Creates the [`State`](WorldQuery::State).
    fn init_state(world: &mut World) -> Self::State;

    /// Returns `true` if this query matches a set of components; skips non-matching [`Archetype`]s.
    fn matches_component_set(
        state: &Self::State,
        set_contains_id: &impl Fn(ComponentId) -> bool,
    ) -> bool;
}

macro_rules! impl_tuple_world_query {
    ($(#[$meta:meta])* $(($name: ident, $state: ident)),*) => {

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
        $(#[$meta])*
        // SAFETY:
        // `fetch` accesses are the conjunction of the subqueries' accesses
        // This is sound because `update_component_access` adds accesses according to the implementations of all the subqueries.
        // `update_component_access` adds all `With` and `Without` filters from the subqueries.
        // This is sound because `matches_component_set` always returns `false` if any the subqueries' implementations return `false`.
        unsafe impl<$($name: WorldQuery),*> WorldQuery for ($($name,)*) {
            type Fetch<'w> = ($($name::Fetch<'w>,)*);
            type State = ($($name::State,)*);

            #[inline]
            unsafe fn init_fetch<'w, 's>(world: UnsafeWorldCell<'w>, state: &'s Self::State, last_run: Tick, this_run: Tick) -> Self::Fetch<'w> {
                let ($($name,)*) = state;
                // SAFETY: The invariants are upheld by the caller.
                ($(unsafe { $name::init_fetch(world, $name, last_run, this_run) },)*)
            }

            const IS_DENSE: bool = true $(&& $name::IS_DENSE)*;

            #[inline]
            unsafe fn set_archetype<'w, 's>(
                fetch: &mut Self::Fetch<'w>,
                state: &'s Self::State,
                archetype: &'w Archetype,
                table: &'w Table
            ) {
                let ($($name,)*) = fetch;
                let ($($state,)*) = state;
                // SAFETY: The invariants are upheld by the caller.
                $(unsafe { $name::set_archetype($name, $state, archetype, table); })*
            }

            #[inline]
            unsafe fn set_table<'w, 's>(fetch: &mut Self::Fetch<'w>, state: &'s Self::State, table: &'w Table) {
                let ($($name,)*) = fetch;
                let ($($state,)*) = state;
                // SAFETY: The invariants are upheld by the caller.
                $(unsafe { $name::set_table($name, $state, table); })*
            }

            fn update_component_access(state: &Self::State, access: &mut FilteredAccess) {
                let ($($name,)*) = state;
                $($name::update_component_access($name, access);)*
            }

            fn init_state(world: &mut World) -> Self::State {
                ($($name::init_state(world),)*)
            }

            fn matches_component_set(state: &Self::State, set_contains_id: &impl Fn(ComponentId) -> bool) -> bool {
                let ($($name,)*) = state;
                true $(&& $name::matches_component_set($name, set_contains_id))*
            }
        }
    };
}

all_tuples!(impl_tuple_world_query, 0, 15, F, S);
