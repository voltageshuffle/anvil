#![expect(
    unsafe_op_in_unsafe_fn,
    reason = "unsafe fn bodies are one unsafe region; SAFETY comments sit where an invariant is not obvious."
)]

pub use crate::change_detection::{NonSend, NonSendMut, Res, ResMut};
use crate::{
    change_detection::{ComponentTicksMut, ComponentTicksRef, Tick},
    component::{ComponentId, Mutable},
    entity::{Entities, EntityAllocator},
    query::{FilteredAccess, QueryData, QueryFilter, QueryState, ReadOnlyQueryData},
    resource::Resource,
    system::{Query, SystemAccess, SystemMeta},
    world::{DeferredWorld, FromWorld, World, unsafe_world_cell::UnsafeWorldCell},
};

use anvil_base::cell::SyncCell;
pub use anvil_ecs_macros::SystemParam;
use anvil_ptr::UnsafeCellDeref;
use anvil_utils::prelude::DebugName;
use core::{
    marker::PhantomData,
    ops::{Deref, DerefMut},
};

use variadics_please::{all_tuples, all_tuples_enumerated};

/// A parameter that can be used in a [`System`](super::System); derivable with [`derive@super::SystemParam`].
/// # Safety
///
/// The implementor must ensure the following is true.
/// - [`SystemParam::init_access`] correctly registers all [`World`] accesses used
///   by [`SystemParam::get_param`] with the provided [`system_meta`](SystemMeta).
/// - None of the world accesses may conflict with any prior accesses registered
///   on `system_meta`.
pub unsafe trait SystemParam: Sized {
    type State: Send + Sync + 'static;

    type Item<'world, 'state>: SystemParam<State = Self::State>;

    fn init_state(world: &mut World) -> Self::State;

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        world: &mut World,
    );

    #[inline]
    fn apply(_state: &mut Self::State, _system_meta: &SystemMeta, _world: &mut World) {}

    #[inline]
    fn queue(_state: &mut Self::State, _system_meta: &SystemMeta, _world: DeferredWorld) {}

    /// Creates the parameter to pass to the system function; a missing resource panics.
    /// # Safety
    ///
    /// - The passed [`UnsafeWorldCell`] must have access to any world data registered
    ///   in [`init_access`](SystemParam::init_access).
    /// - The passed [`UnsafeWorldCell`] must not be accessed in any way if no
    ///   access was registered in [`init_access`](SystemParam::init_access).
    /// - `world` must be the same [`World`] that was used to initialize [`state`](SystemParam::init_state).
    unsafe fn get_param<'world, 'state>(
        state: &'state mut Self::State,
        system_meta: &SystemMeta,
        world: UnsafeWorldCell<'world>,
        change_tick: Tick,
    ) -> Self::Item<'world, 'state>;
}

/// A [`SystemParam`] that only reads a given [`World`].
/// # Safety
/// This must only be implemented for [`SystemParam`] impls that exclusively read the World passed in to [`SystemParam::get_param`]
pub unsafe trait ReadOnlySystemParam: SystemParam {}

/// Shorthand way of accessing the associated type [`SystemParam::Item`] for a given [`SystemParam`].
pub type SystemParamItem<'w, 's, P> = <P as SystemParam>::Item<'w, 's>;

// SAFETY: QueryState is constrained to read-only fetches, so it only reads World.
unsafe impl<'w, 's, D: ReadOnlyQueryData + 'static, F: QueryFilter + 'static> ReadOnlySystemParam
    for Query<'w, 's, D, F>
{
}

// SAFETY: Relevant query ComponentId access is applied to SystemMeta. If
// this Query conflicts with any prior access, a panic will occur.
unsafe impl<D: QueryData + 'static, F: QueryFilter + 'static> SystemParam for Query<'_, '_, D, F> {
    type State = QueryState<D, F>;
    type Item<'w, 's> = Query<'w, 's, D, F>;

    fn init_state(world: &mut World) -> Self::State {
        // SAFETY: `SystemParam::init_access` calls `QueryState::init_access`.
        unsafe { QueryState::new_unchecked(world) }
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        world: &mut World,
    ) {
        let component_access_set = system_access.require_shared_access::<Self>(system_meta);
        state.init_access(Some(system_meta.name()), component_access_set, world.into());
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        // SAFETY: We have registered all of the query's world accesses.
        unsafe { state.query_unchecked_with_ticks(world, system_meta.last_run, change_tick) }
    }
}

// ANVIL-PATCH: `T: 'static` is the implied bound that lets `ParamSet<(Query<&A>, ...)>` appear in a fn signature: the
// anonymous lifetimes inside `T` are assumed `'static`, as they are when the system runs. rustc used to assume
// that on its own for a crate named `bevy_ecs` only (a rustc compatibility hack).
pub struct ParamSet<'w, 's, T: SystemParam + 'static> {
    param_states: &'s mut T::State,
    world: UnsafeWorldCell<'w>,
    system_meta: SystemMeta,
    change_tick: Tick,
}

macro_rules! impl_param_set {
    ($(($index: tt, $param: ident, $fn_name: ident)),*) => {
        // SAFETY: All parameters are constrained to ReadOnlySystemParam, so World is only read
        unsafe impl<'w, 's, $($param,)*> ReadOnlySystemParam for ParamSet<'w, 's, ($($param,)*)>
        where $($param: ReadOnlySystemParam,)*
        { }

        // SAFETY: Relevant parameter ComponentId access is applied to SystemMeta. If any ParamState conflicts
        // with any prior access, a panic will occur.
        unsafe impl<'_w, '_s, $($param: SystemParam,)*> SystemParam for ParamSet<'_w, '_s, ($($param,)*)>
        {
            type State = ($($param::State,)*);
            type Item<'w, 's> = ParamSet<'w, 's, ($($param,)*)>;

            #[allow(
                non_snake_case,
                reason = "Certain variable names are provided by the caller, not by us."
            )]
            fn init_state(world: &mut World) -> Self::State {
                // ANVIL-PATCH: init through the shared per-type copies.
                ($(init_state_outlined::<$param>(world),)*)
            }

            #[allow(
                non_snake_case,
                reason = "Certain variable names are provided by the caller, not by us."
            )]
            fn init_access(state: &Self::State, system_meta: &mut SystemMeta, system_access: &mut SystemAccess, world: &mut World) {
                let ($($param,)*) = state;
                $(
                    let system_access_clone = &mut system_access.clone();
                    // ANVIL-PATCH: init through the shared per-type copies.
                    init_access_outlined::<$param>($param, system_meta, system_access_clone, world);
                )*
                $(
                    let mut param_access = SystemAccess::default();
                    // ANVIL-PATCH: init through the shared per-type copies.
                    init_access_outlined::<$param>($param, system_meta, &mut param_access, world);
                    system_access.extend(param_access);
                )*
            }

            fn apply(state: &mut Self::State, system_meta: &SystemMeta, world: &mut World) {
                <($($param,)*) as SystemParam>::apply(state, system_meta, world);
            }

            fn queue(state: &mut Self::State, system_meta: &SystemMeta, mut world: DeferredWorld) {
                <($($param,)*) as SystemParam>::queue(state, system_meta, world.reborrow());
            }

            #[inline]
            unsafe fn get_param<'w, 's>(
                state: &'s mut Self::State,
                system_meta: &SystemMeta,
                world: UnsafeWorldCell<'w>,
                change_tick: Tick,
            ) -> Self::Item<'w, 's> {
                ParamSet {
                    param_states: state,
                    system_meta: system_meta.clone(),
                    world,
                    change_tick,
                }
            }
        }

        impl<'w, 's, $($param: SystemParam,)*> ParamSet<'w, 's, ($($param,)*)>
        {
            $(
                #[doc = stringify!($index)]
                pub fn $fn_name<'a>(&'a mut self) -> SystemParamItem<'a, 'a, $param> {
                    // SAFETY: systems run without conflicts with other systems.
                    unsafe {
                        $param::get_param(&mut self.param_states.$index, &self.system_meta, self.world, self.change_tick)
                    }
                }
            )*
        }
    }
}

all_tuples_enumerated!(impl_param_set, 1, 6, P, p);

/// What `Res` / `ResMut` cache: the resource's component id, for access checks, and its slot index in the
/// world's dense resource store, which the run-time fetch uses.
#[derive(Clone, Copy)]
pub struct ResourceState {
    component: ComponentId,
    index: u32,
}

fn init_resource_state<T: Resource>(world: &mut World) -> ResourceState {
    let (component, index) = world.register_resource::<T>();
    ResourceState { component, index }
}

// SAFETY: Res only reads a single World resource
unsafe impl<'a, T: Resource> ReadOnlySystemParam for Res<'a, T> {}

// SAFETY: Res ComponentId access is applied to SystemMeta. If this Res
// conflicts with any prior access, a panic will occur.
unsafe impl<'a, T: Resource> SystemParam for Res<'a, T> {
    type State = ResourceState;
    type Item<'w, 's> = Res<'w, T>;

    fn init_state(world: &mut World) -> Self::State {
        init_resource_state::<T>(world)
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        let mut filter = FilteredAccess::default();
        filter.add_read(state.component);

        if system_access.try_add(filter).is_err() {
            panic!(
                "error[B0002]: Res<{}> in system {} conflicts with a previous system parameter.",
                DebugName::type_name::<T>(),
                system_meta.name
            );
        }
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        match fetch_res(*state, system_meta, world, change_tick) {
            Some(res) => res,
            None => missing::<Self>(),
        }
    }
}

// SAFETY: Res ComponentId access is applied to SystemMeta. If this Res
// conflicts with any prior access, a panic will occur.
unsafe impl<'a, T: Resource<Mutability = Mutable>> SystemParam for ResMut<'a, T> {
    type State = ResourceState;
    type Item<'w, 's> = ResMut<'w, T>;

    fn init_state(world: &mut World) -> Self::State {
        init_resource_state::<T>(world)
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        let mut filter = FilteredAccess::default();
        filter.add_write(state.component);

        if system_access.try_add(filter).is_err() {
            panic!(
                "error[B0002]: ResMut<{}> in system {} conflicts with a previous system parameter.",
                DebugName::type_name::<T>(),
                system_meta.name
            );
        }
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        match fetch_res_mut(*state, system_meta, world, change_tick) {
            Some(res) => res,
            None => missing::<Self>(),
        }
    }
}

// SAFETY: `write_all` access is set and conflicts result in a panic
unsafe impl SystemParam for &'_ mut World {
    type State = ();
    type Item<'world, 'state> = &'world mut World;

    fn init_state(_world: &mut World) -> Self::State {}

    fn init_access(
        _state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        system_meta.set_non_send();

        system_access.require_exclusive_access::<Self>(system_meta);
    }

    #[inline]
    unsafe fn get_param<'world, 'state>(
        _state: &'state mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'world>,
        _change_tick: Tick,
    ) -> Self::Item<'world, 'state> {
        // SAFETY: Write access to the entire world was registered in `init_access`.
        unsafe { world.world_mut() }
    }
}

/// A system-private value of `T` that persists across runs, created with [`FromWorld::from_world`].
#[derive(Debug)]
pub struct Local<'s, T: FromWorld + Send + 'static>(pub(crate) &'s mut T);

// SAFETY: Local only accesses internal state
unsafe impl<'s, T: FromWorld + Send + 'static> ReadOnlySystemParam for Local<'s, T> {}

impl<'s, T: FromWorld + Send + 'static> Deref for Local<'s, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl<'s, T: FromWorld + Send + 'static> DerefMut for Local<'s, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0
    }
}

// SAFETY: only local state is accessed
unsafe impl<'a, T: FromWorld + Send + 'static> SystemParam for Local<'a, T> {
    type State = SyncCell<T>;
    type Item<'w, 's> = Local<'s, T>;

    fn init_state(world: &mut World) -> Self::State {
        SyncCell::new(T::from_world(world))
    }

    fn init_access(
        _state: &Self::State,
        _system_meta: &mut SystemMeta,
        _system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        _world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        Local(state.get())
    }
}

/// Types that can be used with [`Deferred<T>`]: system-local data used to defer [`World`] mutations.
pub trait SystemBuffer: FromWorld + Send + 'static {
    fn apply(&mut self, system_meta: &SystemMeta, world: &mut World) {
        self.queue(system_meta, world.into());
    }
    fn queue(&mut self, _system_meta: &SystemMeta, _world: DeferredWorld);
}

pub struct Deferred<'a, T: SystemBuffer>(pub(crate) &'a mut T);

impl<'a, T: SystemBuffer> Deref for Deferred<'a, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl<'a, T: SystemBuffer> DerefMut for Deferred<'a, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0
    }
}

impl<T: SystemBuffer> Deferred<'_, T> {
    pub fn reborrow(&mut self) -> Deferred<'_, T> {
        Deferred(self.0)
    }
}

// SAFETY: Only local state is accessed.
unsafe impl<T: SystemBuffer> ReadOnlySystemParam for Deferred<'_, T> {}

// SAFETY: Only local state is accessed.
unsafe impl<T: SystemBuffer> SystemParam for Deferred<'_, T> {
    type State = SyncCell<T>;
    type Item<'w, 's> = Deferred<'s, T>;

    #[track_caller]
    fn init_state(world: &mut World) -> Self::State {
        SyncCell::new(T::from_world(world))
    }

    fn init_access(
        _state: &Self::State,
        system_meta: &mut SystemMeta,
        _system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        system_meta.set_has_deferred();
    }

    fn apply(state: &mut Self::State, system_meta: &SystemMeta, world: &mut World) {
        state.get().apply(system_meta, world);
    }

    fn queue(state: &mut Self::State, system_meta: &SystemMeta, world: DeferredWorld) {
        state.get().queue(system_meta, world);
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        _world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        Deferred(state.get())
    }
}

// SAFETY: Only reads a single World non-send resource
unsafe impl<'w, T> ReadOnlySystemParam for NonSend<'w, T> {}

// SAFETY: NonSendComponentId access is applied to SystemMeta. If this
// NonSend conflicts with any prior access, a panic will occur.
unsafe impl<'a, T: 'static> SystemParam for NonSend<'a, T> {
    type State = ComponentId;
    type Item<'w, 's> = NonSend<'w, T>;

    fn init_state(world: &mut World) -> Self::State {
        world.components_registrator().register_non_send::<T>()
    }

    fn init_access(
        &component_id: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        system_meta.set_non_send();

        let mut filtered_access = FilteredAccess::default();
        filtered_access.add_read(component_id);

        if system_access.try_add(filtered_access).is_err() {
            panic!(
                "error[B0002]: NonSend<{}> in system {} conflicts with a previous system parameter's access. Consider removing the duplicate access",
                DebugName::type_name::<T>(),
                system_meta.name,
            );
        }
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        &mut component_id: &'s mut Self::State,
        system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        match fetch_non_send(component_id, system_meta, world, change_tick) {
            Some(res) => res,
            None => missing::<Self>(),
        }
    }
}

// SAFETY: NonSendMut ComponentId access is applied to SystemMeta. If this
// NonSendMut conflicts with any prior access, a panic will occur.
unsafe impl<'a, T: 'static> SystemParam for NonSendMut<'a, T> {
    type State = ComponentId;
    type Item<'w, 's> = NonSendMut<'w, T>;

    fn init_state(world: &mut World) -> Self::State {
        world.components_registrator().register_non_send::<T>()
    }

    fn init_access(
        &component_id: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        system_meta.set_non_send();

        let mut filtered_access = FilteredAccess::default();
        filtered_access.add_write(component_id);

        if system_access.try_add(filtered_access).is_err() {
            panic!(
                "error[B0002]: NonSendMut<{}> in system {} conflicts with a previous system parameter's access. Consider removing the duplicate access",
                DebugName::type_name::<T>(),
                system_meta.name,
            );
        }
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        &mut component_id: &'s mut Self::State,
        system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        match fetch_non_send_mut(component_id, system_meta, world, change_tick) {
            Some(res) => res,
            None => missing::<Self>(),
        }
    }
}

// SAFETY: Only reads World entities
unsafe impl<'a> ReadOnlySystemParam for &'a Entities {}

// SAFETY: no component value access
unsafe impl<'a> SystemParam for &'a Entities {
    type State = ();
    type Item<'w, 's> = &'w Entities;

    fn init_state(_world: &mut World) -> Self::State {}

    fn init_access(
        _state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        system_access.require_shared_access::<Self>(system_meta);
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        _state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        world.entities()
    }
}

// SAFETY: Only reads World entities
unsafe impl<'a> ReadOnlySystemParam for &'a EntityAllocator {}

// SAFETY: no component value access
unsafe impl<'a> SystemParam for &'a EntityAllocator {
    type State = ();
    type Item<'w, 's> = &'w EntityAllocator;

    fn init_state(_world: &mut World) -> Self::State {}

    fn init_access(
        _state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        system_access.require_shared_access::<Self>(system_meta);
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        _state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        world.entity_allocator()
    }
}

// `Option<Res<T>>` and friends: the same state and access as the parameter itself, `None` for a missing resource.
macro_rules! impl_optional_param {
    ($({$($bound:tt)*} $param:ty, $state:ty => $fetch:ident;)*) => {$(
        // SAFETY: same access as the wrapped parameter.
        unsafe impl<'a, $($bound)*> SystemParam for Option<$param> {
            type State = $state;
            type Item<'w, 's> = Option<<$param as SystemParam>::Item<'w, 's>>;

            fn init_state(world: &mut World) -> Self::State {
                <$param as SystemParam>::init_state(world)
            }

            fn init_access(
                state: &Self::State,
                system_meta: &mut SystemMeta,
                system_access: &mut SystemAccess,
                world: &mut World,
            ) {
                <$param as SystemParam>::init_access(state, system_meta, system_access, world);
            }

            #[inline]
            unsafe fn get_param<'w, 's>(
                state: &'s mut Self::State,
                system_meta: &SystemMeta,
                world: UnsafeWorldCell<'w>,
                change_tick: Tick,
            ) -> Self::Item<'w, 's> {
                $fetch(*state, system_meta, world, change_tick)
            }
        }
    )*};
}

impl_optional_param! {
    {T: Resource} Res<'a, T>, ResourceState => fetch_res;
    {T: Resource<Mutability = Mutable>} ResMut<'a, T>, ResourceState => fetch_res_mut;
    {T: 'static} NonSend<'a, T>, ComponentId => fetch_non_send;
    {T: 'static} NonSendMut<'a, T>, ComponentId => fetch_non_send_mut;
}

// SAFETY: reads what `Res` reads.
unsafe impl<'a, T: Resource> ReadOnlySystemParam for Option<Res<'a, T>> {}
// SAFETY: reads what `NonSend` reads.
unsafe impl<'a, T: 'static> ReadOnlySystemParam for Option<NonSend<'a, T>> {}

macro_rules! impl_system_param_tuple {
    ($(#[$meta:meta])* $($param: ident),*) => {
        $(#[$meta])*
        // SAFETY: tuple consists only of ReadOnlySystemParams
        unsafe impl<$($param: ReadOnlySystemParam),*> ReadOnlySystemParam for ($($param,)*) {}

        #[allow(
            non_snake_case,
            reason = "Certain variable names are provided by the caller, not by us."
        )]
        #[allow(
            unused_variables,
            reason = "Zero-length tuples won't use some of the parameters."
        )]
        #[allow(clippy::unused_unit, reason = "Zero length tuple is unit.")]
        $(#[$meta])*
        // SAFETY: implementers of each `SystemParam` in the tuple have validated their impls
        unsafe impl<$($param: SystemParam),*> SystemParam for ($($param,)*) {
            type State = ($($param::State,)*);
            type Item<'w, 's> = ($($param::Item::<'w, 's>,)*);

            #[inline]
            #[track_caller]
            fn init_state(world: &mut World) -> Self::State {
                // ANVIL-PATCH: init through the shared per-type copies.
                ($(init_state_outlined::<$param>(world),)*)
            }

            fn init_access(state: &Self::State, _system_meta: &mut SystemMeta, _system_access: &mut SystemAccess, _world: &mut World) {
                let ($($param,)*) = state;
                // ANVIL-PATCH: init through the shared per-type copies.
                $(init_access_outlined::<$param>($param, _system_meta, _system_access, _world);)*
            }


            #[inline]
            fn apply(($($param,)*): &mut Self::State, system_meta: &SystemMeta, world: &mut World) {
                $($param::apply($param, system_meta, world);)*
            }

            #[inline]
            #[allow(
                unused_mut,
                reason = "The `world` parameter is unused for zero-length tuples; however, it must be mutable for other lengths of tuples."
            )]
            fn queue(($($param,)*): &mut Self::State, system_meta: &SystemMeta, mut world: DeferredWorld) {
                $($param::queue($param, system_meta, world.reborrow());)*
            }

            #[inline]
            #[track_caller]
            unsafe fn get_param<'w, 's>(
                state: &'s mut Self::State,
                system_meta: &SystemMeta,
                world: UnsafeWorldCell<'w>,
                change_tick: Tick,
            ) -> Self::Item<'w, 's> {
                let ($($param,)*) = state;

                #[allow(
                    unused_unsafe,
                    reason = "Zero-length tuples won't have any params to validate."
                )]
                // SAFETY: Upheld by caller
                unsafe {
                    #[allow(
                        clippy::unused_unit,
                        reason = "Zero-length tuples won't have any params to get."
                    )]
                    ($($param::get_param($param, system_meta, world, change_tick),)*)
                }
            }
        }
    };
}

// ANVIL-PATCH: one shared copy of each param type's initialisation instead of one inlined into every system.
#[inline(never)]
fn init_state_outlined<P: SystemParam>(world: &mut World) -> P::State {
    P::init_state(world)
}

// ANVIL-PATCH: see `init_state_outlined`.
#[inline(never)]
fn init_access_outlined<P: SystemParam>(
    state: &P::State,
    system_meta: &mut SystemMeta,
    system_access: &mut SystemAccess,
    world: &mut World,
) {
    P::init_access(state, system_meta, system_access, world);
}

all_tuples!(impl_system_param_tuple, 0, 16, P);

// SAFETY: No world access.
unsafe impl<T: ?Sized> SystemParam for PhantomData<T> {
    type State = ();
    type Item<'world, 'state> = Self;

    fn init_state(_world: &mut World) -> Self::State {}

    fn init_access(
        _state: &Self::State,
        _system_meta: &mut SystemMeta,
        _system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
    }

    #[inline]
    unsafe fn get_param<'world, 'state>(
        _state: &'state mut Self::State,
        _system_meta: &SystemMeta,
        _world: UnsafeWorldCell<'world>,
        _change_tick: Tick,
    ) -> Self::Item<'world, 'state> {
        PhantomData
    }
}

// SAFETY: No world access.
unsafe impl<T: ?Sized> ReadOnlySystemParam for PhantomData<T> {}

#[cold]
#[inline(never)]
#[track_caller]
fn missing<P>() -> ! {
    panic!(
        "Parameter `{}` failed validation: the resource does not exist. Wrap the parameter in `Option<T>` if that is an expected state.",
        DebugName::type_name::<P>().shortname()
    );
}

/// # Safety
/// `world` may read the resource of `state`.
#[inline(always)]
unsafe fn fetch_res<'w, T: Resource>(
    state: ResourceState,
    system_meta: &SystemMeta,
    world: UnsafeWorldCell<'w>,
    change_tick: Tick,
) -> Option<Res<'w, T>> {
    let (ptr, ticks) = world.get_resource_at(state.index)?;
    Some(Res {
        value: ptr.deref(),
        ticks: ComponentTicksRef {
            added: ticks.added.deref(),
            changed: ticks.changed.deref(),
            last_run: system_meta.last_run,
            this_run: change_tick,
        },
    })
}

/// # Safety
/// `world` may write the resource of `state`.
#[inline(always)]
unsafe fn fetch_res_mut<'w, T: Resource<Mutability = Mutable>>(
    state: ResourceState,
    system_meta: &SystemMeta,
    world: UnsafeWorldCell<'w>,
    change_tick: Tick,
) -> Option<ResMut<'w, T>> {
    world.assert_allows_mutable_access();
    // Resource tick cells carry no summary tick, so the ticks match a fresh `ComponentTicksMut` with `None`.
    let (ptr, ticks) = world.get_resource_at(state.index)?;
    Some(ResMut {
        value: ptr.assert_unique().deref_mut(),
        ticks: ComponentTicksMut::from_tick_cells(ticks, system_meta.last_run, change_tick),
    })
}

/// # Safety
/// `world` may read the non-send resource `component_id`.
#[inline(always)]
unsafe fn fetch_non_send<'w, T: 'static>(
    component_id: ComponentId,
    system_meta: &SystemMeta,
    world: UnsafeWorldCell<'w>,
    change_tick: Tick,
) -> Option<NonSend<'w, T>> {
    let (ptr, ticks) = world.get_non_send_with_ticks(component_id)?;
    Some(NonSend {
        value: ptr.deref(),
        ticks: ComponentTicksRef::from_tick_cells(ticks, system_meta.last_run, change_tick),
    })
}

/// # Safety
/// `world` may write the non-send resource `component_id`.
#[inline(always)]
unsafe fn fetch_non_send_mut<'w, T: 'static>(
    component_id: ComponentId,
    system_meta: &SystemMeta,
    world: UnsafeWorldCell<'w>,
    change_tick: Tick,
) -> Option<NonSendMut<'w, T>> {
    let (ptr, ticks) = world.get_non_send_with_ticks(component_id)?;
    Some(NonSendMut {
        value: ptr.assert_unique().deref_mut(),
        ticks: ComponentTicksMut::from_tick_cells(ticks, system_meta.last_run, change_tick),
    })
}
