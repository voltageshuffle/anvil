use crate::{
    change_detection::{CheckChangeTicks, Tick},
    system::{
        FromInput, ReadOnlySystemParam, System, SystemAccess, SystemIn, SystemInput, SystemParam,
        SystemParamItem, check_system_change_tick,
    },
    world::{DeferredWorld, World, WorldId, unsafe_world_cell::UnsafeWorldCell},
};

use anvil_platform::all_tuples;
use anvil_utils::prelude::DebugName;
use core::marker::PhantomData;

use super::{IntoSystem, ReadOnlySystem, SystemStateFlags};

/// The metadata of a [`System`].
#[derive(Clone)]
pub struct SystemMeta {
    pub(crate) name: DebugName,
    flags: SystemStateFlags,
    pub(crate) last_run: Tick,
}

impl SystemMeta {
    pub(crate) fn new<T>() -> Self {
        let name = DebugName::type_name::<T>();
        Self {
            name,
            flags: SystemStateFlags::empty(),
            last_run: Tick::new(0),
        }
    }

    #[inline]
    pub fn name(&self) -> &DebugName {
        &self.name
    }

    pub fn flags(&self) -> SystemStateFlags {
        self.flags
    }

    #[inline]
    pub fn set_non_send(&mut self) {
        self.flags |= SystemStateFlags::NON_SEND;
    }

    #[inline]
    pub fn set_has_deferred(&mut self) {
        self.flags |= SystemStateFlags::DEFERRED;
    }
}

/// The [`System`] counter part of an ordinary function.
pub struct FunctionSystem<Marker, In, Out, F>
where
    F: SystemParamFunction<Marker>,
{
    func: F,
    state: Option<FunctionSystemState<F::Param>>,
    system_meta: SystemMeta,
    is_exclusive: bool,
    marker: PhantomData<fn(In) -> (Marker, Out)>,
}

// ANVIL-PATCH: non-generic world check, shared by all system types.
#[inline(never)]
fn assert_same_world(built: WorldId, world: WorldId) {
    assert!(built == world);
}

struct FunctionSystemState<P: SystemParam> {
    param: P::State,
    world_id: WorldId,
}

impl<Marker, In, Out, F> FunctionSystem<Marker, In, Out, F>
where
    F: SystemParamFunction<Marker>,
{
    #[inline]
    fn new(func: F, system_meta: SystemMeta, state: Option<FunctionSystemState<F::Param>>) -> Self {
        Self {
            func,
            state,
            system_meta,
            is_exclusive: false,
            marker: PhantomData,
        }
    }
}

impl<Marker, In, Out, F> Clone for FunctionSystem<Marker, In, Out, F>
where
    F: SystemParamFunction<Marker> + Clone,
{
    fn clone(&self) -> Self {
        Self {
            func: self.func.clone(),
            state: None,
            system_meta: SystemMeta::new::<F>(),
            is_exclusive: false,
            marker: PhantomData,
        }
    }
}

/// A marker type used to distinguish regular function systems from exclusive function systems.
#[doc(hidden)]
pub struct IsFunctionSystem;

impl<Marker, In, Out, F> IntoSystem<In, Out, (IsFunctionSystem, Marker)> for F
where
    Marker: 'static,
    In: SystemInput + 'static,
    Out: 'static,
    F: SystemParamFunction<Marker, In: FromInput<In>, Out = Out>,
{
    type System = FunctionSystem<Marker, In, Out, F>;
    fn into_system(func: Self) -> Self::System {
        FunctionSystem::new(func, SystemMeta::new::<F>(), None)
    }
}

/// The system is initialized before it first runs or applies (`Schedule::initialize`).
#[inline(always)]
fn initialized<P: SystemParam>(
    state: &mut Option<FunctionSystemState<P>>,
) -> &mut FunctionSystemState<P> {
    debug_assert!(state.is_some());
    // SAFETY: see above.
    unsafe { state.as_mut().unwrap_unchecked() }
}

impl<Marker, In, Out, F> System for FunctionSystem<Marker, In, Out, F>
where
    Marker: 'static,
    In: SystemInput + 'static,
    Out: 'static,
    F: SystemParamFunction<Marker, In: FromInput<In>, Out = Out>,
{
    type In = In;
    type Out = Out;

    #[inline]
    fn name(&self) -> DebugName {
        self.system_meta.name.clone()
    }

    #[inline]
    fn flags(&self) -> SystemStateFlags {
        self.system_meta.flags
    }

    #[inline]
    unsafe fn run_unsafe(
        &mut self,
        input: SystemIn<'_, Self>,
        world: UnsafeWorldCell,
    ) -> Self::Out {
        struct LastTickGuard<'a> {
            world: UnsafeWorldCell<'a>,
            last_tick: Tick,
        }
        impl Drop for LastTickGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: the guard is only created for an exclusive system, which has sole access to the world.
                let world = unsafe { self.world.world_mut() };
                world.last_change_tick = self.last_tick;
            }
        }

        let input = F::In::from_inner(input);

        let state = initialized(&mut self.state);
        debug_assert!(state.world_id == world.id());

        let (change_tick, _guard) = if self.is_exclusive {
            // SAFETY: an exclusive system has sole access to the world.
            let exclusive_world = unsafe { world.world_mut() };
            let change_tick = exclusive_world.change_tick();
            let previous_tick = exclusive_world.last_change_tick();
            exclusive_world.last_change_tick = self.system_meta.last_run;

            (
                change_tick,
                Some(LastTickGuard {
                    world,
                    last_tick: previous_tick,
                }),
            )
        } else {
            (world.increment_change_tick(), None)
        };

        // SAFETY: The above assert ensures the world matches.
        let params =
            unsafe { F::Param::get_param(&mut state.param, &self.system_meta, world, change_tick) };

        let out = self.func.run(input, params);

        if self.is_exclusive {
            // SAFETY: The system has exclusive access to the world.
            let world = unsafe { world.world_mut() };
            world.flush();
            self.system_meta.last_run = world.increment_change_tick();
        } else {
            self.system_meta.last_run = change_tick;
        }
        out
    }

    #[inline]
    fn apply_deferred(&mut self, world: &mut World) {
        let param_state = &mut initialized(&mut self.state).param;
        F::Param::apply(param_state, &self.system_meta, world);
    }

    #[inline]
    fn queue_deferred(&mut self, world: DeferredWorld) {
        let param_state = &mut initialized(&mut self.state).param;
        F::Param::queue(param_state, &self.system_meta, world);
    }

    #[inline]
    fn initialize(&mut self, world: &mut World) -> SystemAccess {
        if let Some(state) = &self.state {
            assert_same_world(state.world_id, world.id());
        }
        let state = self.state.get_or_insert_with(|| FunctionSystemState {
            param: F::Param::init_state(world),
            world_id: world.id(),
        });
        self.system_meta.last_run = world.change_tick().relative_to(Tick::MAX);
        let mut system_access = SystemAccess::default();
        F::Param::init_access(
            &state.param,
            &mut self.system_meta,
            &mut system_access,
            world,
        );
        self.is_exclusive = system_access.is_exclusive();
        system_access
    }

    #[inline]
    fn check_change_tick(&mut self, check: CheckChangeTicks) {
        check_system_change_tick(
            &mut self.system_meta.last_run,
            check,
            &self.system_meta.name,
        );
    }

    fn type_set(&self) -> u32 {
        crate::label::type_set_id::<F>()
    }
}

// SAFETY: `F`'s param is [`ReadOnlySystemParam`], so this system will only read from the world.
unsafe impl<Marker, In, Out, F> ReadOnlySystem for FunctionSystem<Marker, In, Out, F>
where
    Marker: 'static,
    In: SystemInput + 'static,
    Out: 'static,
    F: SystemParamFunction<Marker, In: FromInput<In>, Out = Out, Param: ReadOnlySystemParam>,
{
}

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid system",
    label = "invalid system"
)]
pub trait SystemParamFunction<Marker>: Send + Sync + 'static {
    type In: SystemInput;
    type Out;

    type Param: SystemParam;

    fn run(
        &mut self,
        input: <Self::In as SystemInput>::Inner<'_>,
        param_value: SystemParamItem<Self::Param>,
    ) -> Self::Out;
}

/// A marker type used to distinguish function systems with and without input.
#[doc(hidden)]
pub struct HasSystemInput;

macro_rules! impl_system_function {
    ($($param: ident),*) => {
        #[allow(
            non_snake_case,
            reason = "Certain variable names are provided by the caller, not by us."
        )]
        impl<Out, Func, $($param: SystemParam),*> SystemParamFunction<fn($($param,)*) -> Out> for Func
        where
            Func: Send + Sync + 'static,
            for <'a> &'a mut Func:
                FnMut($($param),*) -> Out +
                FnMut($(SystemParamItem<$param>),*) -> Out,
            Out: 'static
        {
            type In = ();
            type Out = Out;
            type Param = ($($param,)*);
            #[inline]
            fn run(&mut self, _input: (), param_value: SystemParamItem< ($($param,)*)>) -> Out {
                fn call_inner<Out, $($param,)*>(
                    mut f: impl FnMut($($param,)*)->Out,
                    $($param: $param,)*
                )->Out{
                    f($($param,)*)
                }
                let ($($param,)*) = param_value;
                call_inner(self, $($param),*)
            }
        }

        #[allow(
            non_snake_case,
            reason = "Certain variable names are provided by the caller, not by us."
        )]
        impl<In, Out, Func, $($param: SystemParam),*> SystemParamFunction<(HasSystemInput, fn(In, $($param,)*) -> Out)> for Func
        where
            Func: Send + Sync + 'static,
            for <'a> &'a mut Func:
                FnMut(In, $($param),*) -> Out +
                FnMut(In::Param<'_>, $(SystemParamItem<$param>),*) -> Out,
            In: SystemInput + 'static,
            Out: 'static
        {
            type In = In;
            type Out = Out;
            type Param = ($($param,)*);
            #[inline]
            fn run(&mut self, input: In::Inner<'_>, param_value: SystemParamItem< ($($param,)*)>) -> Out {
                fn call_inner<In: SystemInput, Out, $($param,)*>(
                    _: PhantomData<In>,
                    mut f: impl FnMut(In::Param<'_>, $($param,)*)->Out,
                    input: In::Inner<'_>,
                    $($param: $param,)*
                )->Out{
                    f(In::wrap(input), $($param,)*)
                }
                let ($($param,)*) = param_value;
                call_inner(PhantomData::<In>, self, input, $($param),*)
            }
        }
    };
}

all_tuples!(impl_system_function, 0, 16, F);
