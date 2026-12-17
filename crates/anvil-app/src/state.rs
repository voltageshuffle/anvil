//! The app's phase machine: a [`States`] value in [`State`], changed through [`NextState`] and applied by the
//! [`StateTransition`] schedule, which runs once before `PreStartup` and then each frame after `PreUpdate`.
//!
//! The first run enters the initial state (`OnEnter`). A pending [`NextState::set`] runs `OnExit(old)`, despawns
//! the entities marked [`DespawnOnExit`]`(old)`, then runs `OnEnter(new)`: setting the current value again
//! re-runs both. A schedule nothing was added to is skipped.
use anvil_appcore::{App, MainScheduleOrder, PreStartup, PreUpdate};
use anvil_ecs::label;
use anvil_ecs::prelude::*;
use anvil_ecs::schedule::{ScheduleLabel, Schedules};
use core::any::{TypeId, type_name};
use core::hash::Hash;

pub trait States: Copy + Eq + Hash + Send + Sync + 'static {
    /// The value's index among its type's variants (`self as u32` for a fieldless enum); the [`OnEnter`] and
    /// [`OnExit`] schedule ids derive from it.
    fn index(self) -> u32;
}

pub struct State<S: States>(S);
impl<S: States> anvil_ecs::component::Component for State<S> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}
impl<S: States> anvil_ecs::resource::Resource for State<S> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}

impl<S: States> State<S> {
    #[inline]
    pub fn get(&self) -> &S {
        &self.0
    }
}

pub struct NextState<S: States>(Option<S>);
impl<S: States> anvil_ecs::component::Component for NextState<S> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}
impl<S: States> anvil_ecs::resource::Resource for NextState<S> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}

impl<S: States> NextState<S> {
    #[inline]
    pub fn set(&mut self, state: S) {
        self.0 = Some(state);
    }
}

pub struct OnEnter<S: States>(pub S);

impl<S: States> ScheduleLabel for OnEnter<S> {
    fn schedule_id(&self) -> u32 {
        label::register_schedule(TypeId::of::<Self>(), self.0.index(), type_name::<Self>())
    }
}

pub struct OnExit<S: States>(pub S);

impl<S: States> ScheduleLabel for OnExit<S> {
    fn schedule_id(&self) -> u32 {
        label::register_schedule(TypeId::of::<Self>(), self.0.index(), type_name::<Self>())
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct StateTransition;
anvil_ecs::schedule_labels!(StateTransition);

/// Despawned (with its descendants) when [`State`] leaves the value.
#[derive(Clone, Copy)]
pub struct DespawnOnExit<S: States>(pub S);
impl<S: States> anvil_ecs::component::Component for DespawnOnExit<S> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}

pub fn in_state<S: States>(state: S) -> impl FnMut(Option<Res<State<S>>>) -> bool + Clone {
    move |current: Option<Res<State<S>>>| current.is_some_and(|c| c.0 == state)
}

pub trait AppExtStates {
    fn init_state<S: States + Default>(&mut self) -> &mut Self;
}

impl AppExtStates for App {
    fn init_state<S: States + Default>(&mut self) -> &mut Self {
        if self.world().contains_resource::<State<S>>() {
            return self;
        }
        if !self
            .world_mut()
            .get_resource_or_init::<Schedules>()
            .contains(StateTransition)
        {
            let mut order = self.world_mut().resource_mut::<MainScheduleOrder>();
            order.insert_after(PreUpdate, StateTransition);
            order.insert_startup_before(PreStartup, StateTransition);
        }
        self.insert_resource(State(S::default()))
            .insert_resource(NextState::<S>(None))
            .add_systems(StateTransition, transition::<S>.run_if(due::<S>))
    }
}

fn due<S: States>(next: Res<NextState<S>>, mut started: Local<bool>) -> bool {
    !core::mem::replace(&mut *started, true) || next.0.is_some()
}

fn run_present(world: &mut World, label: impl ScheduleLabel) {
    let id = label.schedule_id();
    if world.resource::<Schedules>().contains_id(id) {
        let _ = world.try_run_schedule_id(id);
    }
}

fn transition<S: States>(world: &mut World) {
    let pending = world.resource_mut::<NextState<S>>().0.take();
    let Some(entered) = pending else {
        let initial = world.resource::<State<S>>().0;
        run_present(world, OnEnter(initial));
        return;
    };
    let exited = core::mem::replace(&mut world.resource_mut::<State<S>>().0, entered);
    run_present(world, OnExit(exited));
    world.despawn_all_where::<&DespawnOnExit<S>, ()>(|marked| marked.0 == exited);
    run_present(world, OnEnter(entered));
}
