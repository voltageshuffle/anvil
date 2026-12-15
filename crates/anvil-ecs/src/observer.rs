//! Observers: systems whose first parameter is [`On`], run when a component of a watched bundle is inserted into or
//! removed from an entity.

use alloc::vec::Vec;
use core::marker::PhantomData;

use crate::{
    archetype::ArchetypeFlags,
    bundle::Bundle,
    component::ComponentId,
    entity::Entity,
    system::{Arena, IntoSystem, System},
    world::{World, unsafe_world_cell::UnsafeWorldCell},
};

pub(crate) const INSERT: usize = 0;
pub(crate) const REMOVE: usize = 1;

/// What an observer watches: [`Insert`] or [`Remove`] of a bundle's components.
pub trait ObserverEvent: 'static {
    const KIND: usize;
    type Components: Bundle;
}

/// Observer event: a component of `B` was inserted (also replaced).
pub struct Insert<B: Bundle>(PhantomData<B>);

impl<B: Bundle> ObserverEvent for Insert<B> {
    const KIND: usize = INSERT;
    type Components = B;
}

/// Observer event: a component of `B` is being removed, or its entity despawned.
pub struct Remove<B: Bundle>(PhantomData<B>);

impl<B: Bundle> ObserverEvent for Remove<B> {
    const KIND: usize = REMOVE;
    type Components = B;
}

/// First parameter of an observer system: the entity the event happened to.
pub struct On<E: ObserverEvent> {
    pub entity: Entity,
    event: PhantomData<fn() -> E>,
}

/// Runs one observer system.
/// # Safety
/// `state` must point at the observer's system; `world` must allow what a [`DeferredWorld`](crate::world::DeferredWorld)
/// allows, with no other access to that system.
type ObserverRun = unsafe fn(*mut u8, Entity, UnsafeWorldCell);

unsafe fn run_observer<E: ObserverEvent, S: System<In = On<E>, Out = ()>>(
    state: *mut u8,
    entity: Entity,
    world: UnsafeWorldCell,
) {
    // SAFETY: `state` points at a live `S`, per the caller.
    let system = unsafe { &mut *state.cast::<S>() };
    let on = On {
        entity,
        event: PhantomData,
    };
    // SAFETY: the caller grants deferred-world access; observer systems are never exclusive.
    unsafe { system.run_unsafe(on, world) };
    // SAFETY: as above.
    system.queue_deferred(unsafe { world.into_deferred() });
}

/// An observer: its run fn and the offset of its system in [`Observers`]' arena.
struct ObserverSlot {
    run: ObserverRun,
    state: u32,
}

#[derive(Default)]
pub(crate) struct Observers {
    arena: Arena,
    slots: Vec<ObserverSlot>,
    last_trigger: Vec<u32>,
    by_component: [Vec<Vec<u32>>; 2],
    trigger_id: u32,
}

impl Observers {
    pub(crate) fn update_archetype_flags(
        &self,
        component_id: ComponentId,
        flags: &mut ArchetypeFlags,
    ) {
        let watched = |kind: usize| {
            self.by_component[kind]
                .get(component_id.index())
                .is_some_and(|slots| !slots.is_empty())
        };
        if watched(INSERT) {
            flags.insert(ArchetypeFlags::ON_INSERT_OBSERVER);
        }
        if watched(REMOVE) {
            flags.insert(ArchetypeFlags::ON_REMOVE_OBSERVER);
        }
    }

    /// Runs the observers of `kind` watching any of `components`, each once.
    /// # Safety
    /// `world` must allow what a [`DeferredWorld`](crate::world::DeferredWorld) allows, and nothing else may hold the
    /// world's observers (only this function reaches them).
    #[inline]
    pub(crate) unsafe fn trigger(
        world: UnsafeWorldCell,
        kind: usize,
        entity: Entity,
        components: impl Iterator<Item = ComponentId>,
    ) {
        // SAFETY: upheld by the caller.
        let this = unsafe { world.observers_mut() };
        this.trigger_id = this.trigger_id.wrapping_add(1);
        for component in components {
            let Some(slots) = this.by_component[kind].get(component.index()) else {
                continue;
            };
            for &slot in slots {
                let last = &mut this.last_trigger[slot as usize];
                if *last == this.trigger_id {
                    continue;
                }
                *last = this.trigger_id;
                let ObserverSlot { run, state } = this.slots[slot as usize];
                // SAFETY: upheld by the caller; the state is the observer's own system.
                unsafe { run(this.arena.at(state), entity, world) };
            }
        }
    }
}

/// An observer system ([`On`] first).
pub trait IntoObserver<Marker>: Send + 'static {
    fn register(self, world: &mut World);
}

impl<E: ObserverEvent, M, S: IntoSystem<On<E>, (), M> + Send + 'static> IntoObserver<(E, M)> for S {
    fn register(self, world: &mut World) {
        let mut system = IntoSystem::into_system(self);
        assert!(
            !system.initialize(world).is_exclusive(),
            "Exclusive system `{}` may not be used as observer; use `Commands` for structural changes.",
            system.name(),
        );
        let components: Vec<ComponentId> =
            E::Components::component_ids(&mut world.components_registrator()).collect();
        let slot = world.observers.slots.len() as u32;
        let flag = if E::KIND == INSERT {
            ArchetypeFlags::ON_INSERT_OBSERVER
        } else {
            ArchetypeFlags::ON_REMOVE_OBSERVER
        };
        for component in components {
            let by_component = &mut world.observers.by_component[E::KIND];
            if by_component.len() <= component.index() {
                by_component.resize_with(component.index() + 1, Vec::new);
            }
            by_component[component.index()].push(slot);
            world.archetypes.update_flags(component, flag, true);
        }
        let state = world.observers.arena.insert(system);
        world.observers.slots.push(ObserverSlot {
            run: run_observer::<E, S::System>,
            state,
        });
        world.observers.last_trigger.push(0);
    }
}

impl World {
    pub fn add_observer<M>(&mut self, observer: impl IntoObserver<M>) -> &mut Self {
        observer.register(self);
        self
    }
}
