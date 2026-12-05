//! Invariant tests for the parts of the trimmed fork that replaced or rewrote upstream code: the entity allocator,
//! storage fix-ups and drops, change ticks, and schedule building / execution. Each is deterministic and checks a
//! property that is easy to break silently (index maths, swap-remove fix-ups, wrapping ticks, graph flattening).

#![allow(
    clippy::needless_range_loop,
    reason = "the model tests index several parallel tables by system / entity number"
)]

use crate::change_detection::{CHECK_TICK_THRESHOLD, MAX_CHANGE_AGE, Tick};
use crate::component::{Mutable, StorageType};
use crate::prelude::*;
use crate::schedule::{ScheduleConfigs, ScheduleLabel, SingleThreadedExecutor, SystemSet};
use crate::system::BoxedSystem;
use alloc::{collections::BTreeMap, format, sync::Arc, vec, vec::Vec};
use core::sync::atomic::{AtomicU32, Ordering};

/// Pseudo-random numbers for the model tests.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32) % below
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Entity ids
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Component)]
struct Val(u32);

/// Freed entity ids are reused with a fresh generation, including across the free list's chunk boundaries, and a
/// stale handle never resolves to the new occupant of its index.
#[test]
fn reused_indices_get_new_generations_and_stale_handles_stay_dead() {
    const N: u32 = 5000;
    let mut world = World::new();
    let old: Vec<Entity> = (0..N).map(|i| world.spawn(Val(i)).id()).collect();
    for e in &old {
        assert!(world.despawn(*e));
    }
    let new: Vec<Entity> = (0..N).map(|i| world.spawn(Val(N + i)).id()).collect();

    let mut by_index = BTreeMap::new();
    for e in &new {
        assert!(
            by_index.insert(e.index_u32(), *e).is_none(),
            "{e} handed out twice"
        );
    }
    let mut reused = 0;
    for e in &old {
        assert!(world.get::<Val>(*e).is_none(), "stale {e} resolved");
        assert!(world.get_entity(*e).is_err(), "stale {e} resolved");
        assert!(!world.despawn(*e), "stale {e} despawned something");
        if let Some(now) = by_index.get(&e.index_u32()) {
            reused += 1;
            assert_eq!(
                now.generation().to_bits(),
                e.generation().to_bits() + 1,
                "index {} was recycled without bumping its generation",
                e.index_u32()
            );
        }
    }
    // Only the frees still batched locally (at most 128) may be missed; the rest must be recycled, otherwise the
    // index space grows without bound under spawn / despawn churn.
    assert!(
        reused >= N - 128,
        "only {reused} of {N} indices were recycled"
    );
    for (i, e) in new.iter().enumerate() {
        assert_eq!(world.get::<Val>(*e).unwrap().0, N + i as u32);
    }
    assert_eq!(world.entities().count_spawned(), N);
}

/// `despawn_all_where` frees the ids it despawns, so churn through it recycles indices (with new generations) the same
/// way `despawn` does.
#[test]
fn despawn_all_where_recycles_entity_indices() {
    const N: u32 = 600;
    let mut world = World::new();
    let old: Vec<Entity> = (0..N).map(|i| world.spawn(Val(i)).id()).collect();
    world.despawn_all_where::<&Val, ()>(|_| true);
    assert_eq!(world.entities().count_spawned(), 0);
    let new: Vec<Entity> = (0..N).map(|i| world.spawn(Val(i)).id()).collect();
    for e in &new {
        assert!(
            !old.contains(e),
            "{e} was handed out again with its old generation"
        );
    }
    let reused = new
        .iter()
        .filter(|e| old.iter().any(|o| o.index() == e.index()))
        .count() as u32;
    assert!(
        reused >= N - 128,
        "only {reused} of {N} despawned indices were recycled"
    );
}

// ---------------------------------------------------------------------------------------------------------------------
// Storage and drops
// ---------------------------------------------------------------------------------------------------------------------

/// A value that bumps its slot in a shared counter when dropped.
struct Counted {
    slot: usize,
    counts: Arc<[AtomicU32]>,
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.counts[self.slot].fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Component)]
struct Mark;
#[derive(Component)]
struct T1(Counted);
#[derive(Component)]
struct T2(Counted);
// The derive only offers table storage for plain components (sparse sets are for resources), so these two implement
// `Component` by hand to cover `ComponentSparseSet` with many entities.
struct S1(Counted);
struct S2(Counted);

impl Component for S1 {
    const STORAGE_TYPE: StorageType = StorageType::SparseSet;
    type Mutability = Mutable;
}
impl Component for S2 {
    const STORAGE_TYPE: StorageType = StorageType::SparseSet;
    type Mutability = Mutable;
}

const KINDS: usize = 4;
type Held = [Option<usize>; KINDS];

fn slot_of(world: &World, e: Entity, kind: usize) -> Option<usize> {
    match kind {
        0 => world.get::<T1>(e).map(|c| c.0.slot),
        1 => world.get::<T2>(e).map(|c| c.0.slot),
        2 => world.get::<S1>(e).map(|c| c.0.slot),
        _ => world.get::<S2>(e).map(|c| c.0.slot),
    }
}

fn put_kind(world: &mut World, e: Entity, kind: usize, c: Counted) {
    let mut e = world.entity_mut(e);
    match kind {
        0 => e.insert(T1(c)),
        1 => e.insert(T2(c)),
        2 => e.insert(S1(c)),
        _ => e.insert(S2(c)),
    };
}

fn remove_kind(world: &mut World, e: Entity, kind: usize) {
    let mut e = world.entity_mut(e);
    match kind {
        0 => e.remove::<T1>(),
        1 => e.remove::<T2>(),
        2 => e.remove::<S1>(),
        _ => e.remove::<S2>(),
    };
}

/// Random structural changes over table and sparse-set components (spawn, insert, overwrite, remove, retain, despawn,
/// id reuse) against a plain model: every read path (`get`, several query shapes) agrees with the model after each
/// step, and every value is dropped exactly once, at the moment the model says it dies, including on `clear_all` and
/// on dropping the world.
#[test]
fn storage_matches_a_model_under_random_structural_changes() {
    for seed in 1..=30u64 {
        let mut rng = Lcg(seed * 982451653);
        let counts: Arc<[AtomicU32]> = (0..2000).map(|_| AtomicU32::new(0)).collect();
        // `alive[slot]`: the value created for `slot` has not been dropped by the model yet.
        let mut alive: Vec<bool> = Vec::new();
        let mut world = World::new();
        // Live entities and the slot of each component they hold.
        let mut model: Vec<(Entity, Held)> = Vec::new();
        let mut dead: Vec<Entity> = Vec::new();
        let counted = |alive: &mut Vec<bool>| {
            alive.push(true);
            Counted {
                slot: alive.len() - 1,
                counts: counts.clone(),
            }
        };
        for step in 0..200 {
            match rng.next(20) {
                0..=2 => {
                    let e = world.spawn(Mark).id();
                    let mut held = [None; KINDS];
                    for kind in 0..KINDS {
                        if rng.next(2) == 0 {
                            let c = counted(&mut alive);
                            held[kind] = Some(c.slot);
                            put_kind(&mut world, e, kind, c);
                        }
                    }
                    model.push((e, held));
                }
                3 => {
                    // Spawn with a whole bundle at once (the spawner path rather than archetype moves).
                    let (a, b, c, d) = (
                        counted(&mut alive),
                        counted(&mut alive),
                        counted(&mut alive),
                        counted(&mut alive),
                    );
                    let slots = [a.slot, b.slot, c.slot, d.slot];
                    let (e, held) = match rng.next(3) {
                        0 => (
                            world.spawn((Mark, T1(a), S1(b))).id(),
                            [Some(slots[0]), None, Some(slots[1]), None],
                        ),
                        1 => (
                            world.spawn((Mark, T2(a), S2(b))).id(),
                            [None, Some(slots[0]), None, Some(slots[1])],
                        ),
                        _ => (
                            world.spawn((Mark, T1(a), T2(b), S1(c), S2(d))).id(),
                            [
                                Some(slots[0]),
                                Some(slots[1]),
                                Some(slots[2]),
                                Some(slots[3]),
                            ],
                        ),
                    };
                    // Values an arm did not use are dropped when the arm ends.
                    for slot in slots {
                        if !held.contains(&Some(slot)) {
                            alive[slot] = false;
                        }
                    }
                    model.push((e, held));
                }
                4..=10 if !model.is_empty() => {
                    let i = rng.next(model.len() as u32) as usize;
                    let kind = rng.next(KINDS as u32) as usize;
                    let c = counted(&mut alive);
                    let slot = c.slot;
                    put_kind(&mut world, model[i].0, kind, c);
                    if let Some(old) = model[i].1[kind].replace(slot) {
                        alive[old] = false;
                    }
                }
                11..=14 if !model.is_empty() => {
                    let i = rng.next(model.len() as u32) as usize;
                    let kind = rng.next(KINDS as u32) as usize;
                    remove_kind(&mut world, model[i].0, kind);
                    if let Some(old) = model[i].1[kind].take() {
                        alive[old] = false;
                    }
                }
                15..=17 if !model.is_empty() => {
                    let (e, held) = model.swap_remove(rng.next(model.len() as u32) as usize);
                    assert!(world.despawn(e));
                    held.iter().flatten().for_each(|s| alive[*s] = false);
                    dead.push(e);
                }
                18 if !model.is_empty() => {
                    let i = rng.next(model.len() as u32) as usize;
                    world.entity_mut(model[i].0).retain::<(Mark, S1)>();
                    for kind in [0, 1, 3] {
                        if let Some(old) = model[i].1[kind].take() {
                            alive[old] = false;
                        }
                    }
                }
                _ => {}
            }

            let at = |what: &str| format!("seed {seed} step {step}: {what}");
            for (e, held) in &model {
                for kind in 0..KINDS {
                    assert_eq!(slot_of(&world, *e, kind), held[kind], "{}", at("get"));
                }
                assert!(world.get::<Mark>(*e).is_some(), "{}", at("marker lost"));
            }
            for e in &dead {
                assert!(
                    world.get_entity(*e).is_err(),
                    "{}",
                    at("despawned entity resolves")
                );
            }
            // The expected rows of a query, as (entity index, held slots) sorted by entity index.
            let rows = |select: &dyn Fn(&Held) -> bool| {
                let mut v: Vec<(u32, Held)> = model
                    .iter()
                    .filter(|(_, h)| select(h))
                    .map(|(e, h)| (e.index_u32(), *h))
                    .collect();
                v.sort_by_key(|(i, _)| *i);
                v
            };
            let mut q = world.query_filtered::<(Entity, &T1), With<Mark>>();
            let mut got: Vec<_> = q
                .iter(&world)
                .map(|(e, t)| (e.index_u32(), t.0.slot))
                .collect();
            got.sort_unstable();
            let want: Vec<_> = rows(&|h| h[0].is_some())
                .into_iter()
                .map(|(i, h)| (i, h[0].unwrap()))
                .collect();
            assert_eq!(got, want, "{}", at("Query<&T1>"));

            let mut q = world.query::<(Entity, &S1, &T2)>();
            let mut got: Vec<_> = q
                .iter(&world)
                .map(|(e, s, t)| (e.index_u32(), s.0.slot, t.0.slot))
                .collect();
            got.sort_unstable();
            let want: Vec<_> = rows(&|h| h[1].is_some() && h[2].is_some())
                .into_iter()
                .map(|(i, h)| (i, h[2].unwrap(), h[1].unwrap()))
                .collect();
            assert_eq!(got, want, "{}", at("Query<(&S1, &T2)>"));

            let mut q =
                world.query_filtered::<(Entity, &S2), (With<Mark>, Without<T2>, Without<S1>)>();
            let mut got: Vec<_> = q
                .iter(&world)
                .map(|(e, s)| (e.index_u32(), s.0.slot))
                .collect();
            got.sort_unstable();
            let want: Vec<_> = rows(&|h| h[3].is_some() && h[1].is_none() && h[2].is_none())
                .into_iter()
                .map(|(i, h)| (i, h[3].unwrap()))
                .collect();
            assert_eq!(
                got,
                want,
                "{}",
                at("Query<&S2, (Without<T2>, Without<S1>)>")
            );

            let mut q =
                world.query_filtered::<(Entity, Option<&S1>, Has<T1>, Has<S2>), With<Mark>>();
            let mut got: Vec<_> = q
                .iter(&world)
                .map(|(e, s, t, s2)| (e.index_u32(), s.map(|s| s.0.slot), t, s2))
                .collect();
            got.sort_unstable();
            let want: Vec<_> = rows(&|_| true)
                .into_iter()
                .map(|(i, h)| (i, h[2], h[0].is_some(), h[3].is_some()))
                .collect();
            assert_eq!(
                got,
                want,
                "{}",
                at("Query<(Option<&S1>, Has<T1>, Has<S2>)>")
            );

            let mut q = world.query_filtered::<Entity, (With<Mark>, Or<(With<T2>, With<S2>)>)>();
            let mut got: Vec<_> = q.iter(&world).map(|e| e.index_u32()).collect();
            got.sort_unstable();
            let want: Vec<_> = rows(&|h| h[1].is_some() || h[3].is_some())
                .into_iter()
                .map(|(i, _)| i)
                .collect();
            assert_eq!(
                got,
                want,
                "{}",
                at("Query<Entity, Or<(With<T2>, With<S2>)>>")
            );

            for slot in 0..alive.len() {
                let drops = counts[slot].load(Ordering::Relaxed);
                assert_eq!(
                    drops,
                    u32::from(!alive[slot]),
                    "{}",
                    at(&format!(
                        "slot {slot} (alive {}) dropped {drops} times",
                        alive[slot]
                    ))
                );
            }
        }
        // Everything still alive is dropped exactly once, whether by `clear_all` and then the world drop, or by the drop.
        if seed % 2 == 0 {
            world.clear_all();
            for slot in 0..alive.len() {
                assert_eq!(
                    counts[slot].load(Ordering::Relaxed),
                    1,
                    "seed {seed}: slot {slot} after clear_all"
                );
            }
        }
        drop(world);
        for slot in 0..alive.len() {
            assert_eq!(
                counts[slot].load(Ordering::Relaxed),
                1,
                "seed {seed}: slot {slot} after world drop"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Change ticks
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Component)]
struct A(u32);

struct S(#[expect(dead_code, reason = "only its presence and ticks matter")] u32);

impl Component for S {
    const STORAGE_TYPE: StorageType = StorageType::SparseSet;
    type Mutability = Mutable;
}

#[derive(Resource, Default)]
struct Seen {
    added: Vec<u32>,
    changed: Vec<u32>,
}

fn see_added(q: Query<&A, Added<A>>, mut seen: ResMut<Seen>) {
    let mut v: Vec<u32> = q.iter().map(|a| a.0).collect();
    v.sort_unstable();
    seen.added = v;
}

fn see_changed(q: Query<&A, Changed<A>>, mut seen: ResMut<Seen>) {
    let mut v: Vec<u32> = q.iter().map(|a| a.0).collect();
    v.sort_unstable();
    seen.changed = v;
}

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
struct Sched;

/// `Added` / `Changed` keep working while the world tick wraps past `u32::MAX`, and the periodic scan clamps old ticks
/// so that ageing through a whole `u32` turn never reports them as new again.
#[test]
fn change_detection_survives_tick_wraparound_and_the_check_pass() {
    // Systems across the wrap: each round sees exactly its own spawn and mutation, never a repeat.
    let mut world = World::new();
    world.init_resource::<Seen>();
    world.change_tick = AtomicU32::new(u32::MAX - 4);
    let mut schedule = Schedule::new(Sched);
    schedule.add_systems((see_added, see_changed).chain());
    let first = world.spawn(A(0)).id();
    schedule.run(&mut world);
    for round in 1..=12u32 {
        world.spawn(A(round));
        world.get_mut::<A>(first).unwrap().0 += 100;
        schedule.run(&mut world);
        let seen = world.resource::<Seen>();
        assert_eq!(seen.added, [round], "round {round}: Added");
        let mut changed = vec![world.get::<A>(first).unwrap().0, round];
        changed.sort_unstable();
        assert_eq!(seen.changed, changed, "round {round}: Changed");
        schedule.run(&mut world);
        let seen = world.resource::<Seen>();
        assert!(seen.added.is_empty(), "round {round}: Added repeated");
        assert!(seen.changed.is_empty(), "round {round}: Changed repeated");
    }
    assert!(
        world.change_tick().get() < u32::MAX / 2,
        "the world tick never wrapped"
    );

    // The scan: nothing happens before the threshold, and seven scans spaced `STEP` apart age the world through
    // 2^32 + 3 ticks, which would make a never-touched value look three ticks old without the clamping.
    const STEP: u32 = 613_566_757;
    const { assert!(STEP >= CHECK_TICK_THRESHOLD) };
    let mut world = World::new();
    let table = world.spawn(A(0)).id();
    let sparse = world.spawn(S(0)).id();
    assert!(world.check_change_ticks().is_none());
    world.change_tick = AtomicU32::new(CHECK_TICK_THRESHOLD - 1);
    assert!(world.check_change_ticks().is_none());
    world.change_tick = AtomicU32::new(1);
    world.last_check_tick = Tick::new(0);

    let mut added_a = world.query_filtered::<Entity, Added<A>>();
    let mut added_s = world.query_filtered::<Entity, Added<S>>();
    for step in 1..=7u32 {
        let now = world.change_tick().get().wrapping_add(STEP);
        world.change_tick = AtomicU32::new(now);
        assert!(world.check_change_ticks().is_some(), "step {step}");
        // A reader that last ran ten ticks ago: only changes younger than that may show up.
        world.last_change_tick = Tick::new(now.wrapping_sub(10));
        assert_eq!(
            added_a.iter(&world).count(),
            0,
            "step {step}: stale table component looks new"
        );
        assert_eq!(
            added_s.iter(&world).count(),
            0,
            "step {step}: stale sparse component looks new"
        );
    }
    let now = world.change_tick().get();
    assert_eq!(now, 4, "seven steps wrap the tick to 4");
    for ticks in [
        world.entity(table).get_change_ticks::<A>().unwrap(),
        world.entity(sparse).get_change_ticks::<S>().unwrap(),
    ] {
        assert_eq!(
            now.wrapping_sub(ticks.added.get()),
            MAX_CHANGE_AGE,
            "added tick not clamped to the maximum age"
        );
        assert_eq!(ticks.added, ticks.changed);
    }
    // A fresh value is untouched by the scan and is seen.
    world.spawn((A(1), S(1)));
    assert_eq!(added_a.iter(&world).count(), 1);
    assert_eq!(added_s.iter(&world).count(), 1);
}

// ---------------------------------------------------------------------------------------------------------------------
// Schedules
// ---------------------------------------------------------------------------------------------------------------------

#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
struct Node(u32);

#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
struct Group(u32);

#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
struct Super(u32);

#[derive(Component)]
struct Tag(u32);

/// What each system of a random schedule leaves behind: when it started and finished (ticks of one shared clock), how
/// long it should take, and which other systems' entities it could see.
#[derive(Resource)]
struct Trace {
    clock: AtomicU32,
    start: Vec<AtomicU32>,
    end: Vec<AtomicU32>,
    work: Vec<AtomicU32>,
    seen: Vec<AtomicU32>,
}

/// The common body: note the start, look at the entities visible so far, then take the system's time.
fn begin(trace: &Trace, id: usize, tags: &Query<&Tag>) {
    trace.start[id].store(
        trace.clock.fetch_add(1, Ordering::SeqCst) + 1,
        Ordering::SeqCst,
    );
    let mask = tags.iter().fold(0u32, |mask, tag| mask | 1 << tag.0);
    trace.seen[id].store(mask, Ordering::SeqCst);
    // Uneven work, so that anything released too early would overlap the systems it must wait for.
    for _ in 0..trace.work[id].load(Ordering::Relaxed) {
        core::hint::spin_loop();
    }
}

fn finish(trace: &Trace, id: usize) {
    trace.end[id].store(
        trace.clock.fetch_add(1, Ordering::SeqCst) + 1,
        Ordering::SeqCst,
    );
}

/// A system without deferred buffers: edges between two of these have no sync point (which would be exclusive and
/// serialise everything), so only the executor's own dependency tracking keeps them in order.
fn record_plain(id: u32) -> impl FnMut(Query<&Tag>, Res<Trace>) {
    move |tags: Query<&Tag>, trace: Res<Trace>| {
        begin(&trace, id as usize, &tags);
        finish(&trace, id as usize);
    }
}

/// A system that queues a spawn, so that later ordered systems need a sync point to see it.
fn record_deferred(id: u32) -> impl FnMut(Commands, Query<&Tag>, Res<Trace>) {
    move |mut commands: Commands, tags: Query<&Tag>, trace: Res<Trace>| {
        begin(&trace, id as usize, &tags);
        commands.spawn(Tag(id));
        finish(&trace, id as usize);
    }
}

fn record(id: u32, deferred: bool) -> ScheduleConfigs<BoxedSystem> {
    if deferred {
        record_deferred(id).into_configs()
    } else {
        record_plain(id).into_configs()
    }
}

/// `later` runs after every system of `earlier` (both sets of the same kind).
fn order_after(schedule: &mut Schedule, later: (bool, u32), earlier: (bool, u32)) {
    match (later, earlier) {
        ((false, l), (false, e)) => schedule.configure_sets(Group(l).after(Group(e))),
        ((true, l), (true, e)) => schedule.configure_sets(Super(l).after(Super(e))),
        _ => unreachable!("only sets of the same kind are ordered against each other"),
    };
}

/// Random schedules (systems in one or two groups, groups nested in two supers, per-system and per-set orderings,
/// run conditions on sets and systems) behave the same in both executors: every ordering path holds, skipped sets skip
/// exactly their members without blocking whatever is ordered after them, and the commands a system queued are applied
/// before any system ordered after it runs (and not before it ran).
#[test]
fn random_set_graphs_order_skip_and_flush_in_both_executors() {
    #[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
    struct Dag;

    for single in [false, true] {
        for seed in 1..=60u64 {
            let mut rng = Lcg(seed * 15485863);
            let n = 4 + rng.next(12) as usize;
            let groups = 2 + rng.next(6);
            let half = groups / 2; // Super(0) holds groups[..half], Super(1) the rest.
            let super_of = |g: u32| u32::from(g >= half);
            let mut schedule = Schedule::new(Dag);
            if single {
                schedule.set_executor(SingleThreadedExecutor::new());
            }
            let mut group_of: Vec<Vec<u32>> = Vec::new();
            let skip_system: Vec<bool> = (0..n).map(|_| rng.next(10) == 0).collect();
            let has_cmd: Vec<bool> = (0..n).map(|_| rng.next(3) == 0).collect();
            for i in 0..n {
                let first = rng.next(groups);
                let mut member = vec![first];
                let second = rng.next(groups);
                if rng.next(3) == 0 && second != first {
                    member.push(second);
                }
                let mut system = record(i as u32, has_cmd[i]).in_set(Node(i as u32));
                for g in &member {
                    system = system.in_set(Group(*g));
                }
                if skip_system[i] {
                    system = system.run_if(|| false);
                }
                schedule.add_systems(system);
                group_of.push(member);
            }
            let skip_group: Vec<bool> = (0..groups).map(|_| rng.next(6) == 0).collect();
            let skip_super = [rng.next(8) == 0, rng.next(8) == 0];
            for g in 0..groups {
                let mut config = Group(g).in_set(Super(super_of(g)));
                if skip_group[g as usize] {
                    config = config.run_if(|| false);
                }
                schedule.configure_sets(config);
            }
            for s in 0..2u32 {
                if skip_super[s as usize] {
                    schedule.configure_sets(Super(s).run_if(|| false));
                }
            }

            let members = |set: (bool, u32)| -> Vec<usize> {
                (0..n)
                    .filter(|i| {
                        group_of[*i].iter().any(|g| {
                            if set.0 {
                                super_of(*g) == set.1
                            } else {
                                *g == set.1
                            }
                        })
                    })
                    .collect()
            };
            // Set ids: groups first, then the two supers.
            let sets = groups as usize + 2;
            let set_id = |set: (bool, u32)| {
                if set.0 {
                    groups as usize + set.1 as usize
                } else {
                    set.1 as usize
                }
            };
            let set_ref = |id: usize| {
                if id < groups as usize {
                    (false, id as u32)
                } else {
                    (true, (id - groups as usize) as u32)
                }
            };
            let close = |m: &mut Vec<Vec<bool>>| {
                let len = m.len();
                for k in 0..len {
                    for i in 0..len {
                        for j in 0..len {
                            m[i][j] |= m[i][k] && m[k][j];
                        }
                    }
                }
            };
            // Every system pair the configuration implies: all members of a set precede all members of any set it is
            // ordered before (through chains of sets, also empty ones), plus the per-system edges, transitively.
            let expected = |set_rel: &Vec<Vec<bool>>, node_edges: &[(usize, usize)]| {
                let mut m = vec![vec![false; n]; n];
                for a in 0..sets {
                    for b in 0..sets {
                        if set_rel[a][b] {
                            for x in members(set_ref(a)) {
                                for y in members(set_ref(b)) {
                                    m[x][y] = true;
                                }
                            }
                        }
                    }
                }
                for &(i, j) in node_edges {
                    m[i][j] = true;
                }
                close(&mut m);
                m
            };
            let mut set_before = vec![vec![false; sets]; sets];
            let mut node_edges: Vec<(usize, usize)> = Vec::new();
            let mut before = expected(&set_before, &node_edges);
            for _ in 0..12 {
                // Group edges run in index order and Super(0) before Super(1), so the set graph is acyclic.
                let (later, earlier) = if rng.next(5) == 0 {
                    ((true, 1), (true, 0))
                } else {
                    let (a, b) = (rng.next(groups), rng.next(groups));
                    if a == b {
                        continue;
                    }
                    ((false, a.max(b)), (false, a.min(b)))
                };
                let mut set_next = set_before.clone();
                set_next[set_id(earlier)][set_id(later)] = true;
                close(&mut set_next);
                let next = expected(&set_next, &node_edges);
                // Refuse edges that would make a system precede itself or order two sets that share a system.
                let cyclic = (0..n).any(|i| next[i][i]);
                let shares = (0..sets).any(|a| {
                    (0..sets).any(|b| {
                        set_next[a][b]
                            && members(set_ref(a))
                                .iter()
                                .any(|x| members(set_ref(b)).contains(x))
                    })
                });
                if cyclic || shares {
                    continue;
                }
                before = next;
                set_before = set_next;
                order_after(&mut schedule, later, earlier);
            }
            // Per-system edges on top.
            for i in 0..n {
                for j in i + 1..n {
                    if rng.next(8) == 0 {
                        let mut edges = node_edges.clone();
                        edges.push((i, j));
                        let next = expected(&set_before, &edges);
                        if (0..n).any(|x| next[x][x]) {
                            continue;
                        }
                        before = next;
                        node_edges = edges;
                        schedule.configure_sets(Node(j as u32).after(Node(i as u32)));
                    }
                }
            }
            let skipped: Vec<bool> = (0..n)
                .map(|i| {
                    skip_system[i]
                        || group_of[i]
                            .iter()
                            .any(|g| skip_group[*g as usize] || skip_super[super_of(*g) as usize])
                })
                .collect();

            let mut world = World::new();
            let zeros = || (0..n).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
            world.insert_resource(Trace {
                clock: AtomicU32::new(0),
                start: zeros(),
                end: zeros(),
                work: zeros(),
                seen: zeros(),
            });
            for run in 0..3 {
                let trace = world.resource::<Trace>();
                trace.clock.store(0, Ordering::SeqCst);
                for cell in trace.start.iter().chain(&trace.end).chain(&trace.seen) {
                    cell.store(0, Ordering::SeqCst);
                }
                for work in &trace.work {
                    work.store([0, 0, 200, 3000][rng.next(4) as usize], Ordering::Relaxed);
                }
                schedule.run(&mut world);
                let trace = world.resource::<Trace>();
                let load = |v: &Vec<AtomicU32>| {
                    v.iter()
                        .map(|p| p.load(Ordering::SeqCst))
                        .collect::<Vec<u32>>()
                };
                let (start, end, seen) = (load(&trace.start), load(&trace.end), load(&trace.seen));
                for i in 0..n {
                    let at = |what: &str| {
                        format!(
                            "single {single} seed {seed} run {run}: system {i} (groups {:?}) {what}; starts {start:?} ends {end:?}",
                            group_of[i]
                        )
                    };
                    assert_eq!(end[i] == 0, skipped[i], "{}", at("skip state"));
                    if skipped[i] {
                        continue;
                    }
                    for j in 0..n {
                        if skipped[j] {
                            continue;
                        }
                        let sees = seen[i] >> j & 1 == 1;
                        if before[j][i] {
                            assert!(
                                end[j] < start[i],
                                "{}",
                                at(&format!(
                                    "started before system {j}, which must precede it, finished"
                                ))
                            );
                            assert_eq!(
                                sees,
                                has_cmd[j],
                                "{}",
                                at(&format!(
                                    "sees the entity of system {j} that queued one before it: {}",
                                    has_cmd[j]
                                ))
                            );
                        } else if before[i][j] || i == j {
                            assert!(
                                !sees,
                                "{}",
                                at(&format!(
                                    "sees an entity of system {j}, which cannot have run yet"
                                ))
                            );
                        }
                    }
                }
                // Next run starts from a clean slate.
                let mut tags = world.query_filtered::<Entity, With<Tag>>();
                let all: Vec<Entity> = tags.iter(&world).collect();
                for e in all {
                    world.despawn(e);
                }
            }
        }
    }
}

/// How long a system holds its data, as a critical section checked against its conflicting peers.
#[derive(Default)]
struct Gate {
    writers: AtomicU32,
    readers: AtomicU32,
    violations: AtomicU32,
}

impl Gate {
    fn write(&self) {
        self.writers.fetch_add(1, Ordering::SeqCst);
        if self.writers.load(Ordering::SeqCst) != 1 || self.readers.load(Ordering::SeqCst) != 0 {
            self.violations.fetch_add(1, Ordering::SeqCst);
        }
        for _ in 0..2000 {
            core::hint::spin_loop();
        }
        self.writers.fetch_sub(1, Ordering::SeqCst);
    }

    fn read(&self) {
        self.readers.fetch_add(1, Ordering::SeqCst);
        if self.writers.load(Ordering::SeqCst) != 0 {
            self.violations.fetch_add(1, Ordering::SeqCst);
        }
        for _ in 0..2000 {
            core::hint::spin_loop();
        }
        self.readers.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One gate per conflict domain, so only genuinely conflicting systems share counters (the gates are only read).
#[derive(Resource, Default)]
struct GateA(Gate);

#[derive(Resource, Default)]
struct GateO(Gate);

#[derive(Resource, Default)]
struct Other;

fn write_a(gate: Res<GateA>, _q: Query<&mut A>) {
    gate.0.write();
}
fn write_a_via_set(gate: Res<GateA>, mut set: ParamSet<(Query<&Val>, Query<&mut A>)>) {
    // Only the second member writes `A`; the set as a whole must still claim that.
    gate.0.write();
    let _ = set.p0().iter().count();
}
fn read_a(gate: Res<GateA>, _q: Query<&A>) {
    gate.0.read();
}
fn read_a_filtered(gate: Res<GateA>, _q: Query<&A, Without<Val>>) {
    gate.0.read();
}
fn write_other(gate: Res<GateO>, _other: ResMut<Other>) {
    gate.0.write();
}
fn read_other(gate: Res<GateO>, _other: Res<Other>) {
    gate.0.read();
}

/// Systems whose data access conflicts never overlap in the multi-threaded executor, including through a `ParamSet`
/// (whose access is the union of its members) and through resources.
#[test]
fn conflicting_systems_never_run_concurrently() {
    #[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
    struct Par;
    let mut world = World::new();
    world.init_resource::<GateA>();
    world.init_resource::<GateO>();
    world.init_resource::<Other>();
    let mut schedule = Schedule::new(Par);
    schedule.add_systems((
        write_a,
        write_a_via_set,
        read_a,
        read_a_filtered,
        write_other,
        read_other,
    ));
    for _ in 0..300 {
        schedule.run(&mut world);
    }
    assert_eq!(
        world
            .resource::<GateA>()
            .0
            .violations
            .load(Ordering::SeqCst),
        0,
        "component access overlapped"
    );
    assert_eq!(
        world
            .resource::<GateO>()
            .0
            .violations
            .load(Ordering::SeqCst),
        0,
        "resource access overlapped"
    );
}
