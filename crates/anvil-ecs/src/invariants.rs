//! Invariant tests for the parts of the trimmed fork that replaced or rewrote upstream code: the entity allocator,
//! storage under structural changes, change detection across tick wraparound, query filters and schedule ordering.

#![allow(
    clippy::needless_range_loop,
    reason = "the model tests index several parallel tables by system / entity number"
)]

use crate::change_detection::{CHECK_TICK_THRESHOLD, MAX_CHANGE_AGE, MutUntyped, Tick};
use crate::component::{Mutable, StorageType};
use crate::prelude::*;
use crate::query::QueryFilter;
use crate::schedule::{ScheduleConfigs, SystemSet};
use crate::system::ErasedSystem;
use anvil_platform::slice::SliceExt;
use anvil_platform::slice::SliceSort as _;
use anvil_platform::sync::atomic::{AtomicU32, Ordering};
use anvil_platform::{collections::SortedMap, vec, vec::Vec};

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

struct Val(u32);
crate::components!(Val);

#[test_case]
fn reused_indices_get_new_generations_and_stale_handles_stay_dead() {
    const N: u32 = 5000;
    let mut world = World::new();
    let old: Vec<Entity> = (0..N).map(|i| world.spawn(Val(i)).id()).collect();
    for e in &old {
        assert!(world.despawn(*e));
    }
    let new: Vec<Entity> = (0..N).map(|i| world.spawn(Val(N + i)).id()).collect();

    let mut by_index = SortedMap::new();
    for e in &new {
        assert!(by_index.insert(e.index_u32(), *e).is_none());
    }
    let mut reused = 0;
    for e in &old {
        assert!(world.get::<Val>(*e).is_none());
        assert!(world.get_entity(*e).is_err());
        assert!(!world.despawn(*e));
        if let Some(now) = by_index.get(&e.index_u32()) {
            reused += 1;
            assert!(now.generation().to_bits() == e.generation().to_bits() + 1);
        }
    }
    assert!(reused >= N - 128);
    for (i, e) in new.iter().enumerate() {
        assert!((world.get::<Val>(*e).unwrap().0) == (N + i as u32));
    }
    assert!(world.entities().count_spawned() == N);
}

#[test_case]
fn despawn_all_where_recycles_entity_indices() {
    const N: u32 = 600;
    let mut world = World::new();
    let old: Vec<Entity> = (0..N).map(|i| world.spawn(Val(i)).id()).collect();
    world.despawn_all_where::<&Val, ()>(|_| true);
    assert!(world.entities().count_spawned() == 0);
    let new: Vec<Entity> = (0..N).map(|i| world.spawn(Val(i)).id()).collect();
    for e in &new {
        assert!(!old.contains(e));
    }
    let reused = new
        .iter()
        .filter(|e| old.iter().any(|o| o.index() == e.index()))
        .count() as u32;
    assert!(reused >= N - 128);
}

struct Counted {
    slot: usize,
    counts: &'static [AtomicU32],
}

/// Per-slot drop counts of [`Counted`] (one test uses them, zeroing them per seed).
static COUNTS: [AtomicU32; 2000] = [const { AtomicU32::new(0) }; 2000];

impl Drop for Counted {
    fn drop(&mut self) {
        self.counts[self.slot].fetch_add(1, Ordering::Relaxed);
    }
}

struct Mark;
crate::components!(Mark);
struct T1(Counted);
crate::components!(T1);
struct T2(Counted);
crate::components!(T2);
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

#[test_case]
fn storage_matches_a_model_under_random_structural_changes() {
    for seed in 1..=30u64 {
        let mut rng = Lcg(seed * 982451653);
        // Components are `'static`: the drop counters are a static, zeroed per seed.
        let counts: &'static [AtomicU32] = &COUNTS;
        for c in counts {
            c.store(0, Ordering::Relaxed);
        }
        let mut alive: Vec<bool> = Vec::new();
        let mut world = World::new();
        let mut model: Vec<(Entity, Held)> = Vec::new();
        let mut dead: Vec<Entity> = Vec::new();
        let counted = |alive: &mut Vec<bool>| {
            alive.push(true);
            Counted {
                slot: alive.len() - 1,
                counts,
            }
        };
        for _ in 0..200 {
            match rng.next(18) {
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
                _ => {}
            }

            for (e, held) in &model {
                for kind in 0..KINDS {
                    assert!(slot_of(&world, *e, kind) == held[kind]);
                }
                assert!(world.get::<Mark>(*e).is_some());
            }
            for e in &dead {
                assert!(world.get_entity(*e).is_err());
            }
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
            got.unstable_sort();
            let want: Vec<_> = rows(&|h| h[0].is_some())
                .into_iter()
                .map(|(i, h)| (i, h[0].unwrap()))
                .collect();
            assert!(got == want);

            let mut q = world.query::<(Entity, &S1, &T2)>();
            let mut got: Vec<_> = q
                .iter(&world)
                .map(|(e, s, t)| (e.index_u32(), s.0.slot, t.0.slot))
                .collect();
            got.unstable_sort();
            let want: Vec<_> = rows(&|h| h[1].is_some() && h[2].is_some())
                .into_iter()
                .map(|(i, h)| (i, h[2].unwrap(), h[1].unwrap()))
                .collect();
            assert!(got == want);

            let mut q =
                world.query_filtered::<(Entity, &S2), (With<Mark>, Without<T2>, Without<S1>)>();
            let mut got: Vec<_> = q
                .iter(&world)
                .map(|(e, s)| (e.index_u32(), s.0.slot))
                .collect();
            got.unstable_sort();
            let want: Vec<_> = rows(&|h| h[3].is_some() && h[1].is_none() && h[2].is_none())
                .into_iter()
                .map(|(i, h)| (i, h[3].unwrap()))
                .collect();
            assert!(got == want);

            let mut q =
                world.query_filtered::<(Entity, Option<&S1>, Has<T1>, Has<S2>), With<Mark>>();
            let mut got: Vec<_> = q
                .iter(&world)
                .map(|(e, s, t, s2)| (e.index_u32(), s.map(|s| s.0.slot), t, s2))
                .collect();
            got.unstable_sort();
            let want: Vec<_> = rows(&|_| true)
                .into_iter()
                .map(|(i, h)| (i, h[2], h[0].is_some(), h[3].is_some()))
                .collect();
            assert!(got == want);

            let mut q = world.query_filtered::<Entity, (With<Mark>, Or<(With<T2>, With<S2>)>)>();
            let mut got: Vec<_> = q.iter(&world).map(|e| e.index_u32()).collect();
            got.unstable_sort();
            let want: Vec<_> = rows(&|h| h[1].is_some() || h[3].is_some())
                .into_iter()
                .map(|(i, _)| i)
                .collect();
            assert!(got == want);

            for slot in 0..alive.len() {
                let drops = counts[slot].load(Ordering::Relaxed);
                assert!(drops == u32::from(!alive[slot]));
            }
        }
        if seed % 2 == 0 {
            world.clear_all();
            for slot in 0..alive.len() {
                assert!(counts[slot].load(Ordering::Relaxed) == 1);
            }
        }
        drop(world);
        for slot in 0..alive.len() {
            assert!(counts[slot].load(Ordering::Relaxed) == 1);
        }
    }
}

struct A(u32);
impl crate::component::Component for A {
    const HAS_SUMMARY_TICK: bool = true;
}

struct S(#[expect(dead_code, reason = "only its presence and ticks matter")] u32);

impl Component for S {
    const STORAGE_TYPE: StorageType = StorageType::SparseSet;
    const HAS_SUMMARY_TICK: bool = true;
    type Mutability = Mutable;
}

#[derive(Default)]
struct Seen {
    added: Vec<u32>,
    changed: Vec<u32>,
}
crate::resources!(Seen);

fn see_added(q: Query<&A, Added<A>>, mut seen: ResMut<Seen>) {
    let mut v: Vec<u32> = q.iter().map(|a| a.0).collect();
    v.unstable_sort();
    seen.added = v;
}

fn see_changed(q: Query<&A, Changed<A>>, mut seen: ResMut<Seen>) {
    let mut v: Vec<u32> = q.iter().map(|a| a.0).collect();
    v.unstable_sort();
    seen.changed = v;
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Sched;
crate::schedule_labels!(Sched);

#[test_case]
fn change_detection_survives_tick_wraparound_and_the_check_pass() {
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
        assert!(seen.added == [round]);
        let mut changed = vec![world.get::<A>(first).unwrap().0, round];
        changed.unstable_sort();
        assert!(seen.changed == changed);
        schedule.run(&mut world);
        let seen = world.resource::<Seen>();
        assert!(seen.added.is_empty());
        assert!(seen.changed.is_empty());
    }
    assert!(world.change_tick().get() < u32::MAX / 2);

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
    for _ in 1..=7u32 {
        let now = world.change_tick().get().wrapping_add(STEP);
        world.change_tick = AtomicU32::new(now);
        assert!(world.check_change_ticks().is_some());
        world.last_change_tick = Tick::new(now.wrapping_sub(10));
        assert!(added_a.iter(&world).count() == 0);
        assert!(added_s.iter(&world).count() == 0);
    }
    let now = world.change_tick().get();
    assert!(now == 4);
    for ticks in [
        world.entity(table).get_change_ticks::<A>().unwrap(),
        world.entity(sparse).get_change_ticks::<S>().unwrap(),
    ] {
        assert!(now.wrapping_sub(ticks.added.get()) == MAX_CHANGE_AGE);
        assert!(ticks.added == ticks.changed);
    }
    world.spawn((A(1), S(1)));
    assert!(added_a.iter(&world).count() == 1);
    assert!(added_s.iter(&world).count() == 1);
}

// Summary-tick table skips (`QueryFilter::may_match`): each case writes a row tick the summary must cover,
// so a skip that wrongly fires drops the row from the results.

struct Ta(u32);
impl crate::component::Component for Ta {
    const HAS_SUMMARY_TICK: bool = true;
}

struct Tb(u32);
impl crate::component::Component for Tb {
    const HAS_SUMMARY_TICK: bool = true;
}

#[derive(Default)]
struct Hits([Vec<Entity>; 4]);
crate::resources!(Hits);

/// Records the query's entities in slot `N`, through `next` (the cursor), `count` (fold) and `is_empty`.
fn hits<const N: usize, F: QueryFilter + 'static>(q: Query<Entity, F>, mut hits: ResMut<Hits>) {
    let mut v: Vec<Entity> = Vec::new();
    for e in q.iter() {
        v.push(e);
    }
    assert!(q.iter().count() == v.len());
    assert!(q.is_empty() == v.is_empty());
    v.unstable_sort();
    hits.0[N] = v;
}

fn hits_world<M>(systems: impl IntoScheduleConfigs<ErasedSystem, M>) -> (World, Schedule) {
    let mut world = World::new();
    world.init_resource::<Hits>();
    let mut schedule = Schedule::new(Sched);
    schedule.add_systems(systems);
    (world, schedule)
}

fn run_hits(world: &mut World, schedule: &mut Schedule) -> [Vec<Entity>; 4] {
    schedule.run(world);
    world.resource::<Hits>().0.clone()
}

fn sorted<const K: usize>(mut v: [Entity; K]) -> Vec<Entity> {
    v.unstable_sort();
    v.to_vec()
}

#[test_case]
fn changed_sees_rows_moved_into_an_older_table() {
    // Slot 0 iterates tables (dense), slot 1 archetypes (`Without<S>` is sparse).
    let (mut world, mut s) =
        hits_world((hits::<0, Changed<Ta>>, hits::<1, (Changed<Ta>, Without<S>)>));
    let stay = world.spawn(Ta(0)).id();
    let mover = world.spawn((Ta(1), Tb(1))).id();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == sorted([stay, mover]));
    assert!(r[1] == r[0]);
    assert!(run_hits(&mut world, &mut s)[0].is_empty());

    // Removal: `mover` brings a tick newer than everything in {Ta}.
    world.get_mut::<Ta>(mover).unwrap().0 = 2;
    world.entity_mut(mover).remove::<Tb>();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [mover]);
    assert!(r[1] == [mover]);
    assert!(run_hits(&mut world, &mut s)[0].is_empty());

    // Insertion: {Ta, Tb} still holds a row, so its summary is old when `stay` arrives.
    let other = world.spawn((Ta(3), Tb(3))).id();
    assert!(run_hits(&mut world, &mut s)[0] == [other]);
    world.get_mut::<Ta>(stay).unwrap().0 = 4;
    world.entity_mut(stay).insert(Tb(4));
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [stay]);
    assert!(r[1] == [stay]);
    assert!(run_hits(&mut world, &mut s)[1].is_empty());
}

#[test_case]
fn insert_over_an_existing_component_is_changed_not_added() {
    let (mut world, mut s) = hits_world((hits::<0, Changed<Ta>>, hits::<1, Added<Ta>>));
    let a = world.spawn(Ta(0)).id();
    let b = world.spawn(Ta(1)).id();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == sorted([a, b]));
    assert!(r[1] == sorted([a, b]));
    let r = run_hits(&mut world, &mut s);
    assert!(r[0].is_empty() && r[1].is_empty());

    world.entity_mut(a).insert(Ta(5));
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [a]);
    assert!(r[1].is_empty());

    let c = world.spawn(Ta(2)).id();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [c]);
    assert!(r[1] == [c]);

    // A changed (not added) row keeps `Added` off; untyped `set_changed` raises the summary too.
    let mut untyped: MutUntyped = world.get_mut::<Ta>(b).unwrap().into();
    untyped.set_changed();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [b]);
    assert!(r[1].is_empty());
    let r = run_hits(&mut world, &mut s);
    assert!(r[0].is_empty() && r[1].is_empty());
}

#[test_case]
fn or_skips_a_table_only_when_every_applicable_arm_does() {
    let (mut world, mut s) = hits_world((
        hits::<0, Or<(Changed<Ta>, Changed<Tb>)>>,
        hits::<1, (Changed<Ta>, Changed<Tb>)>,
        hits::<2, Or<(Added<Tb>, Changed<Ta>)>>,
    ));
    let ab = world.spawn((Ta(0), Tb(0))).id();
    let a = world.spawn(Ta(0)).id();
    let b = world.spawn(Tb(0)).id();
    run_hits(&mut world, &mut s);
    let r = run_hits(&mut world, &mut s);
    assert!(r.iter().all(Vec::is_empty));

    world.get_mut::<Tb>(ab).unwrap().0 = 1;
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [ab]);
    assert!(r[1].is_empty());
    assert!(r[2].is_empty());

    // {Tb} has no `Ta` column: the `Changed<Ta>` arm does not apply and must not block it.
    world.get_mut::<Tb>(b).unwrap().0 = 1;
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [b]);
    assert!(r[2].is_empty());

    world.get_mut::<Ta>(a).unwrap().0 = 1;
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [a]);
    assert!(r[1].is_empty());
    assert!(r[2] == [a]);

    world.get_mut::<Ta>(ab).unwrap().0 = 2;
    world.get_mut::<Tb>(ab).unwrap().0 = 2;
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [ab]);
    assert!(r[1] == [ab]);
    assert!(r[2] == [ab]);

    let new_b = world.spawn(Tb(9)).id();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [new_b]);
    assert!(r[2] == [new_b]);
    let r = run_hits(&mut world, &mut s);
    assert!(r.iter().all(Vec::is_empty));
}

#[test_case]
fn sparse_set_summary_covers_every_archetype() {
    let (mut world, mut s) = hits_world((hits::<0, Changed<S>>, hits::<1, Added<S>>));
    let lone = world.spawn(S(0)).id();
    let with_ta = world.spawn((Ta(0), S(0))).id();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == sorted([lone, with_ta]));
    let r = run_hits(&mut world, &mut s);
    assert!(r[0].is_empty() && r[1].is_empty());

    world.get_mut::<S>(with_ta).unwrap();
    assert!(run_hits(&mut world, &mut s)[0].is_empty());
    world.get_mut::<S>(with_ta).unwrap().set_changed();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [with_ta]);
    assert!(r[1].is_empty());

    world.entity_mut(lone).insert(S(1));
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [lone]);
    assert!(r[1].is_empty());

    let late = world.spawn((Ta(1), S(2))).id();
    let r = run_hits(&mut world, &mut s);
    assert!(r[0] == [late]);
    assert!(r[1] == [late]);
    assert!(run_hits(&mut world, &mut s)[0].is_empty());
}

/// Sets numbered at run time: the number is the variant of the set type's id.
macro_rules! numbered_sets {
    ($($name:ident),*) => {$(
        struct $name(u32);

        impl SystemSet for $name {
            fn set_id(&self) -> u32 {
                crate::label::register_set(
                    core::any::TypeId::of::<Self>(),
                    self.0,
                    stringify!($name),
                )
            }
        }
    )*};
}

numbered_sets!(Node, Group, Super);

struct Tag(u32);
crate::components!(Tag);

struct Trace {
    clock: AtomicU32,
    start: Vec<AtomicU32>,
    end: Vec<AtomicU32>,
    work: Vec<AtomicU32>,
    seen: Vec<AtomicU32>,
}
crate::resources!(Trace);

fn begin(trace: &Trace, id: usize, tags: &Query<&Tag>) {
    trace.start[id].store(
        trace.clock.fetch_add(1, Ordering::SeqCst) + 1,
        Ordering::SeqCst,
    );
    let mask = tags.iter().fold(0u32, |mask, tag| mask | 1 << tag.0);
    trace.seen[id].store(mask, Ordering::SeqCst);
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

fn record_plain(id: u32) -> impl FnMut(Query<&Tag>, Res<Trace>) {
    move |tags: Query<&Tag>, trace: Res<Trace>| {
        begin(&trace, id as usize, &tags);
        finish(&trace, id as usize);
    }
}

fn record_deferred(id: u32) -> impl FnMut(Commands, Query<&Tag>, Res<Trace>) {
    move |mut commands: Commands, tags: Query<&Tag>, trace: Res<Trace>| {
        begin(&trace, id as usize, &tags);
        commands.spawn(Tag(id));
        finish(&trace, id as usize);
    }
}

fn record(id: u32, deferred: bool) -> ScheduleConfigs<ErasedSystem> {
    if deferred {
        record_deferred(id).into_configs()
    } else {
        record_plain(id).into_configs()
    }
}

fn order_after(schedule: &mut Schedule, later: (bool, u32), earlier: (bool, u32)) {
    match (later, earlier) {
        ((false, l), (false, e)) => schedule.configure_sets(Group(l).after(Group(e))),
        ((true, l), (true, e)) => schedule.configure_sets(Super(l).after(Super(e))),
        _ => unreachable!(),
    };
}

#[test_case]
fn random_set_graphs_order_skip_and_flush() {
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct Dag;
    crate::schedule_labels!(Dag);

    {
        for seed in 1..=60u64 {
            let mut rng = Lcg(seed * 15485863);
            let n = 4 + rng.next(12) as usize;
            let groups = 2 + rng.next(6);
            let half = groups / 2; // Super(0) holds groups[..half], Super(1) the rest.
            let super_of = |g: u32| u32::from(g >= half);
            let mut schedule = Schedule::new(Dag);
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
            for _ in 0..3 {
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
                    assert!((end[i] == 0) == skipped[i]);
                    if skipped[i] {
                        continue;
                    }
                    for j in 0..n {
                        if skipped[j] {
                            continue;
                        }
                        let sees = seen[i] >> j & 1 == 1;
                        if before[j][i] {
                            assert!(end[j] < start[i]);
                            assert!(sees == has_cmd[j]);
                        } else if before[i][j] || i == j {
                            assert!(!sees);
                        }
                    }
                }
                let mut tags = world.query_filtered::<Entity, With<Tag>>();
                let all: Vec<Entity> = tags.iter(&world).collect();
                for e in all {
                    world.despawn(e);
                }
            }
        }
    }
}
