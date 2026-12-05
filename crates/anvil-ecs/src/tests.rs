//! Query archetype caching and required-component constructors (unsafe fn-pointer erasure).

use crate::prelude::*;
use alloc::vec::Vec;

#[derive(Component)]
struct A(u32);
#[derive(Component, Default)]
struct B;
#[derive(Component)]
struct C;

#[derive(Component, Default, PartialEq, Debug)]
struct Default0(u32);

fn seven() -> Default0 {
    Default0(7)
}

#[derive(Component)]
#[require(Default0, B)]
struct NeedsDefault;

#[derive(Component)]
#[require(Default0 = seven())]
struct NeedsCtor;

#[test]
fn query_sees_archetypes_created_after_the_state() {
    let mut world = World::new();
    world.spawn(A(1));
    let mut q = world.query::<&A>();
    assert_eq!(q.iter(&world).count(), 1);
    // New archetypes appear after the state has cached its matches.
    world.spawn((A(2), B));
    world.spawn((A(3), C));
    world.spawn((A(4), B, C));
    world.spawn(B);
    let mut sum: Vec<u32> = q.iter(&world).map(|a| a.0).collect();
    sum.sort_unstable();
    assert_eq!(sum, [1, 2, 3, 4]);
    let mut with_b = world.query_filtered::<&A, With<B>>();
    assert_eq!(with_b.iter(&world).count(), 2);
}

#[test]
fn query_follows_archetype_moves_and_despawns() {
    let mut world = World::new();
    let e = world.spawn(A(1)).id();
    let mut q = world.query_filtered::<&A, With<B>>();
    assert_eq!(q.iter(&world).count(), 0);
    world.entity_mut(e).insert(B);
    assert_eq!(q.iter(&world).count(), 1);
    world.entity_mut(e).remove::<B>();
    assert_eq!(q.iter(&world).count(), 0);
    world.entity_mut(e).insert(B);
    world.despawn(e);
    assert_eq!(q.iter(&world).count(), 0);
}

#[test]
fn required_components_use_default_and_explicit_constructor() {
    let mut world = World::new();
    let d = world.spawn(NeedsDefault).id();
    let c = world.spawn(NeedsCtor).id();
    assert_eq!(world.get::<Default0>(d), Some(&Default0(0)));
    assert!(world.get::<B>(d).is_some());
    assert_eq!(world.get::<Default0>(c), Some(&Default0(7)));
    // An explicitly supplied component wins over the required one.
    let e = world.spawn((NeedsCtor, Default0(9))).id();
    assert_eq!(world.get::<Default0>(e), Some(&Default0(9)));
    // Inserting later fills only what is missing.
    let f = world.spawn(B).id();
    world.entity_mut(f).insert(NeedsCtor);
    assert_eq!(world.get::<Default0>(f), Some(&Default0(7)));
}
