//! Query archetype caching and required-component constructors (unsafe fn-pointer erasure).

use crate::prelude::*;
use anvil_platform::slice::SliceSort as _;
use anvil_platform::vec::Vec;

struct A(u32);
crate::components!(A);
#[derive(Default)]
struct B;
crate::components!(B);
struct C;
crate::components!(C);

#[derive(Default, PartialEq)]
struct Default0(u32);
crate::components!(Default0);

fn seven() -> Default0 {
    Default0(7)
}

struct NeedsDefault;
impl crate::component::Component for NeedsDefault {
    fn register_required_components(
        _requiree: crate::component::ComponentId,
        r: &mut crate::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<Default0>(<Default0 as ::core::default::Default>::default);
        r.register_required::<B>(<B as ::core::default::Default>::default);
    }
}

struct NeedsCtor;
impl crate::component::Component for NeedsCtor {
    fn register_required_components(
        _requiree: crate::component::ComponentId,
        r: &mut crate::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<Default0>(seven);
    }
}

#[test_case]
fn query_sees_archetypes_created_after_the_state() {
    let mut world = World::new();
    world.spawn(A(1));
    let mut q = world.query::<&A>();
    assert!(q.iter(&world).count() == 1);
    world.spawn((A(2), B));
    world.spawn((A(3), C));
    world.spawn((A(4), B, C));
    world.spawn(B);
    let mut sum: Vec<u32> = q.iter(&world).map(|a| a.0).collect();
    sum.unstable_sort();
    assert!(sum == [1, 2, 3, 4]);
    let mut with_b = world.query_filtered::<&A, With<B>>();
    assert!(with_b.iter(&world).count() == 2);
}

#[test_case]
fn query_follows_archetype_moves_and_despawns() {
    let mut world = World::new();
    let e = world.spawn(A(1)).id();
    let mut q = world.query_filtered::<&A, With<B>>();
    assert!(q.iter(&world).count() == 0);
    world.entity_mut(e).insert(B);
    assert!(q.iter(&world).count() == 1);
    world.entity_mut(e).remove::<B>();
    assert!(q.iter(&world).count() == 0);
    world.entity_mut(e).insert(B);
    world.despawn(e);
    assert!(q.iter(&world).count() == 0);
}

#[test_case]
fn required_components_use_default_and_explicit_constructor() {
    let mut world = World::new();
    let d = world.spawn(NeedsDefault).id();
    let c = world.spawn(NeedsCtor).id();
    assert!((world.get::<Default0>(d)) == Some(&Default0(0)));
    assert!(world.get::<B>(d).is_some());
    assert!((world.get::<Default0>(c)) == Some(&Default0(7)));
    let e = world.spawn((NeedsCtor, Default0(9))).id();
    assert!((world.get::<Default0>(e)) == Some(&Default0(9)));
    let f = world.spawn(B).id();
    world.entity_mut(f).insert(NeedsCtor);
    assert!((world.get::<Default0>(f)) == Some(&Default0(7)));
}
