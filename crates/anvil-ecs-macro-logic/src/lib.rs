//! Reusable `anvil_ecs` macro logic. This enables defining derives that internally derive ECS traits
//! like `Component`.

#![allow(
    clippy::disallowed_types,
    reason = "proc-macro code runs on the host at build time; the game hashers do not apply"
)]
/// `Component` macro logic. The primary interface is [`DeriveComponent`](component::DeriveComponent).
pub mod component;

/// `MapEntities` macro logic.
pub mod map_entities;
