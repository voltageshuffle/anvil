//! Where things are: [`Transform`] (local) and [`GlobalTransform`] (world), and [`TransformPlugin`], which keeps
//! the second current.
//!
//! Only what the game's systems call is here: the constructors, accessors and operators, named as in the usual ECS transform API. One
//! propagation system assumes our world: most entities (level scenery) never move, a level's objects hang under
//! one root, and a character's skeleton joints carry only a [`GlobalTransform`] that the pose systems write, so:
//! - one parallel scan finds what changed (a [`Transform`] or a `ChildOf`) or lost its `ChildOf`; no dirty bits
//!   are kept on the entities or marked up the hierarchy; entities marked [`StaticTransform`] are left out of the
//!   scan (their spawner placed them), which keeps the scenery's archetypes out of the per-frame work;
//! - a changed entity is placed from its parent's current [`GlobalTransform`], and everything below it after it;
//!   a changed entity under a changed ancestor is left to that ancestor, and an unchanged tree is never visited;
//! - an entity is placed only if every ancestor has a [`Transform`] and a [`GlobalTransform`]; an entity below a
//!   joint (no [`Transform`]) is placed by whoever poses the joint;
//! - a [`GlobalTransform`] is expected to arrive with its [`Transform`] (the required component), not alone later.
//!
//! The hierarchy itself (`ChildOf` / `Children`) is `anvil_ecs`'s.

mod component;
mod propagate;

pub use component::{GlobalTransform, StaticTransform, Transform};
pub use propagate::{TransformPlugin, TransformSystems};

pub mod prelude {
    pub use super::{
        GlobalTransform, StaticTransform, Transform, TransformPlugin, TransformSystems,
    };
}
