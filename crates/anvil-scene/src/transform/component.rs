use core::ops::Mul;

use crate::math::{Affine3A, Dir3, Mat3, Mat4, Quat, Vec3};

/// The entity's place relative to its parent (or the world, for a root): scale, then rotation, then translation.
///
/// Requires a [`GlobalTransform`], which [`TransformPlugin`](super::TransformPlugin) keeps current.
#[derive(Clone, Copy, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}
impl anvil_ecs::component::Component for Transform {
    fn register_required_components(
        _requiree: anvil_ecs::component::ComponentId,
        r: &mut anvil_ecs::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<GlobalTransform>(
            <GlobalTransform as ::core::default::Default>::default,
        );
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    #[inline]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::from_translation(Vec3::new(x, y, z))
    }

    #[inline]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            ..Self::IDENTITY
        }
    }

    #[inline]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            scale,
            ..Self::IDENTITY
        }
    }

    /// Splits `world_from_local` into scale, rotation and translation.
    #[inline]
    pub fn from_matrix(world_from_local: Mat4) -> Self {
        let (scale, rotation, translation) = world_from_local.to_scale_rotation_translation();
        Self {
            translation,
            rotation,
            scale,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    /// Turns so −Z points from the translation at `target`, `up` pointing up (a degenerate direction or `up`
    /// falls back to −Z / +Y).
    #[inline]
    #[must_use]
    pub fn looking_at(self, target: Vec3, up: impl TryInto<Dir3>) -> Self {
        let direction = target - self.translation;
        self.looking_to(direction, up)
    }

    /// Turns so −Z points along `direction`, `up` pointing up.
    #[inline]
    #[must_use]
    pub fn looking_to(mut self, direction: impl TryInto<Dir3>, up: impl TryInto<Dir3>) -> Self {
        let back = -direction.try_into().unwrap_or(Dir3::NEG_Z);
        let up = up.try_into().unwrap_or(Dir3::Y);
        let right = up
            .cross(back.into())
            .try_normalize()
            .unwrap_or_else(|| up.any_orthonormal_vector());
        let up = back.cross(right);
        self.rotation = Quat::from_mat3(&Mat3::from_cols(right, up, back.into()));
        self
    }

    #[inline]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from(self.compute_affine())
    }

    #[inline]
    pub fn compute_affine(&self) -> Affine3A {
        Affine3A::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    #[inline]
    pub fn right(&self) -> Dir3 {
        Dir3::new_unchecked(self.rotation * Vec3::X)
    }

    #[inline]
    pub fn up(&self) -> Dir3 {
        Dir3::new_unchecked(self.rotation * Vec3::Y)
    }

    #[inline]
    pub fn back(&self) -> Dir3 {
        Dir3::new_unchecked(self.rotation * Vec3::Z)
    }

    #[inline]
    pub fn forward(&self) -> Dir3 {
        -self.back()
    }

    /// The transform of a child with local transform `transform` under a parent with this one.
    #[inline]
    #[must_use]
    pub fn mul_transform(&self, transform: Self) -> Self {
        Self {
            translation: self.transform_point(transform.translation),
            rotation: self.rotation * transform.rotation,
            scale: self.scale * transform.scale,
        }
    }

    #[inline]
    pub fn transform_point(&self, point: Vec3) -> Vec3 {
        self.rotation * (self.scale * point) + self.translation
    }

    #[inline]
    pub fn transform_vector(&self, vector: Vec3) -> Vec3 {
        self.rotation * (self.scale * vector)
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<GlobalTransform> for Transform {
    #[inline]
    fn from(global: GlobalTransform) -> Self {
        global.compute_transform()
    }
}

impl Mul<Transform> for Transform {
    type Output = Transform;

    #[inline]
    fn mul(self, transform: Transform) -> Transform {
        self.mul_transform(transform)
    }
}

impl Mul<GlobalTransform> for Transform {
    type Output = GlobalTransform;

    #[inline]
    fn mul(self, global: GlobalTransform) -> GlobalTransform {
        GlobalTransform::from(self) * global
    }
}

impl Mul<Vec3> for Transform {
    type Output = Vec3;

    #[inline]
    fn mul(self, point: Vec3) -> Vec3 {
        self.transform_point(point)
    }
}

/// On an entity whose [`Transform`] and `ChildOf` never change after it spawns: propagation does not scan it for
/// changes, so it costs nothing per frame. The spawner writes its [`GlobalTransform`] with it (the world matrix its
/// [`Transform`] gives below its parents); it still follows an ancestor that moves, since the ancestor's subtree
/// pass places it.
pub struct StaticTransform;
anvil_ecs::components!(StaticTransform);

/// The entity's place in the world: [`Transform`] composed down its `ChildOf` chain by
/// [`TransformPlugin`](super::TransformPlugin), or written directly by systems that pose an entity themselves
/// (an entity a system poses itself carries only this).
#[derive(Clone, Copy, PartialEq)]
pub struct GlobalTransform(Affine3A);
impl anvil_ecs::component::Component for GlobalTransform {
    const HAS_SUMMARY_TICK: bool = true;
}

impl GlobalTransform {
    pub const IDENTITY: Self = Self(Affine3A::IDENTITY);

    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self(Affine3A::from_translation(translation))
    }

    #[inline]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from(self.0)
    }

    #[inline]
    pub fn affine(&self) -> Affine3A {
        self.0
    }

    #[inline]
    pub fn compute_transform(&self) -> Transform {
        let (scale, rotation, translation) = self.0.to_scale_rotation_translation();
        Transform {
            translation,
            rotation,
            scale,
        }
    }

    #[inline]
    pub fn to_scale_rotation_translation(&self) -> (Vec3, Quat, Vec3) {
        self.0.to_scale_rotation_translation()
    }

    #[inline]
    pub fn translation(&self) -> Vec3 {
        self.0.translation.into()
    }

    #[inline]
    pub fn rotation(&self) -> Quat {
        self.to_scale_rotation_translation().1
    }

    /// The axes' lengths, the X one negative when the matrix mirrors.
    #[inline]
    pub fn scale(&self) -> Vec3 {
        let m = &self.0.matrix3;
        Vec3::new(
            m.x_axis.length() * 1.0f32.copysign(m.determinant()),
            m.y_axis.length(),
            m.z_axis.length(),
        )
    }

    #[inline]
    pub fn right(&self) -> Dir3 {
        Dir3::new_unchecked((self.0.matrix3 * Vec3::X).normalize())
    }

    #[inline]
    pub fn up(&self) -> Dir3 {
        Dir3::new_unchecked((self.0.matrix3 * Vec3::Y).normalize())
    }

    #[inline]
    pub fn back(&self) -> Dir3 {
        Dir3::new_unchecked((self.0.matrix3 * Vec3::Z).normalize())
    }

    #[inline]
    pub fn forward(&self) -> Dir3 {
        -self.back()
    }

    #[inline]
    pub fn transform_point(&self, point: Vec3) -> Vec3 {
        self.0.transform_point3(point)
    }

    #[inline]
    pub fn transform_vector(&self, vector: Vec3) -> Vec3 {
        self.0.transform_vector3(vector)
    }

    #[inline]
    #[must_use]
    pub fn mul_transform(&self, transform: Transform) -> Self {
        Self(self.0 * transform.compute_affine())
    }
}

impl Default for GlobalTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Transform> for GlobalTransform {
    #[inline]
    fn from(transform: Transform) -> Self {
        Self(transform.compute_affine())
    }
}

impl From<Affine3A> for GlobalTransform {
    #[inline]
    fn from(affine: Affine3A) -> Self {
        Self(affine)
    }
}

impl From<Mat4> for GlobalTransform {
    #[inline]
    fn from(world_from_local: Mat4) -> Self {
        Self(Affine3A::from_mat4(world_from_local))
    }
}

impl Mul<GlobalTransform> for GlobalTransform {
    type Output = GlobalTransform;

    #[inline]
    fn mul(self, other: GlobalTransform) -> GlobalTransform {
        GlobalTransform(self.0 * other.0)
    }
}

impl Mul<Transform> for GlobalTransform {
    type Output = GlobalTransform;

    #[inline]
    fn mul(self, transform: Transform) -> GlobalTransform {
        self.mul_transform(transform)
    }
}

impl Mul<Vec3> for GlobalTransform {
    type Output = Vec3;

    #[inline]
    fn mul(self, point: Vec3) -> Vec3 {
        self.transform_point(point)
    }
}
