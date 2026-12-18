//! `TypeId`: a type's identity, compared and hashed as one 128-bit value (the ECS keys components by it).

/// A unique id for a `'static` type: a 128-bit hash. The compiler's `type_id` writes it as an array of pointers
/// (const evaluation keeps the type in their provenance), so that is the field; at run time the two words are
/// plain hash bits, read as `u64`s.
#[derive(Clone, Copy)]
#[lang = "type_id"]
pub struct TypeId {
    data: [*const (); 2],
}
impl TypeId {
    #[inline(always)]
    fn words(&self) -> (u64, u64) {
        // SAFETY: two pointer-sized words of hash bits.
        unsafe { crate::mem::transmute::<[*const (); 2], (u64, u64)>(self.data) }
    }
}
impl PartialEq for TypeId {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.words() == other.words()
    }
}
impl Eq for TypeId {}
impl PartialOrd for TypeId {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<crate::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TypeId {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> crate::cmp::Ordering {
        self.words().cmp(&other.words())
    }
}
/// The low half is already a well-mixed hash: one write.
impl crate::hash::Hash for TypeId {
    #[inline(always)]
    fn hash<H: crate::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.words().0)
    }
}
// SAFETY: hash bits, never dereferenced.
unsafe impl Send for TypeId {}
// SAFETY: as above.
unsafe impl Sync for TypeId {}
impl TypeId {
    #[inline(always)]
    pub const fn of<T: ?Sized + 'static>() -> TypeId {
        const { crate::intrinsics::type_id::<T>() }
    }
}
/// Types with a `TypeId` (every `'static` type; the ECS uses it as a bound).
pub trait Any: 'static {
    fn type_id(&self) -> TypeId;
}
impl<T: 'static + ?Sized> Any for T {
    #[inline(always)]
    fn type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }
}
/// The type's name (diagnostics only).
#[inline(always)]
pub const fn type_name<T: ?Sized>() -> &'static str {
    const { crate::intrinsics::type_name::<T>() }
}
