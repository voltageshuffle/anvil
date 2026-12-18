//! `Hash`, `Hasher`, `BuildHasher` (the hash tables are `anvil_platform::collections`; the hashers there).

/// A value that feeds itself to a `Hasher`.
pub trait Hash {
    fn hash<H: Hasher>(&self, state: &mut H);
    #[inline(always)]
    fn hash_slice<H: Hasher>(data: &[Self], state: &mut H)
    where
        Self: Sized,
    {
        let mut i = 0;
        while i < data.len() {
            data[i].hash(state);
            i += 1;
        }
    }
}

/// The `Hash` derive, apart from the trait so the prelude can export the macro alone.
pub mod macros {
    /// `derive(Hash)`.
    #[rustc_builtin_macro]
    pub macro Hash($item:item) {
        /* compiler built-in */
    }
}
pub use macros::Hash;

/// A streaming hash function.
pub trait Hasher {
    fn finish(&self) -> u64;
    fn write(&mut self, bytes: &[u8]);
    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.write(&[i])
    }
    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.write(&i.to_ne_bytes())
    }
    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.write(&i.to_ne_bytes())
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.write(&i.to_ne_bytes())
    }
    #[inline(always)]
    fn write_u128(&mut self, i: u128) {
        self.write(&i.to_ne_bytes())
    }
    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.write(&i.to_ne_bytes())
    }
    #[inline(always)]
    fn write_i8(&mut self, i: i8) {
        self.write_u8(i as u8)
    }
    #[inline(always)]
    fn write_i16(&mut self, i: i16) {
        self.write_u16(i as u16)
    }
    #[inline(always)]
    fn write_i32(&mut self, i: i32) {
        self.write_u32(i as u32)
    }
    #[inline(always)]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64)
    }
    #[inline(always)]
    fn write_i128(&mut self, i: i128) {
        self.write_u128(i as u128)
    }
    #[inline(always)]
    fn write_isize(&mut self, i: isize) {
        self.write_usize(i as usize)
    }
    /// A length prefix (slices and strings hash their length first).
    #[inline(always)]
    fn write_length_prefix(&mut self, len: usize) {
        self.write_usize(len)
    }
    /// The end of a `str` (so `("ab", "c")` and `("a", "bc")` differ).
    #[inline(always)]
    fn write_str(&mut self, s: &str) {
        self.write(s.as_bytes());
        self.write_u8(0xff);
    }
}
impl<H: Hasher + ?Sized> Hasher for &mut H {
    #[inline(always)]
    fn finish(&self) -> u64 {
        (**self).finish()
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        (**self).write(bytes)
    }
    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        (**self).write_u8(i)
    }
    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        (**self).write_u16(i)
    }
    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        (**self).write_u32(i)
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        (**self).write_u64(i)
    }
    #[inline(always)]
    fn write_u128(&mut self, i: u128) {
        (**self).write_u128(i)
    }
    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        (**self).write_usize(i)
    }
    #[inline(always)]
    fn write_length_prefix(&mut self, len: usize) {
        (**self).write_length_prefix(len)
    }
    #[inline(always)]
    fn write_str(&mut self, s: &str) {
        (**self).write_str(s)
    }
}

/// Builds hashers for a table.
pub trait BuildHasher {
    type Hasher: Hasher;
    fn build_hasher(&self) -> Self::Hasher;
    #[inline(always)]
    fn hash_one<T: Hash>(&self, x: T) -> u64
    where
        Self: Sized,
    {
        let mut hasher = self.build_hasher();
        x.hash(&mut hasher);
        hasher.finish()
    }
}

macro_rules! hash_int {
    ($($t:ty => $w:ident),*) => {$(
        impl Hash for $t {
            #[inline(always)]
            fn hash<H: Hasher>(&self, state: &mut H) { state.$w(*self) }
            /// One `write` of the whole slice's bytes (no per-element calls).
            #[inline(always)]
            fn hash_slice<H: Hasher>(data: &[$t], state: &mut H) {
                // SAFETY: an integer slice is plain bytes.
                let bytes = unsafe {
                    crate::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * crate::mem::size_of::<$t>())
                };
                state.write(bytes)
            }
        }
    )*};
}
hash_int!(u8 => write_u8, u16 => write_u16, u32 => write_u32, u64 => write_u64, u128 => write_u128,
    usize => write_usize, i8 => write_i8, i16 => write_i16, i32 => write_i32, i64 => write_i64,
    i128 => write_i128, isize => write_isize);
impl Hash for bool {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u8(*self as u8)
    }
}
impl Hash for char {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u32(*self as u32)
    }
}
impl Hash for str {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_str(self)
    }
}
impl Hash for () {
    #[inline(always)]
    fn hash<H: Hasher>(&self, _: &mut H) {}
}
impl Hash for ! {
    #[inline(always)]
    fn hash<H: Hasher>(&self, _: &mut H) {
        *self
    }
}
impl<T: Hash> Hash for [T] {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_length_prefix(self.len());
        Hash::hash_slice(self, state)
    }
}
impl<T: Hash, const N: usize> Hash for [T; N] {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        Hash::hash(&self[..], state)
    }
}
impl<T: ?Sized + Hash> Hash for &T {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state)
    }
}
impl<T: ?Sized + Hash> Hash for &mut T {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state)
    }
}
/// The address (and metadata).
impl<T: ?Sized> Hash for *const T {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize((*self as *const ()).addr())
    }
}
impl<T: ?Sized> Hash for *mut T {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize((*self as *const ()).addr())
    }
}
macro_rules! tuple_hash {
    ($(($($T:ident $i:tt),+))*) => {$(
        impl<$($T: Hash),+> Hash for ($($T,)+) {
            #[inline(always)]
            fn hash<HS: Hasher>(&self, state: &mut HS) { $(self.$i.hash(state);)+ }
        }
    )*};
}
tuple_hash! {
    (A 0)
    (A 0, B 1)
    (A 0, B 1, C 2)
    (A 0, B 1, C 2, D 3)
    (A 0, B 1, C 2, D 3, E 4)
    (A 0, B 1, C 2, D 3, E 4, F 5)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11)
}
