//! C types: the integer aliases for x86-64 Linux (LP64) and Windows (LLP64), `c_void`, and `CStr` (the type of
//! `c"..."` literals).
#![allow(non_camel_case_types)]

pub type c_char = i8;
pub type c_int = i32;
pub type c_uint = u32;
#[cfg(windows)]
pub type c_long = i32;
#[cfg(windows)]
pub type c_ulong = u32;
#[cfg(not(windows))]
pub type c_long = i64;
#[cfg(not(windows))]
pub type c_ulong = u64;

/// C's `void`, as the pointee of `*mut c_void`.
#[lang = "c_void"]
#[repr(u8)]
pub enum c_void {
    #[doc(hidden)]
    __Variant1,
    #[doc(hidden)]
    __Variant2,
}

/// A NUL-terminated byte string (no interior NUL).
#[lang = "CStr"]
#[repr(transparent)]
pub struct CStr {
    inner: [c_char],
}

impl CStr {
    /// # Safety
    /// `ptr` points at a NUL-terminated string that outlives `'a`.
    #[inline(always)]
    pub unsafe fn from_ptr<'a>(ptr: *const c_char) -> &'a CStr {
        // SAFETY: caller; `strlen` stops at the NUL.
        unsafe {
            let len = strlen(ptr);
            Self::from_bytes_with_nul_unchecked(crate::slice::from_raw_parts(
                ptr as *const u8,
                len + 1,
            ))
        }
    }
    /// # Safety
    /// `bytes` ends in its only NUL.
    #[inline(always)]
    pub const unsafe fn from_bytes_with_nul_unchecked(bytes: &[u8]) -> &CStr {
        // SAFETY: `CStr` is a transparent `[c_char]`, same layout as `[u8]`.
        unsafe { &*(bytes as *const [u8] as *const CStr) }
    }
    /// `bytes` up to and including its first NUL; `Err` if it has none. (`Result` with a zero-sized error is as
    /// small as an `Option`.)
    #[inline]
    pub const fn from_bytes_until_nul(bytes: &[u8]) -> Result<&CStr, FromBytesUntilNulError> {
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == 0 {
                // SAFETY: `bytes[..=i]` ends in its first NUL.
                return Ok(unsafe { Self::from_bytes_with_nul_unchecked(bytes.split_at(i + 1).0) });
            }
            i += 1;
        }
        Err(FromBytesUntilNulError(()))
    }
    /// `bytes` if it ends in its only NUL.
    #[inline]
    pub const fn from_bytes_with_nul(bytes: &[u8]) -> Result<&CStr, FromBytesWithNulError> {
        match Self::from_bytes_until_nul(bytes) {
            Ok(c) if c.inner.len() == bytes.len() => Ok(c),
            _ => Err(FromBytesWithNulError(())),
        }
    }
    #[inline(always)]
    pub const fn as_ptr(&self) -> *const c_char {
        &self.inner as *const [c_char] as *const c_char
    }
    /// The bytes without the NUL.
    #[inline(always)]
    pub const fn to_bytes(&self) -> &[u8] {
        // SAFETY: `[c_char]` has `[u8]`'s layout; there is at least the NUL.
        unsafe { crate::slice::from_raw_parts(self.as_ptr() as *const u8, self.inner.len() - 1) }
    }
    /// The bytes as text, if they are UTF-8.
    #[inline(always)]
    pub fn to_str(&self) -> Option<&str> {
        crate::utf8::str(self.to_bytes())
    }
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.inner.len() == 1
    }
}
/// No NUL in the bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FromBytesUntilNulError(());
/// No NUL at the end, or one before it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FromBytesWithNulError(());

impl PartialEq for CStr {
    #[inline(always)]
    fn eq(&self, other: &CStr) -> bool {
        self.to_bytes() == other.to_bytes()
    }
}
impl Eq for CStr {}
impl AsRef<CStr> for CStr {
    #[inline(always)]
    fn as_ref(&self) -> &CStr {
        self
    }
}

/// Length up to the NUL.
///
/// # Safety
/// `p` points at a NUL-terminated string.
#[inline(always)]
unsafe fn strlen(p: *const c_char) -> usize {
    let mut n = 0;
    // SAFETY: caller; stops at the NUL.
    while unsafe { *p.add(n) } != 0 {
        n += 1;
    }
    n
}
