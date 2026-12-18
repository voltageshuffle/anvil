//! The float functions LLVM calls by name: `fmod` / `fmodf` for a float `%` (the kernels are `core::num::fmod`),
//! and `__powisf2` / `__powidf2` for `powi` with an exponent not known at compile time.

// Hidden for the same reason as the memory functions (`mem`): glibc's libm keeps its own.
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".hidden fmod",
    ".hidden fmodf",
    ".hidden __powisf2",
    ".hidden __powidf2"
);

#[unsafe(no_mangle)]
extern "C" fn fmod(x: f64, y: f64) -> f64 {
    core::num::fmod::fmod_f64(x, y)
}

#[unsafe(no_mangle)]
extern "C" fn fmodf(x: f32, y: f32) -> f32 {
    core::num::fmod::fmod_f32(x, y)
}

macro_rules! powi {
    ($name:ident, $t:ty) => {
        /// `a^b` by squaring, as compiler-rt computes it: one multiply per exponent bit (and one per set bit), the
        /// reciprocal at the end for a negative exponent. Not correctly rounded, as `powi` promises nothing more.
        #[unsafe(no_mangle)]
        extern "C" fn $name(a: $t, b: i32) -> $t {
            let mut n = b.unsigned_abs();
            let mut base = a;
            let mut r: $t = 1.0;
            while n != 0 {
                if n & 1 != 0 {
                    r *= base;
                }
                base *= base;
                n >>= 1;
            }
            if b < 0 { 1.0 / r } else { r }
        }
    };
}
powi!(__powisf2, f32);
powi!(__powidf2, f64);
