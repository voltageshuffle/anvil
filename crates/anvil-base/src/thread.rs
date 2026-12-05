//! Provides `sleep` for all platforms.
//!
//! ANVIL-PATCH: `sleep` is `anvil_platform::time::sleep` on every target (upstream spins without `std`).

pub use anvil_platform::time::sleep;
