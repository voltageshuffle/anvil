//! Types that detect when their internal data mutate.

mod params;
mod tick;
mod traits;

pub use params::*;
pub use tick::*;
pub use traits::{DetectChanges, DetectChangesMut};

pub const CHECK_TICK_THRESHOLD: u32 = 518_400_000;

pub const MAX_CHANGE_AGE: u32 = u32::MAX - (2 * CHECK_TICK_THRESHOLD - 1);
