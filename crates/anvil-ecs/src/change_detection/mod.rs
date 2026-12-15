//! Types that detect when their internal data mutate.
//!
//! # Column summary ticks
//!
//! Every table column, and every sparse set's dense column, holds one summary tick
//! ([`Column::get_summary_tick`](crate::storage::Column::get_summary_tick)). For a component with
//! [`Component::HAS_SUMMARY_TICK`](crate::component::Component::HAS_SUMMARY_TICK) no row's added or changed tick
//! is newer than it. A row's added tick is never newer than its changed tick (every write of an added tick writes
//! the same changed tick), so the one summary bounds both. [`Added`](crate::query::Added) and
//! [`Changed`](crate::query::Changed) skip a whole table (a sparse-set component: every archetype) when the
//! summary is not newer than the system's `last_run` (see [`query`](crate::query) filters). A false skip
//! would silently drop rows, so every tick write keeps the bound:
//! - `Mut` / `MutUntyped` / `ResMut` [`set_changed`](DetectChangesMut::set_changed) (also `DerefMut`,
//!   `into_inner`, `as_mut`, `set_if_neq`) raises it to `this_run`. `bypass_change_detection` writes no tick.
//!   Resources have no summary (`None`), and neither has a query's `Mut` of a component without the flag
//!   (table or sparse set): that is the one write that skips the raise, so such a component's summary bounds
//!   nothing and its filters never read it.
//! - A new row (`Column::initialize`: spawn, insert, required components) raises it to the insert tick; the
//!   first row of an empty column sets it, as a new column starts at tick 0, which `raise` cannot compare
//!   with a present `2^31` or more ticks later.
//! - Insert over an existing component (`Column::replace`, `InsertMode::Replace`) raises it;
//!   `InsertMode::Keep` writes no tick.
//! - A row moved in by an archetype change (`Tables::move_row`) keeps its ticks: its changed tick is compared
//!   by age from the world's change tick read at the move (after the observers that ran before it) and set if
//!   newer; the first row of an empty column sets that present tick.
//! - `check_change_ticks` only makes row ticks newer (clamping) and sets the summary to the present tick when
//!   it is more than [`CHECK_TICK_THRESHOLD`] old.
//! - Code writing through the raw tick cells ([`ComponentTickCells`], `Column::get_*_ticks_slice`,
//!   `get_*_tick_unchecked`) must [`raise`](AtomicTick::raise) the summary itself.
//!
//! [`AtomicTick::raise`] compares by signed wrapping difference, so a write at a tick older than the summary
//! (an inserter's tick captured before observers ran at newer ticks) never lowers it. That is exact while the
//! summary is less than `2^31` ticks behind the write; the refresh keeps it within `CHECK_TICK_THRESHOLD` plus
//! the gap between checks (`Schedule::run` checks on every run). Queries read with the present tick as
//! `this_run`, so no row or summary tick is newer than it.
//!
//! The flag is per component because the raise is per write: one relaxed load and compare (plus a store the
//! first time a column is written in a tick, a cache line shared by `par_iter` workers once), which a query's
//! write loop cannot hoist. It pays for a component whose change filters run over many unchanged rows.

mod params;
mod tick;
mod traits;

pub use params::*;
pub use tick::*;
pub use traits::{DetectChanges, DetectChangesMut};

pub const CHECK_TICK_THRESHOLD: u32 = 518_400_000;

pub const MAX_CHANGE_AGE: u32 = u32::MAX - (2 * CHECK_TICK_THRESHOLD - 1);
