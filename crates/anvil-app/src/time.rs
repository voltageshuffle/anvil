//! The frame clocks: [`Time`], the simulation clock, and [`RealTime`], the wall clock. [`TimePlugin`] advances both once
//! per frame in `First`.
//!
//! [`RealTime`] counts what the machine's clock says. Its first frame has a zero delta; every later one is the time
//! since the previous update. [`Time`] follows it: the delta is capped at [`Time::set_max_delta`] (a hitch advances
//! the simulation by at most that much) and is zero while [`Time::pause`] holds it, with `elapsed` standing still; the
//! change applies from the next update.
//!
//! The message queues age on this clock: [`TimePlugin`] lets them swap once per [`MESSAGE_STEP`] of simulation time
//! (several frames at a high frame rate), and never while [`Time`] is paused. A message therefore stays readable
//! across a few frames, and a paused clock keeps the requests it was sent.
use anvil_appcore::{App, BeforeUpdate, First, Plugin};
use anvil_ecs::message::{MessageRegistry, ShouldUpdateMessages};
use anvil_ecs::prelude::*;
use anvil_platform::time::Duration;
use anvil_platform::time::Instant;

pub const MESSAGE_STEP: Duration = Duration::from_micros(15_625);

const DEFAULT_MAX_DELTA: Duration = Duration::from_millis(250);

/// The simulation clock: pausable, with a capped delta. What a system reads unless it must keep running while
/// [`Time`] is paused ([`RealTime`]).
pub struct Time {
    delta: Duration,
    delta_secs: f32,
    elapsed: Duration,
    max_delta: Duration,
    paused: bool,
}
anvil_ecs::resources!(Time);

impl Default for Time {
    fn default() -> Self {
        Self {
            delta: Duration::ZERO,
            delta_secs: 0.0,
            elapsed: Duration::ZERO,
            max_delta: DEFAULT_MAX_DELTA,
            paused: false,
        }
    }
}

impl Time {
    #[inline]
    pub fn delta(&self) -> Duration {
        self.delta
    }

    #[inline]
    pub fn delta_secs(&self) -> f32 {
        self.delta_secs
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    #[inline]
    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed.as_secs_f32()
    }

    #[inline]
    pub fn elapsed_secs_f64(&self) -> f64 {
        self.elapsed.as_secs_f64()
    }

    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    #[inline]
    pub fn pause(&mut self) {
        self.paused = true;
    }

    #[inline]
    pub fn unpause(&mut self) {
        self.paused = false;
    }

    /// The longest game time one update may advance; a longer frame loses the excess. Not zero.
    #[inline]
    pub fn set_max_delta(&mut self, max_delta: Duration) {
        self.max_delta = max_delta;
    }

    fn advance(&mut self, real_delta: Duration) {
        self.delta = if self.paused {
            Duration::ZERO
        } else {
            real_delta.min(self.max_delta)
        };
        self.delta_secs = self.delta.as_secs_f32();
        self.elapsed += self.delta;
    }
}

/// The wall clock: runs through pauses and is not capped. For what keeps moving while [`Time`] is paused (UI
/// animations, tooltip delays, toasts).
#[derive(Default)]
pub struct RealTime {
    delta: Duration,
    delta_secs: f32,
    elapsed: Duration,
    last_update: Option<Instant>,
    /// Every update advances by this much instead of by what the machine's clock says.
    step: Option<Duration>,
}
anvil_ecs::resources!(RealTime);

impl RealTime {
    #[inline]
    pub fn delta(&self) -> Duration {
        self.delta
    }

    #[inline]
    pub fn delta_secs(&self) -> f32 {
        self.delta_secs
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    #[inline]
    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed.as_secs_f32()
    }

    #[inline]
    pub fn elapsed_secs_f64(&self) -> f64 {
        self.elapsed.as_secs_f64()
    }

    /// From now on every update advances by `step` (the first one by nothing, as always), whatever the machine's
    /// clock says: a deterministic run.
    pub fn fix_step(&mut self, step: Duration) {
        self.step = Some(step);
    }

    fn update(&mut self) {
        let now = match self.step {
            None => Instant::now(),
            Some(step) => self.last_update.unwrap_or_else(Instant::now) + step,
        };
        if let Some(last) = self.last_update {
            self.delta = now.duration_since(last);
            self.delta_secs = self.delta.as_secs_f32();
            self.elapsed += self.delta;
        }
        self.last_update = Some(now);
    }
}

pub struct TimePlugin;

impl Plugin for TimePlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Time::default())
            .insert_resource(RealTime::default())
            .add_systems(First, tick)
            .add_systems(BeforeUpdate, release_message_swap);
        app.world_mut()
            .resource_mut::<MessageRegistry>()
            .should_update = ShouldUpdateMessages::Waiting;
    }
}

fn tick(mut real: ResMut<RealTime>, mut time: ResMut<Time>) {
    real.update();
    time.advance(real.delta);
}

/// Lets the queues swap once per [`MESSAGE_STEP`] of game time: the next frame's update system takes the signal.
fn release_message_swap(
    time: Res<Time>,
    mut registry: ResMut<MessageRegistry>,
    mut owed: Local<Duration>,
) {
    *owed += time.delta;
    while *owed >= MESSAGE_STEP {
        *owed -= MESSAGE_STEP;
        registry.should_update = ShouldUpdateMessages::Ready;
    }
}
