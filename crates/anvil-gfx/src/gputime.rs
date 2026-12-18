//! Per-stage GPU times from timestamp queries, logged once a second (dev builds).
//!
//! [`GpuTimes::mark`] writes a timestamp where a stage of the frame encoder starts; a stage's time is
//! the gap to the next mark (or [`GpuTimes::end`]), so a stage that recorded nothing reads ~0. The gpu layer keeps
//! the ticks per frame slot: [`GpuTimes::collect`] reads those of the frame that last used the slot
//! (labels kept per slot alike) at the start of a frame, never stalling it. A mark belongs to the frame's primary
//! encoder or a pass on it, never to a pass recorded into a [`gpu::Secondary`] (its timestamps would not be written).

use core::ffi::CStr;

use anvil_platform::collections::ArrayVec;
use anvil_platform::fmt;
use anvil_platform::fmt::Fixed;
use anvil_platform::string::String;
use anvil_platform::vec::Vec;

use anvil_platform::log::{info, warn};
use anvil_platform::time::Instant;

use super::gpu;

const SLOTS: usize = 64;

pub struct GpuTimes {
    labels: [ArrayVec<&'static CStr, SLOTS>; gpu::FRAMES],
    slot: usize,
    period_ns: f32,
    sums: Vec<(&'static str, f64)>,
    frames: u32,
    since: Instant,
    /// The whole-frame GPU time (first to last mark, ms) of the latest frame [`Self::collect`] read; `None`
    /// when that slot had no complete ticks.
    pub last_total_ms: Option<f32>,
}

impl GpuTimes {
    pub fn new(gfx: &gpu::Device, surface: &mut gpu::Surface) -> Option<Self> {
        if !gfx.supports_timestamps() {
            warn!("gputime: this device has no timestamp queries");
            return None;
        }
        surface.set_timestamps(true);
        Some(Self {
            labels: core::array::from_fn(|_| ArrayVec::new()),
            slot: 0,
            period_ns: gfx.timestamp_period(),
            sums: Vec::new(),
            frames: 0,
            since: Instant::now(),
            last_total_ms: None,
        })
    }

    fn add(sums: &mut Vec<(&'static str, f64)>, label: &'static str, ms: f64) {
        match sums.iter_mut().find(|(l, _)| *l == label) {
            Some((_, sum)) => *sum += ms,
            None => sums.push((label, ms)),
        }
    }

    pub fn collect(&mut self, frame: &gpu::Frame) {
        let ticks = frame.timestamps();
        self.last_total_ms = None;
        let labels = &self.labels[frame.slot];
        let n = ticks.len().min(labels.len());
        if n >= 2 {
            let period = f64::from(self.period_ns);
            let ms_of = |a: u64, b: u64| b.saturating_sub(a) as f64 * period * 1e-6;
            for i in 1..n {
                let label = labels[i - 1].to_str().unwrap();
                Self::add(&mut self.sums, label, ms_of(ticks[i - 1], ticks[i]));
            }
            let total = ms_of(ticks[0], ticks[n - 1]);
            Self::add(&mut self.sums, "TOTAL", total);
            self.last_total_ms = Some(total as f32);
            self.frames += 1;
        }
        if self.since.elapsed().as_secs_f32() >= 1.0 && self.frames > 0 {
            let n = f64::from(self.frames);
            let mut line = String::new();
            for (label, sum) in &self.sums {
                if sum / n >= 0.005 {
                    fmt!(line, " ", label, " ", Fixed(sum / n, 2));
                }
            }
            info!("gpu ms/frame over ", self.frames, " frames:", line);
            self.sums.clear();
            self.frames = 0;
            self.since = Instant::now();
        }
    }

    pub fn begin(&mut self, frame: &gpu::Frame) {
        self.slot = frame.slot;
        self.labels[self.slot].clear();
    }

    /// Starts the stage `label`.
    pub fn mark(&mut self, encoder: &mut gpu::CommandEncoder, label: &'static CStr) {
        let labels = &mut self.labels[self.slot];
        if labels.len() < SLOTS {
            encoder.write_timestamp(labels.len() as u32);
            labels.push(label);
        }
    }

    /// [`Self::mark`] between two draws of a render pass on the primary encoder (never a [`gpu::Secondary`]'s).
    pub fn mark_pass(&mut self, pass: &mut gpu::RenderPass<'_>, label: &'static CStr) {
        let labels = &mut self.labels[self.slot];
        if labels.len() < SLOTS {
            pass.write_timestamp(labels.len() as u32);
            labels.push(label);
        }
    }

    /// Ends the frame's last stage.
    pub fn end(&mut self, encoder: &mut gpu::CommandEncoder) {
        self.mark(encoder, c"end");
    }
}
