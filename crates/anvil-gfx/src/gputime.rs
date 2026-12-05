//! `ANVIL_GPU_TIMES`: per-stage GPU times from timestamp queries, logged once a second (dev builds).
//!
//! [`GpuTimes::mark`] writes a timestamp between two stages of the frame encoder; a stage's time is
//! the gap since the previous mark, so a stage that recorded nothing reads ~0. The gpu layer keeps
//! the ticks per frame slot: [`GpuTimes::collect`] reads those of the frame that last used the slot
//! (labels kept per slot alike) at the start of a frame, never stalling it.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use anvil_platform::time::Instant;
use log::{info, warn};

use super::device::{GfxDevice, GfxSurface};
use super::gpu;

const SLOTS: usize = 64;

pub struct GpuTimes {
    labels: [Vec<&'static str>; 2],
    slot: usize,
    period_ns: f32,
    sums: Vec<(&'static str, f64)>,
    frames: u32,
    since: Instant,
}

impl GpuTimes {
    pub fn new(gfx: &GfxDevice, surface: &mut GfxSurface) -> Option<Self> {
        if !gfx.device.supports_timestamps() {
            warn!("ANVIL_GPU_TIMES: this device has no timestamp queries");
            return None;
        }
        surface.surface.set_timestamps(true);
        Some(Self {
            labels: [Vec::new(), Vec::new()],
            slot: 0,
            period_ns: gfx.device.timestamp_period(),
            sums: Vec::new(),
            frames: 0,
            since: Instant::now(),
        })
    }

    fn add(&mut self, label: &'static str, ms: f64) {
        match self.sums.iter_mut().find(|(l, _)| *l == label) {
            Some((_, sum)) => *sum += ms,
            None => self.sums.push((label, ms)),
        }
    }

    pub fn collect(&mut self, frame: &gpu::Frame) {
        let ticks = frame.timestamps();
        let labels = core::mem::take(&mut self.labels[frame.slot]);
        let n = ticks.len().min(labels.len());
        if n >= 2 {
            let period = f64::from(self.period_ns);
            let ms_of = |a: u64, b: u64| b.saturating_sub(a) as f64 * period * 1e-6;
            for i in 1..n {
                self.add(labels[i], ms_of(ticks[i - 1], ticks[i]));
            }
            self.add("TOTAL", ms_of(ticks[0], ticks[n - 1]));
            self.frames += 1;
        }
        self.labels[frame.slot] = labels;
        if self.since.elapsed().as_secs_f32() >= 1.0 && self.frames > 0 {
            let n = f64::from(self.frames);
            let mut line = String::new();
            for (label, sum) in &self.sums {
                if sum / n >= 0.005 {
                    line.push_str(&format!(" {label} {:.2}", sum / n));
                }
            }
            info!("gpu ms/frame over {} frames:{line}", self.frames);
            self.sums.clear();
            self.frames = 0;
            self.since = Instant::now();
        }
    }

    pub fn begin(&mut self, frame: &mut gpu::Frame) {
        self.slot = frame.slot;
        self.labels[self.slot].clear();
        self.mark(&mut frame.encoder, "start");
    }

    pub fn mark(&mut self, encoder: &mut gpu::CommandEncoder, label: &'static str) {
        let labels = &mut self.labels[self.slot];
        if labels.len() < SLOTS {
            encoder.write_timestamp(labels.len() as u32);
            labels.push(label);
        }
    }
}
