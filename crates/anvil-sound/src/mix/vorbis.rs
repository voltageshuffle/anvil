//! Ogg Vorbis voices: one producer thread per bus decodes every Vorbis voice into a bounded stereo ring that the
//! mixer drains (`QueuedSrc`), so the audio callback never decodes, locks, allocates or waits on a decoder.
//!
//! The control side ([`start`]) hands a decoder to the thread and waits for a prefill; the thread round-robins its
//! jobs in small quanta, parking (the control side unparks it for a new job or shutdown) when no ring needs
//! frames. A looped clip is rewound by the thread at its clean end, so a seam costs nothing on the mixer.
use crate::decode::Decoder;
use crate::stream::{self, Consumer, PREFILL_FAILED, PREFILL_READY, Producer};
use alloc::boxed::Box;
use alloc::vec::Vec;
use anvil_platform::sync::{Mutex, Parker};
use anvil_platform::thread::{self, JoinHandle};
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;

/// Frames of one voice's ring.
const RING_FRAMES: usize = stream::FRAMES;
/// Queued frames at which a voice may start (about 0.34 s).
const PREFILL_FRAMES: usize = 16_384;
/// A ring at or above this occupancy is not decoded into.
const HIGH_WATER: usize = 24_576;
/// Target occupancy after sleeping, leaving queued audio for callback bursts and decode work.
const LOW_WATER: usize = HIGH_WATER * 3 / 4;
/// Bound the time to notice a cancelled voice, even if its ring has stopped draining.
const MAX_SLEEP: Duration = Duration::from_millis(32);
/// Frames decoded for one voice per visit.
const QUANTUM: usize = 1_024;

/// The decode thread of a bus and its job inbox. The shared state is leaked once per worker: the thread and the
/// handle both reach it as `&'static`.
pub(super) struct Worker {
    shared: &'static WorkerShared,
    thread: Option<JoinHandle>,
}

struct WorkerShared {
    pending: Mutex<Vec<Job>>,
    wake: Parker,
    stop: AtomicBool,
}

struct Job {
    dec: Decoder,
    tx: Producer,
    /// The start-up result is still owed to the thread waiting in [`start`].
    prefill: bool,
    looped: bool,
    /// Wall time per source frame at the voice's playback speed.
    seconds_per_frame: f64,
    /// Frames decoded since the start or the last rewind: a pass of none is never rewound.
    frames_this_pass: usize,
}

impl Worker {
    pub(super) fn new() -> Option<Worker> {
        let shared: &'static WorkerShared = Box::leak(Box::new(WorkerShared {
            pending: Mutex::new(Vec::new()),
            wake: Parker::new(),
            stop: AtomicBool::new(false),
        }));
        let thread = thread::spawn("anvil-audio-decode", move || run(shared)).ok()?;
        Some(Worker {
            shared,
            thread: Some(thread),
        })
    }

    fn submit(&self, job: Job) {
        self.shared.pending.lock().push(job);
        self.shared.wake.unpark();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake.unpark();
        if let Some(t) = self.thread.take() {
            t.join();
        }
    }
}

/// Starts decoding `dec` on the worker (created on first use) and waits for its prefill: the ring's consumer end
/// once the voice may play, `None` for a clip without frames or when no thread or stream can start.
pub(super) fn start(
    worker: &mut Option<Worker>,
    dec: Decoder,
    looped: bool,
    step: f64,
) -> Option<Consumer> {
    if worker.is_none() {
        *worker = Some(Worker::new()?);
    }
    let worker = worker.as_ref()?;
    let (tx, rx) = stream::open(RING_FRAMES, 0)?;
    worker.submit(Job {
        dec,
        tx,
        prefill: true,
        looped,
        seconds_per_frame: 1.0 / (f64::from(super::OUT_HZ) * step),
        frames_this_pass: 0,
    });
    loop {
        match rx.prefill() {
            PREFILL_READY => return Some(rx),
            PREFILL_FAILED => return None,
            _ => rx.wait_prefill(),
        }
    }
}

enum Visit {
    Idle(f64),
    Worked,
    Done,
}

fn run(shared: &WorkerShared) {
    let mut active: Vec<Job> = Vec::new();
    let mut scratch = [0.0f32; 2 * QUANTUM];
    while !shared.stop.load(Ordering::Acquire) {
        active.append(&mut shared.pending.lock());
        let mut worked = false;
        let mut wait = MAX_SLEEP.as_secs_f64();
        let mut i = 0;
        while i < active.len() && !shared.stop.load(Ordering::Relaxed) {
            match visit(&mut active[i], &mut scratch) {
                Visit::Idle(seconds) => {
                    wait = wait.min(seconds);
                    i += 1;
                }
                Visit::Worked => {
                    worked = true;
                    i += 1;
                }
                Visit::Done => {
                    worked = true;
                    drop(active.swap_remove(i));
                }
            }
        }
        if worked {
            continue;
        }
        if active.is_empty() {
            shared.wake.park();
        } else {
            shared.wake.park_timeout(Duration::from_secs_f64(wait));
        }
    }
    active.append(&mut shared.pending.lock());
    for job in active {
        job.tx.close();
        if job.prefill {
            job.tx.publish(PREFILL_FAILED);
        }
    }
}

/// Decodes up to one quantum of `job` into its ring.
fn visit(job: &mut Job, scratch: &mut [f32; 2 * QUANTUM]) -> Visit {
    if job.tx.cancelled() {
        if job.prefill {
            job.tx.publish(PREFILL_FAILED);
        }
        return Visit::Done;
    }
    let free = job.tx.free_frames();
    let queued = RING_FRAMES - free;
    if queued >= HIGH_WATER {
        return Visit::Idle((queued - LOW_WATER) as f64 * job.seconds_per_frame);
    }
    let want = QUANTUM.min(free);
    let mut n = 0;
    let mut ended = false;
    while n < want {
        let got = job.dec.read_stereo(&mut scratch[2 * n..2 * want]);
        n += got;
        job.frames_this_pass += got;
        if n == want {
            break;
        }
        // Out of frames: a clean end of a looped clip that made some starts the next pass; anything else ends.
        if job.looped && job.frames_this_pass > 0 && job.dec.rewind_vorbis() {
            job.frames_this_pass = 0;
        } else {
            ended = true;
            break;
        }
    }
    let pushed = job.tx.push_stereo(&scratch[..2 * n]);
    debug_assert_eq!(pushed, n, "the quantum was capped by the free frames");
    let queued = RING_FRAMES - job.tx.free_frames();
    if job.prefill && (queued >= PREFILL_FRAMES || ended) {
        job.tx.publish(if queued > 0 {
            PREFILL_READY
        } else {
            PREFILL_FAILED
        });
        job.prefill = false;
    }
    if ended {
        job.tx.close();
        return Visit::Done;
    }
    Visit::Worked
}
