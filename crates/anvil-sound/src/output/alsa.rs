//! ALSA output through `libasound.so.2`, opened at runtime: the fallback when PipeWire is not there.
//!
//! The `default` PCM is configured by `snd_pcm_set_params` (float LE, interleaved, stereo, [`OUT_HZ`], software
//! resampling allowed, 50 ms of buffering) and fed from a thread that fills 256-frame blocks and writes them
//! with `snd_pcm_writei`. The PCM is opened non-blocking, and every wait and recovery step is bounded and checks
//! for shutdown. ALSA lists no devices here: only the default one exists.

use super::{Fill, OUT_HZ};
use anvil_platform::boxed::Box;
use anvil_platform::dylib::Library;
use anvil_platform::sync::Mutex;
use anvil_platform::sync::atomic::{AtomicBool, Ordering::Relaxed};
use anvil_platform::thread::{self, JoinHandle};
use anvil_platform::time::Duration;
use core::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
use core::ptr;

const SND_PCM_STREAM_PLAYBACK: c_int = 0;
const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
const SND_PCM_NONBLOCK: c_int = 1;
const EINTR: c_int = 4;
const EAGAIN: c_int = 11;
const EPIPE: c_int = 32;
const ESTRPIPE: c_int = 86;
const BLOCK: usize = 256;
const LATENCY_US: c_uint = 50_000;

struct Api {
    snd_pcm_open: unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int,
    snd_pcm_set_params:
        unsafe extern "C" fn(*mut c_void, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int,
    snd_pcm_writei: unsafe extern "C" fn(*mut c_void, *const c_void, c_ulong) -> c_long,
    snd_pcm_wait: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    snd_pcm_prepare: unsafe extern "C" fn(*mut c_void) -> c_int,
    snd_pcm_resume: unsafe extern "C" fn(*mut c_void) -> c_int,
    snd_pcm_close: unsafe extern "C" fn(*mut c_void) -> c_int,
    _lib: Library,
}

impl Api {
    fn load() -> Option<Api> {
        let lib = Library::open(&[c"libasound.so.2"])?;
        // SAFETY: each exported symbol has the C signature of the field it fills.
        unsafe {
            Some(Api {
                snd_pcm_open: super::function(&lib, c"snd_pcm_open")?,
                snd_pcm_set_params: super::function(&lib, c"snd_pcm_set_params")?,
                snd_pcm_writei: super::function(&lib, c"snd_pcm_writei")?,
                snd_pcm_wait: super::function(&lib, c"snd_pcm_wait")?,
                snd_pcm_prepare: super::function(&lib, c"snd_pcm_prepare")?,
                snd_pcm_resume: super::function(&lib, c"snd_pcm_resume")?,
                snd_pcm_close: super::function(&lib, c"snd_pcm_close")?,
                _lib: lib,
            })
        }
    }
}

/// The library, loaded on first use and kept for the process (`None` when it is not installed).
fn api() -> Option<&'static Api> {
    static API: Mutex<Option<&'static Api>> = Mutex::new(None);
    let mut slot = API.lock();
    if slot.is_none() {
        *slot = Some(Box::leak(Box::new(Api::load()?)));
    }
    *slot
}

pub struct Stream {
    api: &'static Api,
    pcm: *mut c_void,
    /// The writer thread's stop flag, a field of the leaked output slot.
    stop: &'static AtomicBool,
    thread: Option<JoinHandle>,
}

// SAFETY: the PCM handle is only used by the writer thread while it runs; `Drop` joins that thread first.
unsafe impl Send for Stream {}

struct Pcm(*mut c_void);

// SAFETY: moved into the one thread that writes to it.
unsafe impl Send for Pcm {}

pub fn open(fill: Fill) -> Option<Stream> {
    let api = api()?;
    let mut pcm: *mut c_void = ptr::null_mut();
    // SAFETY: valid out pointer and NUL-terminated name.
    let r = unsafe {
        (api.snd_pcm_open)(
            &mut pcm,
            c"default".as_ptr(),
            SND_PCM_STREAM_PLAYBACK,
            SND_PCM_NONBLOCK,
        )
    };
    if r < 0 || pcm.is_null() {
        return None;
    }
    // SAFETY: `pcm` is the open handle from above.
    let r = unsafe {
        (api.snd_pcm_set_params)(
            pcm,
            SND_PCM_FORMAT_FLOAT_LE,
            SND_PCM_ACCESS_RW_INTERLEAVED,
            2,
            OUT_HZ,
            1,
            LATENCY_US,
        )
    };
    if r < 0 {
        // SAFETY: closes the handle opened above, once.
        unsafe { (api.snd_pcm_close)(pcm) };
        return None;
    }
    let stop = fill.stop_flag();
    stop.store(false, Relaxed);
    let writer = {
        let pcm = Pcm(pcm);
        move || write_loop(api, pcm, fill, stop)
    };
    match thread::spawn("anvil-audio-alsa", writer) {
        Ok(thread) => Some(Stream {
            api,
            pcm,
            stop,
            thread: Some(thread),
        }),
        Err(_) => {
            // SAFETY: the thread never ran, so nothing else uses the handle.
            unsafe { (api.snd_pcm_close)(pcm) };
            None
        }
    }
}

/// Writes every block, never waiting unboundedly in the library: each wait, retry and recovery step is bounded and
/// followed by a check of `stop`. Returns when stopped or when the device is unrecoverable.
fn write_loop(api: &Api, pcm: Pcm, mut fill: Fill, stop: &AtomicBool) {
    let pcm = pcm.0;
    let mut block = [0.0f32; BLOCK * 2];
    while !stop.load(Relaxed) {
        fill.fill(&mut block);
        let mut done = 0;
        while done < BLOCK && !stop.load(Relaxed) {
            // SAFETY: the slice from `done` holds `BLOCK - done` whole frames.
            let n = unsafe {
                (api.snd_pcm_writei)(
                    pcm,
                    block[done * 2..].as_ptr().cast(),
                    (BLOCK - done) as c_ulong,
                )
            };
            let err = if n > 0 {
                done += n as usize;
                continue;
            } else if n == 0 || n == -(EAGAIN as c_long) {
                // Buffer full: wait (bounded) for room.
                // SAFETY: `pcm` is open.
                let w = unsafe { (api.snd_pcm_wait)(pcm, 10) };
                if w >= 0 {
                    continue;
                }
                w
            } else {
                n as c_int
            };
            if !recover(api, pcm, err, stop) {
                return;
            }
        }
    }
}

/// Handles a negative ALSA result; false when the writer must end.
fn recover(api: &Api, pcm: *mut c_void, err: c_int, stop: &AtomicBool) -> bool {
    match -err {
        EINTR => true,
        EPIPE => {
            // SAFETY: `pcm` is open.
            unsafe { (api.snd_pcm_prepare)(pcm) >= 0 }
        }
        ESTRPIPE => {
            loop {
                if stop.load(Relaxed) {
                    return true;
                }
                // SAFETY: `pcm` is open.
                let r = unsafe { (api.snd_pcm_resume)(pcm) };
                if r >= 0 {
                    return true;
                }
                if r == -EAGAIN {
                    anvil_platform::time::sleep(Duration::from_millis(10));
                    continue;
                }
                // SAFETY: `pcm` is open.
                return unsafe { (api.snd_pcm_prepare)(pcm) >= 0 };
            }
        }
        _ => false,
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(t) = self.thread.take() {
            t.join();
        }
        // SAFETY: the writer thread is gone; the handle is closed once.
        unsafe { (self.api.snd_pcm_close)(self.pcm) };
    }
}
