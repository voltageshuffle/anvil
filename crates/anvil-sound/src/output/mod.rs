//! The audio output device: one stereo stream of interleaved `f32` at [`OUT_HZ`], pulled from a callback.
//!
//! The format is fixed; the sound server or driver resamples and remixes to the hardware. System libraries are
//! opened at runtime (`anvil_platform::dylib`), so nothing is linked and a machine without a sound stack simply gets
//! no [`Output`].
//!
//! Each backend is a cargo feature (`pipewire`, `alsa`, `wasapi`); with none for the target, [`open`] is `None`.
//!
//! - Linux: PipeWire (`pipewire`: a thread loop and a stream whose `process` event calls the callback on the
//!   server's realtime thread; devices are the `Audio/Sink` nodes of the registry), else ALSA (`alsa`: the
//!   `default` PCM written from a thread; no device list).
//! - Windows: WASAPI shared mode (`wasapi`: an event-driven render thread; devices are the active render
//!   endpoints).
//!
//! The callback runs on the backend's audio thread. It must write every sample of the slice it is given (the
//! contents on entry are unspecified) and should not block.

#[cfg(all(target_os = "linux", any(feature = "pipewire", feature = "alsa")))]
use anvil_platform::dylib::Library;
use anvil_platform::slice::SliceExt;
use anvil_platform::string::String;
use anvil_platform::vec::Vec;
use core::ffi::CStr;
#[cfg(all(target_os = "linux", any(feature = "pipewire", feature = "alsa")))]
use core::ffi::c_void;

#[cfg(all(target_os = "linux", feature = "alsa"))]
mod alsa;
#[cfg(all(target_os = "linux", feature = "pipewire"))]
mod pipewire;
#[cfg(all(windows, feature = "wasapi"))]
mod wasapi;

/// The exported function `name` of `lib` as the function pointer type `F`.
///
/// # Safety
/// `F` must be an `extern "C"` function pointer type matching the symbol's real signature.
#[cfg(all(target_os = "linux", any(feature = "pipewire", feature = "alsa")))]
unsafe fn function<F: Copy>(lib: &Library, name: &CStr) -> Option<F> {
    const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
    let p = lib.symbol(name)?.as_ptr();
    // SAFETY: a function pointer is pointer-sized (asserted above) and the caller vouches for the signature.
    Some(unsafe { core::mem::transmute_copy::<*mut c_void, F>(&p) })
}

/// The sample rate every [`Output`] runs at.
pub const OUT_HZ: u32 = 48_000;

/// The result a WASAPI render thread reports once its stream runs (the buffer event, to wake it on drop) or failed.
/// One lives in each [`Playback`](crate::mix::Playback)'s leaked output slot.
#[cfg(all(windows, feature = "wasapi"))]
pub(crate) struct Startup {
    pub(crate) result: anvil_platform::sync::Mutex<Option<Option<usize>>>,
    pub(crate) parker: anvil_platform::sync::Parker,
}

#[cfg(all(windows, feature = "wasapi"))]
impl Startup {
    pub(crate) const fn new() -> Self {
        Startup {
            result: anvil_platform::sync::Mutex::new(None),
            parker: anvil_platform::sync::Parker::new(),
        }
    }
}

/// The callback that produces audio: [`Fill::fill`] receives whole stereo frames (`len` is even, L then R).
pub(crate) use crate::mix::PumpCallback as Fill;

pub struct OutputDevice {
    /// What [`open`] takes: the PipeWire `node.name`, or the WASAPI endpoint id.
    pub id: String,
    /// The label to show: the PipeWire `node.description`, or the endpoint's friendly name.
    pub name: String,
}

/// A running output stream. Dropping it stops the stream and joins its thread; the callback is never called
/// again afterwards.
pub struct Output {
    _stream: Stream,
}

#[allow(dead_code, reason = "each variant is held only for its Drop")]
enum Stream {
    #[cfg(all(target_os = "linux", feature = "pipewire"))]
    PipeWire(pipewire::Stream),
    #[cfg(all(target_os = "linux", feature = "alsa"))]
    Alsa(alsa::Stream),
    #[cfg(all(windows, feature = "wasapi"))]
    Wasapi(wasapi::Stream),
}

/// The output devices, sorted by name. Empty when the platform backend cannot list them (ALSA lists only its
/// default device, which is always [`open`]ed with `None`) or no sound system is reachable.
pub fn devices() -> Vec<OutputDevice> {
    #[cfg(all(target_os = "linux", feature = "pipewire"))]
    let mut list = pipewire::devices();
    #[cfg(all(windows, feature = "wasapi"))]
    let mut list = wasapi::devices();
    #[cfg(not(any(
        all(target_os = "linux", feature = "pipewire"),
        all(windows, feature = "wasapi")
    )))]
    let mut list = Vec::<OutputDevice>::new();
    list.sort_by(|a, b| a.name.cmp(&b.name));
    list
}

/// Opens the stream on the device `id` of [`devices`], or on the system default for `None`, and starts calling
/// `fill`. An id that no longer exists plays on the default device (WASAPI) or is left to the session manager's
/// routing (PipeWire). `None` when no backend could be opened (or none is compiled in).
pub(crate) fn open(app_name: &CStr, device: Option<&str>, fill: Fill) -> Option<Output> {
    // Only some backends read these.
    let _ = (app_name, device);
    #[cfg(all(target_os = "linux", feature = "pipewire"))]
    let fill = match pipewire::open(app_name, device, fill) {
        Ok(s) => {
            return Some(Output {
                _stream: Stream::PipeWire(s),
            });
        }
        Err(fill) => fill,
    };
    #[cfg(all(target_os = "linux", feature = "alsa"))]
    {
        alsa::open(fill).map(|s| Output {
            _stream: Stream::Alsa(s),
        })
    }
    #[cfg(all(windows, feature = "wasapi"))]
    {
        wasapi::open(device, fill).map(|s| Output {
            _stream: Stream::Wasapi(s),
        })
    }
    #[cfg(not(any(
        all(target_os = "linux", feature = "alsa"),
        all(windows, feature = "wasapi")
    )))]
    {
        let _ = fill;
        None
    }
}
