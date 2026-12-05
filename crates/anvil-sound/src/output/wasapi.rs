//! WASAPI output (shared mode) through raw COM vtables from `ole32`, declared by hand from the Windows SDK
//! headers (`mmdeviceapi.h`, `audioclient.h`, `propsys.h`).
//!
//! A render thread owns every COM object (it enters the multithreaded apartment itself, so the caller's apartment
//! does not matter): it opens the endpoint, initialises an event-driven `IAudioClient` for 48 kHz stereo float
//! with `AUTOCONVERTPCM | SRC_DEFAULT_QUALITY` (the audio engine converts to the endpoint's mix format), fills the
//! whole buffer once, starts, then on every buffer event writes as many frames as are free. A device that goes
//! away (`GetCurrentPadding` fails) ends the loop and leaves silence.
//!
//! [`devices`] lists the active render endpoints: id from `IMMDevice::GetId`, name from the property store's
//! `PKEY_Device_FriendlyName`.
#![allow(
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block,
    non_snake_case,
    non_camel_case_types,
    clippy::upper_case_acronyms
)]

use super::{Fill, OUT_HZ, OutputDevice};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use anvil_platform::sync::{Mutex, Parker};
use anvil_platform::thread::{self, JoinHandle};
use core::ffi::c_void;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, Ordering::Relaxed};
use core::time::Duration;

type HRESULT = i32;
type HANDLE = *mut c_void;

const S_OK: HRESULT = 0;
const COINIT_MULTITHREADED: u32 = 0;
const CLSCTX_ALL: u32 = 0x17;
const E_RENDER: u32 = 0;
const E_CONSOLE: u32 = 0;
const DEVICE_STATE_ACTIVE: u32 = 1;
const STGM_READ: u32 = 0;
const AUDCLNT_SHAREMODE_SHARED: i32 = 0;
const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
/// 50 ms in 100 ns units.
const BUFFER_DURATION: i64 = 500_000;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const SPEAKER_FRONT_LEFT_RIGHT: u32 = 0x3;
const VT_LPWSTR: u16 = 31;
const WAIT_OBJECT_0: u32 = 0;
/// A wake-up at least this often even if the engine never signals the buffer event.
const WAIT_MS: u32 = 2000;

#[repr(C)]
#[derive(Clone, Copy)]
struct GUID {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> GUID {
    GUID {
        data1,
        data2,
        data3,
        data4,
    }
}

/// `{BCDE0395-E52F-467C-8E3D-C4579291692E}`
const CLSID_MM_DEVICE_ENUMERATOR: GUID = guid(
    0xBCDE_0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
/// `{A95664D2-9614-4F35-A746-DE8DB63617E6}`
const IID_IMM_DEVICE_ENUMERATOR: GUID = guid(
    0xA956_64D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
/// `{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}`
const IID_IAUDIO_CLIENT: GUID = guid(
    0x1CB9_AD4C,
    0xDBFA,
    0x4C32,
    [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
);
/// `{F294ACFC-3146-4483-A7BF-ADDCA7C260E2}`
const IID_IAUDIO_RENDER_CLIENT: GUID = guid(
    0xF294_ACFC,
    0x3146,
    0x4483,
    [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
);
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` `{00000003-0000-0010-8000-00AA00389B71}`
const SUBTYPE_IEEE_FLOAT: GUID = guid(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

#[repr(C)]
struct PROPERTYKEY {
    fmtid: GUID,
    pid: u32,
}

/// `PKEY_Device_FriendlyName` `{A45C254E-DF1C-4EFD-8020-67D146A850E0}, 14`
const PKEY_DEVICE_FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
    fmtid: guid(
        0xA45C_254E,
        0xDF1C,
        0x4EFD,
        [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
    ),
    pid: 14,
};

/// `PROPVARIANT` on x86-64: the type, three reserved words, then a 16-byte union (`pwszVal` at its start).
#[repr(C)]
struct PROPVARIANT {
    vt: u16,
    reserved: [u16; 3],
    data: [usize; 2],
}

/// `WAVEFORMATEXTENSIBLE` (the SDK packs it to 1 byte: 40 bytes in all).
#[repr(C, packed(1))]
struct WAVEFORMATEXTENSIBLE {
    format_tag: u16,
    channels: u16,
    samples_per_sec: u32,
    avg_bytes_per_sec: u32,
    block_align: u16,
    bits_per_sample: u16,
    cb_size: u16,
    valid_bits_per_sample: u16,
    channel_mask: u32,
    sub_format: GUID,
}

#[link(name = "ole32")]
unsafe extern "system" {
    fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> HRESULT;
    fn CoUninitialize();
    fn CoCreateInstance(
        clsid: *const GUID,
        outer: *mut c_void,
        context: u32,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT;
    fn CoTaskMemFree(p: *mut c_void);
    fn PropVariantClear(pv: *mut PROPVARIANT) -> HRESULT;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(
        attributes: *mut c_void,
        manual_reset: i32,
        initial_state: i32,
        name: *const u16,
    ) -> HANDLE;
    fn SetEvent(event: HANDLE) -> i32;
    fn WaitForSingleObject(handle: HANDLE, millis: u32) -> u32;
    fn CloseHandle(handle: HANDLE) -> i32;
}

#[link(name = "avrt")]
unsafe extern "system" {
    fn AvSetMmThreadCharacteristicsW(task: *const u16, index: *mut u32) -> HANDLE;
    fn AvRevertMmThreadCharacteristics(handle: HANDLE) -> i32;
}

#[repr(C)]
struct IUnknownVtbl {
    query_interface: usize,
    add_ref: usize,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct IMMDeviceEnumeratorVtbl {
    unknown: IUnknownVtbl,
    enum_audio_endpoints:
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HRESULT,
    get_default_audio_endpoint:
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HRESULT,
    get_device: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> HRESULT,
    register_endpoint_notification_callback: usize,
    unregister_endpoint_notification_callback: usize,
}

#[repr(C)]
struct IMMDeviceCollectionVtbl {
    unknown: IUnknownVtbl,
    get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct IMMDeviceVtbl {
    unknown: IUnknownVtbl,
    activate: unsafe extern "system" fn(
        *mut c_void,
        *const GUID,
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> HRESULT,
    open_property_store: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT,
    get_id: unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> HRESULT,
    get_state: usize,
}

#[repr(C)]
struct IPropertyStoreVtbl {
    unknown: IUnknownVtbl,
    get_count: usize,
    get_at: usize,
    get_value:
        unsafe extern "system" fn(*mut c_void, *const PROPERTYKEY, *mut PROPVARIANT) -> HRESULT,
    set_value: usize,
    commit: usize,
}

#[repr(C)]
struct IAudioClientVtbl {
    unknown: IUnknownVtbl,
    initialize: unsafe extern "system" fn(
        *mut c_void,
        i32,
        u32,
        i64,
        i64,
        *const WAVEFORMATEXTENSIBLE,
        *const GUID,
    ) -> HRESULT,
    get_buffer_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_stream_latency: usize,
    get_current_padding: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    is_format_supported: usize,
    get_mix_format: usize,
    get_device_period: usize,
    start: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    stop: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    reset: usize,
    set_event_handle: unsafe extern "system" fn(*mut c_void, HANDLE) -> HRESULT,
    get_service: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct IAudioRenderClientVtbl {
    unknown: IUnknownVtbl,
    get_buffer: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u8) -> HRESULT,
    release_buffer: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT,
}

/// An owned COM interface pointer of the vtable layout `V` (every vtable starts with `IUnknown`'s three slots),
/// released on drop.
struct Com<V>(NonNull<*const V>);

impl<V> Com<V> {
    fn new(raw: *mut c_void) -> Option<Self> {
        NonNull::new(raw.cast()).map(Com)
    }

    fn this(&self) -> *mut c_void {
        self.0.as_ptr().cast()
    }

    fn vtbl(&self) -> &V {
        // SAFETY: a live COM object's first word points at its vtable, which outlives the object.
        unsafe { &**self.0.as_ptr() }
    }
}

impl<V> Drop for Com<V> {
    fn drop(&mut self) {
        // SAFETY: `V` starts with an `IUnknownVtbl`; Release is the last owner-side call on this pointer.
        unsafe { ((*(*self.0.as_ptr()).cast::<IUnknownVtbl>()).release)(self.this()) };
    }
}

type Enumerator = Com<IMMDeviceEnumeratorVtbl>;
type Device = Com<IMMDeviceVtbl>;
type AudioClient = Com<IAudioClientVtbl>;
type RenderClient = Com<IAudioRenderClientVtbl>;

/// Enters the multithreaded apartment for this scope. `RPC_E_CHANGED_MODE` (the thread is already in another
/// apartment) leaves COM usable and needs no matching uninitialise.
struct ComScope(bool);

impl ComScope {
    fn enter() -> Self {
        // SAFETY: plain call.
        Self(unsafe { CoInitializeEx(ptr::null_mut(), COINIT_MULTITHREADED) } >= 0)
    }
}

impl Drop for ComScope {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: balances the successful `CoInitializeEx` in `enter`.
            unsafe { CoUninitialize() };
        }
    }
}

fn enumerator() -> Option<Enumerator> {
    let mut raw = ptr::null_mut();
    // SAFETY: valid GUID pointers and out pointer.
    let hr = unsafe {
        CoCreateInstance(
            &CLSID_MM_DEVICE_ENUMERATOR,
            ptr::null_mut(),
            CLSCTX_ALL,
            &IID_IMM_DEVICE_ENUMERATOR,
            &mut raw,
        )
    };
    if hr < 0 { None } else { Enumerator::new(raw) }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(core::iter::once(0)).collect()
}

/// A NUL-terminated UTF-16 string as UTF-8 (lossy).
unsafe fn from_wide(p: *const u16) -> String {
    let mut n = 0;
    // SAFETY: the caller passes a NUL-terminated string.
    while unsafe { *p.add(n) } != 0 {
        n += 1;
    }
    // SAFETY: `n` units before the NUL are readable.
    char::decode_utf16(unsafe { core::slice::from_raw_parts(p, n) }.iter().copied())
        .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

pub fn devices() -> Vec<OutputDevice> {
    let _com = ComScope::enter();
    let mut list = Vec::new();
    let Some(en) = enumerator() else { return list };
    let mut raw = ptr::null_mut();
    // SAFETY: valid out pointer.
    if unsafe {
        (en.vtbl().enum_audio_endpoints)(en.this(), E_RENDER, DEVICE_STATE_ACTIVE, &mut raw)
    } < 0
    {
        return list;
    }
    let Some(coll) = Com::<IMMDeviceCollectionVtbl>::new(raw) else {
        return list;
    };
    let mut count = 0u32;
    // SAFETY: valid out pointer.
    if unsafe { (coll.vtbl().get_count)(coll.this(), &mut count) } < 0 {
        return list;
    }
    for i in 0..count {
        let mut raw = ptr::null_mut();
        // SAFETY: valid out pointer; `i < count`.
        if unsafe { (coll.vtbl().item)(coll.this(), i, &mut raw) } < 0 {
            continue;
        }
        let Some(dev) = Device::new(raw) else {
            continue;
        };
        let Some(id) = device_id(&dev) else { continue };
        let name = friendly_name(&dev).unwrap_or_else(|| id.clone());
        list.push(OutputDevice { id, name });
    }
    list
}

fn device_id(dev: &Device) -> Option<String> {
    let mut p: *mut u16 = ptr::null_mut();
    // SAFETY: valid out pointer; the returned string is freed with CoTaskMemFree.
    unsafe {
        if (dev.vtbl().get_id)(dev.this(), &mut p) < 0 || p.is_null() {
            return None;
        }
        let id = from_wide(p);
        CoTaskMemFree(p.cast());
        Some(id)
    }
}

fn friendly_name(dev: &Device) -> Option<String> {
    let mut raw = ptr::null_mut();
    // SAFETY: valid out pointer.
    if unsafe { (dev.vtbl().open_property_store)(dev.this(), STGM_READ, &mut raw) } < 0 {
        return None;
    }
    let store = Com::<IPropertyStoreVtbl>::new(raw)?;
    let mut pv = PROPVARIANT {
        vt: 0,
        reserved: [0; 3],
        data: [0; 2],
    };
    // SAFETY: valid key and out variant; the variant is cleared (freeing its string) after the copy.
    unsafe {
        if (store.vtbl().get_value)(store.this(), &PKEY_DEVICE_FRIENDLY_NAME, &mut pv) < 0 {
            return None;
        }
        let name =
            (pv.vt == VT_LPWSTR && pv.data[0] != 0).then(|| from_wide(pv.data[0] as *const u16));
        PropVariantClear(&mut pv);
        name
    }
}

/// The result the render thread reports once its stream runs (the buffer event, to wake it on drop) or failed.
struct Startup {
    result: Mutex<Option<Option<usize>>>,
    parker: Parker,
}

pub struct Stream {
    stop: Arc<AtomicBool>,
    /// The buffer event: created by the render thread, closed here after the thread is joined.
    event: HANDLE,
    thread: Option<JoinHandle>,
}

// SAFETY: `event` is a kernel handle, safe to signal from any thread.
unsafe impl Send for Stream {}

/// Starts the render thread on `device` (an endpoint id, falling back to the default endpoint when it is gone) or
/// the default endpoint, and waits until the stream runs.
pub fn open(device: Option<&str>, fill: Fill) -> Option<Stream> {
    let stop = Arc::new(AtomicBool::new(false));
    let startup = Arc::new(Startup {
        result: Mutex::new(None),
        parker: Parker::new(),
    });
    let thread = {
        let (stop, startup) = (Arc::clone(&stop), Arc::clone(&startup));
        let device = device.map(String::from);
        thread::spawn("anvil-audio-wasapi", move || {
            render(device.as_deref(), fill, &stop, &startup)
        })
        .ok()?
    };
    let event = loop {
        if let Some(r) = startup.result.lock().take() {
            break r;
        }
        startup.parker.park_timeout(Duration::from_millis(100));
    };
    let Some(event) = event else {
        thread.join();
        return None;
    };
    Some(Stream {
        stop,
        event: event as HANDLE,
        thread: Some(thread),
    })
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        // SAFETY: the event stays open until closed below, after the render thread is gone.
        unsafe { SetEvent(self.event) };
        if let Some(t) = self.thread.take() {
            t.join();
        }
        // SAFETY: the render thread no longer waits on it; closed once.
        unsafe { CloseHandle(self.event) };
    }
}

struct Setup {
    client: AudioClient,
    render: RenderClient,
    event: HANDLE,
    frames: u32,
}

fn setup(device: Option<&str>) -> Option<Setup> {
    let en = enumerator()?;
    let mut raw = ptr::null_mut();
    let mut found = false;
    if let Some(id) = device {
        let id = wide(id);
        // SAFETY: NUL-terminated id and a valid out pointer.
        found = unsafe { (en.vtbl().get_device)(en.this(), id.as_ptr(), &mut raw) } >= 0
            && !raw.is_null();
    }
    if !found {
        raw = ptr::null_mut();
        // SAFETY: valid out pointer.
        if unsafe {
            (en.vtbl().get_default_audio_endpoint)(en.this(), E_RENDER, E_CONSOLE, &mut raw)
        } < 0
        {
            return None;
        }
    }
    let dev = Device::new(raw)?;
    let mut raw = ptr::null_mut();
    // SAFETY: valid IID and out pointer.
    if unsafe {
        (dev.vtbl().activate)(
            dev.this(),
            &IID_IAUDIO_CLIENT,
            CLSCTX_ALL,
            ptr::null_mut(),
            &mut raw,
        )
    } < 0
    {
        return None;
    }
    let client = AudioClient::new(raw)?;
    let format = WAVEFORMATEXTENSIBLE {
        format_tag: WAVE_FORMAT_EXTENSIBLE,
        channels: 2,
        samples_per_sec: OUT_HZ,
        avg_bytes_per_sec: OUT_HZ * 8,
        block_align: 8,
        bits_per_sample: 32,
        cb_size: 22,
        valid_bits_per_sample: 32,
        channel_mask: SPEAKER_FRONT_LEFT_RIGHT,
        sub_format: SUBTYPE_IEEE_FLOAT,
    };
    let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
        | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
        | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    // SAFETY: `format` is a complete WAVEFORMATEXTENSIBLE; shared mode takes a zero period.
    if unsafe {
        (client.vtbl().initialize)(
            client.this(),
            AUDCLNT_SHAREMODE_SHARED,
            flags,
            BUFFER_DURATION,
            0,
            &format,
            ptr::null(),
        )
    } != S_OK
    {
        return None;
    }
    // SAFETY: an unnamed auto-reset event.
    let event = unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) };
    if event.is_null() {
        return None;
    }
    let mut frames = 0u32;
    let mut raw = ptr::null_mut();
    // SAFETY: valid event, out pointers and IID; on failure the event is closed here.
    let ok = unsafe {
        (client.vtbl().set_event_handle)(client.this(), event) >= 0
            && (client.vtbl().get_buffer_size)(client.this(), &mut frames) >= 0
            && (client.vtbl().get_service)(client.this(), &IID_IAUDIO_RENDER_CLIENT, &mut raw) >= 0
    };
    match RenderClient::new(raw) {
        Some(render) if ok && frames > 0 => Some(Setup {
            client,
            render,
            event,
            frames,
        }),
        _ => {
            // SAFETY: the event was created above and nothing else holds it.
            unsafe { CloseHandle(event) };
            None
        }
    }
}

/// Fills `frames` free frames of the render buffer through `fill`. `false` when the buffer could not be taken.
fn write_frames(render: &RenderClient, frames: u32, fill: &mut Fill) -> bool {
    let mut data: *mut u8 = ptr::null_mut();
    // SAFETY: `frames` is at most the free space reported by GetCurrentPadding.
    if unsafe { (render.vtbl().get_buffer)(render.this(), frames, &mut data) } < 0 || data.is_null()
    {
        return false;
    }
    // SAFETY: the engine's buffer holds `frames` float stereo frames, 4-byte aligned, ours until released.
    fill(unsafe { core::slice::from_raw_parts_mut(data.cast::<f32>(), frames as usize * 2) });
    // SAFETY: releases exactly the frames taken.
    let hr = unsafe { (render.vtbl().release_buffer)(render.this(), frames, 0) };
    hr >= 0
}

fn render(device: Option<&str>, mut fill: Fill, stop: &AtomicBool, startup: &Startup) {
    let _com = ComScope::enter();
    let Some(s) = setup(device) else {
        *startup.result.lock() = Some(None);
        startup.parker.unpark();
        return;
    };
    let mut task_index = 0u32;
    // SAFETY: valid NUL-terminated name and out pointer.
    let mmcss =
        unsafe { AvSetMmThreadCharacteristicsW(wide("Pro Audio").as_ptr(), &mut task_index) };
    // Prefill the whole buffer so the engine starts with data.
    // SAFETY: the client is initialised.
    let started = write_frames(&s.render, s.frames, &mut fill)
        && unsafe { (s.client.vtbl().start)(s.client.this()) } >= 0;
    *startup.result.lock() = Some(started.then_some(s.event as usize));
    startup.parker.unpark();
    if started {
        while !stop.load(Relaxed) {
            // SAFETY: a live event handle.
            let _signalled = unsafe { WaitForSingleObject(s.event, WAIT_MS) } == WAIT_OBJECT_0;
            if stop.load(Relaxed) {
                break;
            }
            let mut padding = 0u32;
            // SAFETY: valid out pointer.
            if unsafe { (s.client.vtbl().get_current_padding)(s.client.this(), &mut padding) } < 0 {
                break;
            }
            let free = s.frames.saturating_sub(padding);
            if free > 0 && !write_frames(&s.render, free, &mut fill) {
                break;
            }
        }
        // SAFETY: the client is running.
        unsafe { (s.client.vtbl().stop)(s.client.this()) };
    }
    let Setup {
        client,
        render,
        event,
        ..
    } = s;
    drop(render);
    drop(client);
    // SAFETY: the MMCSS registration, released once; a stream that never started has no owner for its event.
    unsafe {
        if !started {
            CloseHandle(event);
        }
        if !mmcss.is_null() {
            AvRevertMmThreadCharacteristics(mmcss);
        }
    }
}
