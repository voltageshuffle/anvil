//! PipeWire output through `libpipewire-0.3.so.0`, opened at runtime.
//!
//! A stream is a `pw_thread_loop` (the main loop thread) plus a `pw_stream` created on it by
//! `pw_stream_new_simple`, which owns its context and core. With `RT_PROCESS` the `process` event runs on the
//! server's data thread; it dequeues a buffer, lets the callback fill it and queues it back, so nothing there
//! allocates or locks beyond the callback itself. The format is offered as one hand-built `EnumFormat` POD
//! (what `spa_format_audio_raw_build` writes for F32 LE, 48 kHz, FL FR).
//!
//! [`devices`] runs a throwaway thread loop and core: `pw_core_get_registry` and `pw_registry_add_listener` are
//! header-inline calls through the `spa_interface` method tables, reimplemented here, then one
//! `pw_core_sync` round trip guarantees every `global` event for the existing nodes has arrived.
//!
//! The C layouts below are the ones of PipeWire 0.3 (`pipewire/*.h`, `spa/*`); the library never changes them
//! incompatibly (they are public ABI).

use super::{Fill, OUT_HZ, OutputDevice};
use anvil_platform::boxed::Box;
use anvil_platform::dylib::Library;
use anvil_platform::string::CString;
use anvil_platform::string::String;
use anvil_platform::sync::Mutex;
use anvil_platform::vec::Vec;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr::{self, NonNull};

/// Bytes per stereo f32 frame.
const STRIDE: u32 = 8;

const PW_DIRECTION_OUTPUT: c_int = 1;
const PW_ID_ANY: u32 = u32::MAX;
const PW_ID_CORE: u32 = 0;
const PW_STREAM_FLAG_AUTOCONNECT: u32 = 1;
const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 4;
const PW_STREAM_FLAG_RT_PROCESS: u32 = 16;
const PW_VERSION_CORE_EVENTS: u32 = 1;
const PW_VERSION_REGISTRY: u32 = 3;
const PW_VERSION_REGISTRY_EVENTS: u32 = 0;
const PW_VERSION_STREAM_EVENTS: u32 = 2;

#[repr(C)]
struct SpaChunk {
    offset: u32,
    size: u32,
    stride: i32,
    flags: i32,
}

#[repr(C)]
struct SpaData {
    kind: u32,
    flags: u32,
    fd: i64,
    map_offset: u32,
    max_size: u32,
    data: *mut c_void,
    chunk: *mut SpaChunk,
}

#[repr(C)]
struct SpaBuffer {
    n_metas: u32,
    n_datas: u32,
    metas: *mut c_void,
    datas: *mut SpaData,
}

#[repr(C)]
struct PwBuffer {
    buffer: *mut SpaBuffer,
    user_data: *mut c_void,
    size: u64,
    requested: u64,
    time: u64,
}

#[repr(C)]
struct SpaCallbacks {
    funcs: *const c_void,
    data: *mut c_void,
}

/// `struct spa_interface`: the first member of every `pw_proxy` (and so of `pw_core` and `pw_registry`).
#[repr(C)]
struct SpaInterface {
    kind: *const c_char,
    version: u32,
    cb: SpaCallbacks,
}

#[repr(C)]
struct SpaHook {
    link: [*mut c_void; 2],
    cb: SpaCallbacks,
    removed: *mut c_void,
    private: *mut c_void,
}

impl SpaHook {
    const fn zeroed() -> Self {
        Self {
            link: [ptr::null_mut(); 2],
            cb: SpaCallbacks {
                funcs: ptr::null(),
                data: ptr::null_mut(),
            },
            removed: ptr::null_mut(),
            private: ptr::null_mut(),
        }
    }

    /// `spa_hook_remove` for a hook whose list has not been cleaned yet (so call it before destroying the
    /// proxy the hook listens to).
    unsafe fn remove(&mut self) {
        let link = &mut self.link;
        if !link[1].is_null() {
            // spa_list_remove: elem->prev->next = elem->next; elem->next->prev = elem->prev.
            let (next, prev) = (link[0], link[1]);
            unsafe {
                *prev.cast::<*mut c_void>() = next;
                *next.cast::<*mut c_void>().add(1) = prev;
            }
        }
        if !self.removed.is_null() {
            // SAFETY: `removed` is `void (*)(struct spa_hook *)`.
            let f: unsafe extern "C" fn(*mut SpaHook) =
                unsafe { core::mem::transmute(self.removed) };
            unsafe { f(self) };
        }
    }
}

#[repr(C)]
struct SpaDictItem {
    key: *const c_char,
    value: *const c_char,
}

#[repr(C)]
struct SpaDict {
    flags: u32,
    n_items: u32,
    items: *const SpaDictItem,
}

type Unused = Option<unsafe extern "C" fn()>;

#[repr(C)]
struct StreamEvents {
    version: u32,
    destroy: Unused,
    state_changed: Unused,
    control_info: Unused,
    io_changed: Unused,
    param_changed: Unused,
    add_buffer: Unused,
    remove_buffer: Unused,
    process: Option<unsafe extern "C" fn(*mut c_void)>,
    drained: Unused,
    command: Unused,
    trigger_done: Unused,
}

#[repr(C)]
struct CoreEvents {
    version: u32,
    info: Unused,
    done: Option<unsafe extern "C" fn(*mut c_void, u32, c_int)>,
    ping: Unused,
    error: Unused,
    remove_id: Unused,
    bound_id: Unused,
    add_mem: Unused,
    remove_mem: Unused,
    bound_props: Unused,
}

#[repr(C)]
struct CoreMethods {
    version: u32,
    add_listener: Option<
        unsafe extern "C" fn(*mut c_void, *mut SpaHook, *const CoreEvents, *mut c_void) -> c_int,
    >,
    hello: Unused,
    sync: Option<unsafe extern "C" fn(*mut c_void, u32, c_int) -> c_int>,
    pong: Unused,
    error: Unused,
    get_registry: Option<unsafe extern "C" fn(*mut c_void, u32, usize) -> *mut c_void>,
    create_object: Unused,
    destroy: Unused,
}

#[repr(C)]
struct RegistryEvents {
    version: u32,
    global: Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const c_char, u32, *const SpaDict)>,
    global_remove: Unused,
}

#[repr(C)]
struct RegistryMethods {
    version: u32,
    add_listener: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut SpaHook,
            *const RegistryEvents,
            *mut c_void,
        ) -> c_int,
    >,
    bind: Unused,
    destroy: Unused,
}

/// The `spa_pod` for `EnumFormat`: an object (type `Format`, id `EnumFormat`) with the props mediaType =
/// audio, mediaSubtype = raw, format = F32_LE, rate = 48000, channels = 2, position = [FL, FR]. Every value
/// pod is an 8-byte-padded `{size, type, body}`; the array prop is `{16, Array, {4, Id}, FL, FR}`.
#[repr(C, align(8))]
struct FormatPod([u32; 42]);

static FORMAT_POD: FormatPod = FormatPod([
    160, 15, // pod header: body size, SPA_TYPE_Object
    262_147, 3, // object type SPA_TYPE_OBJECT_Format, id SPA_PARAM_EnumFormat
    1, 0, 4, 3, 1, 0, // SPA_FORMAT_mediaType: Id SPA_MEDIA_TYPE_audio
    2, 0, 4, 3, 1, 0, // SPA_FORMAT_mediaSubtype: Id SPA_MEDIA_SUBTYPE_raw
    65_537, 0, 4, 3, 283, 0, // SPA_FORMAT_AUDIO_format: Id SPA_AUDIO_FORMAT_F32_LE
    65_539, 0, 4, 4, OUT_HZ, 0, // SPA_FORMAT_AUDIO_rate: Int
    65_540, 0, 4, 4, 2, 0, // SPA_FORMAT_AUDIO_channels: Int
    65_541, 0, 16, 13, 4, 3, 3, 4, // SPA_FORMAT_AUDIO_position: Array of Id [FL, FR]
]);

macro_rules! api {
    ($($name:ident: $ty:ty,)*) => {
        /// The resolved entry points. The library stays loaded for the life of the process (`api()` holds it):
        /// PipeWire keeps threads and exit handlers in it.
        struct Api {
            $($name: $ty,)*
            _lib: Library,
        }

        impl Api {
            fn load() -> Option<Api> {
                let lib = Library::open(&[c"libpipewire-0.3.so.0"])?;
                Some(Api {
                    // SAFETY: each field type is the C signature of the symbol it is named after.
                    $($name: unsafe {
                        super::function::<$ty>(&lib, CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).ok()?)?
                    },)*
                    _lib: lib,
                })
            }
        }
    };
}

api! {
    pw_init: unsafe extern "C" fn(*mut c_int, *mut c_void),
    pw_thread_loop_new: unsafe extern "C" fn(*const c_char, *const c_void) -> *mut c_void,
    pw_thread_loop_destroy: unsafe extern "C" fn(*mut c_void),
    pw_thread_loop_get_loop: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    pw_thread_loop_start: unsafe extern "C" fn(*mut c_void) -> c_int,
    pw_thread_loop_stop: unsafe extern "C" fn(*mut c_void),
    pw_thread_loop_lock: unsafe extern "C" fn(*mut c_void),
    pw_thread_loop_unlock: unsafe extern "C" fn(*mut c_void),
    pw_thread_loop_timed_wait: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    pw_thread_loop_signal: unsafe extern "C" fn(*mut c_void, bool),
    pw_properties_new: unsafe extern "C" fn(*const c_char, ...) -> *mut c_void,
    pw_properties_set: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> c_int,
    pw_stream_new_simple: unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void, *const StreamEvents, *mut c_void) -> *mut c_void,
    pw_stream_connect: unsafe extern "C" fn(*mut c_void, c_int, u32, u32, *mut *const c_void, u32) -> c_int,
    pw_stream_destroy: unsafe extern "C" fn(*mut c_void),
    pw_stream_dequeue_buffer: unsafe extern "C" fn(*mut c_void) -> *mut PwBuffer,
    pw_stream_queue_buffer: unsafe extern "C" fn(*mut c_void, *mut PwBuffer) -> c_int,
    pw_context_new: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void,
    pw_context_connect: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void,
    pw_context_destroy: unsafe extern "C" fn(*mut c_void),
    pw_core_disconnect: unsafe extern "C" fn(*mut c_void) -> c_int,
    pw_proxy_destroy: unsafe extern "C" fn(*mut c_void),
}

/// The library, loaded and `pw_init`ed on first use (`None` when it is not installed).
fn api() -> Option<&'static Api> {
    static API: Mutex<Option<&'static Api>> = Mutex::new(None);
    let mut slot = API.lock();
    if slot.is_none() {
        let api = Api::load()?;
        // SAFETY: pw_init accepts null argc / argv.
        unsafe { (api.pw_init)(ptr::null_mut(), ptr::null_mut()) };
        *slot = Some(Box::leak(Box::new(api)));
    }
    *slot
}

struct State {
    api: &'static Api,
    stream: *mut c_void,
    fill: Fill,
}

static STREAM_EVENTS: StreamEvents = StreamEvents {
    version: PW_VERSION_STREAM_EVENTS,
    destroy: None,
    state_changed: None,
    control_info: None,
    io_changed: None,
    param_changed: None,
    add_buffer: None,
    remove_buffer: None,
    process: Some(process),
    drained: None,
    command: None,
    trigger_done: None,
};

/// `process` on the data thread: fills one buffer. No allocation, no lock.
unsafe extern "C" fn process(data: *mut c_void) {
    // SAFETY: `data` is the `State` this stream was created with; it outlives the stream.
    let st = unsafe { &mut *data.cast::<State>() };
    let b = unsafe { (st.api.pw_stream_dequeue_buffer)(st.stream) };
    let Some(b) = NonNull::new(b) else { return };
    let b = b.as_ptr();
    // Frames queued (a stale count from the buffer's last cycle must not be published for an empty one).
    unsafe { (*b).size = 0 };
    let buf = unsafe { (*b).buffer };
    if buf.is_null() || unsafe { (*buf).n_datas } == 0 {
        unsafe { (st.api.pw_stream_queue_buffer)(st.stream, b) };
        return;
    }
    let d = unsafe { &*(*buf).datas };
    let mut frames = d.max_size / STRIDE;
    let requested = unsafe { (*b).requested };
    if requested != 0 {
        frames = frames.min(u32::try_from(requested).unwrap_or(u32::MAX));
    }
    if d.data.is_null() || d.chunk.is_null() || frames == 0 {
        if !d.chunk.is_null() {
            unsafe { (*d.chunk).size = 0 };
        }
        unsafe { (st.api.pw_stream_queue_buffer)(st.stream, b) };
        return;
    }
    // SAFETY: the mapped buffer holds `max_size` bytes, f32-aligned (page mapping), and is ours until queued.
    let out = unsafe { core::slice::from_raw_parts_mut(d.data.cast::<f32>(), frames as usize * 2) };
    st.fill.fill(out);
    unsafe {
        let chunk = &mut *d.chunk;
        chunk.offset = 0;
        chunk.stride = STRIDE as i32;
        chunk.size = frames * STRIDE;
        // `pw_buffer.size` counts frames; the chunk's size is in bytes.
        (*b).size = u64::from(frames);
        (st.api.pw_stream_queue_buffer)(st.stream, b);
    }
}

pub struct Stream {
    api: &'static Api,
    lp: *mut c_void,
    stream: *mut c_void,
    state: *mut State,
}

// SAFETY: every use of the loop and stream after creation is under the thread-loop lock (or in `Drop`).
unsafe impl Send for Stream {}

/// Starts a stream on `device` (a `node.name`) or the default sink. The callback comes back when PipeWire is
/// not available, so the caller can try another backend.
pub fn open(app_name: &CStr, device: Option<&str>, fill: Fill) -> Result<Stream, Fill> {
    let Some(api) = api() else { return Err(fill) };
    let state = Box::into_raw(Box::new(State {
        api,
        stream: ptr::null_mut(),
        fill,
    }));
    // SAFETY: the calls follow the PipeWire thread-loop protocol; on every failure path the loop is stopped and
    // destroyed before `state` is reclaimed, so the callback is never running then.
    unsafe {
        let lp = (api.pw_thread_loop_new)(c"anvil-audio".as_ptr(), ptr::null());
        if lp.is_null() {
            return Err(Box::into_inner(Box::from_raw(state)).fill);
        }
        if (api.pw_thread_loop_start)(lp) < 0 {
            (api.pw_thread_loop_destroy)(lp);
            return Err(Box::into_inner(Box::from_raw(state)).fill);
        }
        (api.pw_thread_loop_lock)(lp);
        let props = (api.pw_properties_new)(
            c"media.type".as_ptr(),
            c"Audio".as_ptr(),
            c"media.category".as_ptr(),
            c"Playback".as_ptr(),
            c"media.role".as_ptr(),
            c"Game".as_ptr(),
            c"node.latency".as_ptr(),
            c"1024/48000".as_ptr(),
            ptr::null::<c_char>(),
        );
        if let (false, Some(target)) = (props.is_null(), device.and_then(|d| CString::new(d).ok()))
        {
            (api.pw_properties_set)(props, c"target.object".as_ptr(), target.as_ptr());
        }
        let stream = (api.pw_stream_new_simple)(
            (api.pw_thread_loop_get_loop)(lp),
            app_name.as_ptr(),
            props,
            &STREAM_EVENTS,
            state.cast(),
        );
        let mut ok = !stream.is_null();
        if ok {
            (*state).stream = stream;
            let mut params = [ptr::from_ref(&FORMAT_POD).cast::<c_void>()];
            let flags =
                PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS;
            ok = (api.pw_stream_connect)(
                stream,
                PW_DIRECTION_OUTPUT,
                PW_ID_ANY,
                flags,
                params.as_mut_ptr(),
                1,
            ) >= 0;
            if !ok {
                (api.pw_stream_destroy)(stream);
            }
        }
        (api.pw_thread_loop_unlock)(lp);
        if !ok {
            (api.pw_thread_loop_stop)(lp);
            (api.pw_thread_loop_destroy)(lp);
            return Err(Box::into_inner(Box::from_raw(state)).fill);
        }
        Ok(Stream {
            api,
            lp,
            stream,
            state,
        })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let api = self.api;
        // SAFETY: destroying the stream under the loop lock detaches it from the data thread (it blocks until
        // `process` is not running), then the loop thread is stopped; only then is the callback state freed.
        unsafe {
            (api.pw_thread_loop_lock)(self.lp);
            (api.pw_stream_destroy)(self.stream);
            (api.pw_thread_loop_unlock)(self.lp);
            (api.pw_thread_loop_stop)(self.lp);
            (api.pw_thread_loop_destroy)(self.lp);
            drop(Box::from_raw(self.state));
        }
    }
}

struct Scan<'a> {
    api: &'a Api,
    lp: *mut c_void,
    /// The sync sequence number whose `done` ends the scan.
    seq: c_int,
    done: bool,
    found: Vec<OutputDevice>,
}

static CORE_EVENTS: CoreEvents = CoreEvents {
    version: PW_VERSION_CORE_EVENTS,
    info: None,
    done: Some(core_done),
    ping: None,
    error: None,
    remove_id: None,
    bound_id: None,
    add_mem: None,
    remove_mem: None,
    bound_props: None,
};

static REGISTRY_EVENTS: RegistryEvents = RegistryEvents {
    version: PW_VERSION_REGISTRY_EVENTS,
    global: Some(registry_global),
    global_remove: None,
};

unsafe extern "C" fn core_done(data: *mut c_void, id: u32, seq: c_int) {
    // SAFETY: `data` is the `Scan` of `scan`, alive until its listeners are removed.
    let scan = unsafe { &mut *data.cast::<Scan>() };
    if id == PW_ID_CORE && seq == scan.seq {
        scan.done = true;
        unsafe { (scan.api.pw_thread_loop_signal)(scan.lp, false) };
    }
}

unsafe extern "C" fn registry_global(
    data: *mut c_void,
    _id: u32,
    _perms: u32,
    kind: *const c_char,
    _version: u32,
    props: *const SpaDict,
) {
    // SAFETY: as in `core_done`; `kind` is a NUL-terminated string and `props` (when set) a dict of NUL-terminated
    // strings, valid for the call.
    let scan = unsafe { &mut *data.cast::<Scan>() };
    if props.is_null() || unsafe { CStr::from_ptr(kind) } != c"PipeWire:Interface:Node" {
        return;
    }
    let dict = unsafe { &*props };
    let items = unsafe { core::slice::from_raw_parts(dict.items, dict.n_items as usize) };
    let (mut class, mut name, mut desc) = (None, None, None);
    for item in items {
        if item.key.is_null() || item.value.is_null() {
            continue;
        }
        let (k, v) = unsafe { (CStr::from_ptr(item.key), CStr::from_ptr(item.value)) };
        match k.to_bytes() {
            b"media.class" => class = Some(v),
            b"node.name" => name = Some(v),
            b"node.description" => desc = Some(v),
            _ => {}
        }
    }
    if let (Some(class), Some(name)) = (class, name)
        && class == c"Audio/Sink"
    {
        let id = String::from(String::from_utf8_lossy(name.to_bytes()));
        let label = desc.map_or_else(
            || id.clone(),
            |d| String::from(String::from_utf8_lossy(d.to_bytes())),
        );
        scan.found.push(OutputDevice { id, name: label });
    }
}

/// The `Audio/Sink` nodes of the running server (empty when PipeWire is not reachable).
pub fn devices() -> Vec<OutputDevice> {
    let Some(api) = api() else { return Vec::new() };
    // SAFETY: the thread-loop protocol; the hooks and the proxies are removed before `scan` is dropped, and the
    // loop is stopped before it is destroyed.
    unsafe {
        let lp = (api.pw_thread_loop_new)(c"anvil-audio-devices".as_ptr(), ptr::null());
        if lp.is_null() {
            return Vec::new();
        }
        if (api.pw_thread_loop_start)(lp) < 0 {
            (api.pw_thread_loop_destroy)(lp);
            return Vec::new();
        }
        let mut scan = Scan {
            api,
            lp,
            seq: -1,
            done: false,
            found: Vec::new(),
        };
        (api.pw_thread_loop_lock)(lp);
        scan_registry(api, lp, &mut scan);
        (api.pw_thread_loop_unlock)(lp);
        (api.pw_thread_loop_stop)(lp);
        (api.pw_thread_loop_destroy)(lp);
        core::mem::take(&mut scan.found)
    }
}

/// Connects a core, lists the registry and waits for the sync (up to a second). Needs the loop lock.
unsafe fn scan_registry(api: &Api, lp: *mut c_void, scan: &mut Scan<'_>) {
    unsafe {
        let ctx = (api.pw_context_new)((api.pw_thread_loop_get_loop)(lp), ptr::null_mut(), 0);
        if ctx.is_null() {
            return;
        }
        let core = (api.pw_context_connect)(ctx, ptr::null_mut(), 0);
        if core.is_null() {
            (api.pw_context_destroy)(ctx);
            return;
        }
        let data = ptr::from_mut(scan).cast::<c_void>();
        let core_if = &*core.cast::<SpaInterface>();
        let core_methods = &*core_if.cb.funcs.cast::<CoreMethods>();
        let mut core_hook = SpaHook::zeroed();
        let mut reg_hook = SpaHook::zeroed();
        let mut registry = ptr::null_mut();
        let mut listening = false;
        if let (Some(add_listener), Some(get_registry), Some(sync)) = (
            core_methods.add_listener,
            core_methods.get_registry,
            core_methods.sync,
        ) {
            add_listener(core_if.cb.data, &mut core_hook, &CORE_EVENTS, data);
            registry = get_registry(core_if.cb.data, PW_VERSION_REGISTRY, 0);
            if !registry.is_null() {
                let reg_if = &*registry.cast::<SpaInterface>();
                let reg_methods = &*reg_if.cb.funcs.cast::<RegistryMethods>();
                if let Some(reg_add) = reg_methods.add_listener {
                    reg_add(reg_if.cb.data, &mut reg_hook, &REGISTRY_EVENTS, data);
                    listening = true;
                    scan.seq = sync(core_if.cb.data, PW_ID_CORE, 0);
                }
            }
        }
        if listening {
            while !scan.done && (api.pw_thread_loop_timed_wait)(lp, 1) == 0 {}
        }
        // Listeners first (they live on this stack frame), then the proxies and the connection.
        reg_hook.remove();
        core_hook.remove();
        if !registry.is_null() {
            (api.pw_proxy_destroy)(registry);
        }
        (api.pw_core_disconnect)(core);
        (api.pw_context_destroy)(ctx);
    }
}
