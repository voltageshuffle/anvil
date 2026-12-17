//! Win32 backend: one `WS_OVERLAPPEDWINDOW` (or a popup in the fullscreen modes) driven by a message pump.
//!
//! State lives in a heap block whose address goes to the window through `GWLP_USERDATA`; the window procedure
//! and the `Window` methods both reach it through a raw pointer and never hold a reference across a call that
//! can re-enter the procedure (`SetWindowPos`, `DefWindowProcW`, the modal move / resize loop). Events go to the
//! sink while `pump` runs (that includes the system's modal loops, which run inside `DispatchMessageW`) and
//! into a queue otherwise (messages sent during `CreateWindowExW`, `SetWindowPos`, ...), flushed by the next
//! `pump`.

mod keys;
mod sys;

use crate::{
    Button, Config, CursorId, Error, Event, Logical, ModState, Mode, MonitorInfo, NamedKey,
    RawWindow, TextBuf,
};
use anvil_platform::boxed::Box;
use anvil_platform::vec::Vec;
use core::ffi::c_void;
use core::mem::{size_of, zeroed};
use core::ptr::{NonNull, null, null_mut};
use core::time::Duration;
use sys::*;

/// Minimum client size, logical pixels.
const MIN_SIZE: (i32, i32) = (180, 120);
const MODAL_TIMER: usize = 1;
const WAIT_TIMEOUT: u32 = 0x102;
/// Longest single wait: lets `pump` notice a console interrupt, which cannot wake a message wait.
const WAIT_SLICE_MS: u32 = 100;

struct Saved {
    style: isize,
    rect: RECT,
    maximized: bool,
}

struct State {
    hwnd: HWND,
    /// The live `pump` sink: its address and a monomorphised caller for it.
    sink: Option<(*mut (), unsafe fn(*mut (), Event))>,
    queue: Vec<Event>,
    tracking: bool,
    /// Held mouse buttons, one bit each (capture is held while any is).
    buttons: u8,
    visible: bool,
    arrow: HCURSOR,
    current: HCURSOR,
    cursors: Vec<HCURSOR>,
    mode: Mode,
    saved: Saved,
    monitors: Vec<MonitorInfo>,
}

pub struct Window {
    state: *mut State,
    hwnd: NonNull<c_void>,
    hinstance: NonNull<c_void>,
    class: Vec<u16>,
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn loword(v: isize) -> u32 {
    (v as usize & 0xFFFF) as u32
}

fn hiword(v: usize) -> u32 {
    ((v >> 16) & 0xFFFF) as u32
}

unsafe fn emit(st: *mut State, ev: Event) {
    let sink = unsafe { (*st).sink };
    match sink {
        Some((data, call)) => unsafe { call(data, ev) },
        None => unsafe { (*st).queue.push(ev) },
    }
}

unsafe fn dpi_of(hwnd: HWND) -> u32 {
    let dpi = unsafe { GetDpiForWindow(hwnd) };
    if dpi == 0 { 96 } else { dpi }
}

unsafe fn mod_state(generic: u32, l: u32, r: u32) -> ModState {
    let down = |vk: u32| unsafe { GetKeyState(vk as i32) } < 0;
    let (left, right) = (down(l), down(r));
    ModState {
        held: left || right || down(generic),
        left,
        right,
    }
}

unsafe fn emit_modifiers(st: *mut State) {
    let ev = unsafe {
        Event::Modifiers {
            shift: mod_state(VK_SHIFT, VK_LSHIFT, VK_RSHIFT),
            control: mod_state(VK_CONTROL, VK_LCONTROL, VK_RCONTROL),
            alt: mod_state(VK_MENU, VK_LMENU, VK_RMENU),
            super_: mod_state(VK_LWIN, VK_LWIN, VK_RWIN),
        }
    };
    unsafe { emit(st, ev) };
}

fn named_key(vk: u32) -> Option<NamedKey> {
    Some(match vk {
        VK_SPACE => NamedKey::Space,
        VK_RETURN => NamedKey::Enter,
        VK_ESCAPE => NamedKey::Escape,
        VK_TAB => NamedKey::Tab,
        VK_BACK => NamedKey::Backspace,
        VK_DELETE => NamedKey::Delete,
        VK_LEFT => NamedKey::ArrowLeft,
        VK_RIGHT => NamedKey::ArrowRight,
        VK_HOME => NamedKey::Home,
        VK_END => NamedKey::End,
        _ => return None,
    })
}

/// Takes the `WM_CHAR` / `WM_SYSCHAR` messages `TranslateMessage` posted for the key being handled and returns
/// their text (surrogate pairs joined, control characters dropped).
unsafe fn take_chars(hwnd: HWND, message: u32) -> TextBuf {
    let mut units = [0u16; 8];
    let mut n = 0;
    loop {
        let mut m: MSG = unsafe { zeroed() };
        if unsafe { PeekMessageW(&mut m, hwnd, message, message, PM_REMOVE) } == 0 {
            break;
        }
        if n < units.len() {
            units[n] = m.wParam as u16;
            n += 1;
        }
    }
    let mut bytes = [0u8; 16];
    let mut len = 0;
    for c in char::decode_utf16(units[..n].iter().copied()).filter_map(Result::ok) {
        if c.is_control() || len + c.len_utf8() > bytes.len() {
            continue;
        }
        len += c.encode_utf8(&mut bytes[len..]).len();
    }
    TextBuf::new(core::str::from_utf8(&bytes[..len]).unwrap_or(""))
}

unsafe fn on_key(st: *mut State, hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let sys = msg == WM_SYSKEYDOWN || msg == WM_SYSKEYUP;
    let pressed = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
    let vk = wp as u32;
    let scan = ((lp >> 16) & 0xFF) as u8;
    let extended = (lp >> 24) & 1 != 0;
    let code = match vk {
        VK_PAUSE => 119,
        VK_NUMLOCK => 69,
        VK_SNAPSHOT => 99,
        _ => keys::evdev(scan, extended),
    };
    let text = if !pressed {
        TextBuf::EMPTY
    } else if !sys {
        unsafe { take_chars(hwnd, WM_CHAR) }
    } else if unsafe { GetKeyState(VK_CONTROL as i32) < 0 && GetKeyState(VK_MENU as i32) < 0 } {
        // AltGr (Ctrl+Alt) combinations type text; plain Alt combinations do not.
        unsafe { take_chars(hwnd, WM_SYSCHAR) }
    } else {
        TextBuf::EMPTY
    };
    if code != 0 {
        let logical = match named_key(vk) {
            Some(n) => Logical::Named(n),
            None if !text.is_empty() => Logical::Text(text),
            None => Logical::None,
        };
        let repeat = pressed && (lp >> 30) & 1 != 0;
        unsafe {
            emit(
                st,
                Event::Key {
                    code,
                    logical,
                    pressed,
                    repeat,
                },
            )
        };
    }
    if matches!(vk, VK_SHIFT..=VK_MENU | VK_LWIN | VK_RWIN | VK_LSHIFT..=VK_RMENU) {
        unsafe { emit_modifiers(st) };
    }
    if sys && vk == VK_F4 {
        // Alt+F4 -> WM_CLOSE. Every other system key is swallowed: no menu mode, no beep.
        return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
    }
    0
}

/// The standard buttons in `State::buttons` bit order.
const HELD_BUTTONS: [Button; 5] = [
    Button::Left,
    Button::Right,
    Button::Middle,
    Button::Back,
    Button::Forward,
];

unsafe fn on_button(st: *mut State, hwnd: HWND, button: Button, pressed: bool) {
    let Some(index) = HELD_BUTTONS.iter().position(|&b| b == button) else {
        return;
    };
    let bit = 1u8 << index;
    unsafe {
        let was = (*st).buttons;
        if pressed {
            (*st).buttons |= bit;
            if was == 0 {
                SetCapture(hwnd);
            }
        } else {
            if was & bit == 0 {
                return;
            }
            (*st).buttons &= !bit;
            if (*st).buttons == 0 && GetCapture() == hwnd {
                ReleaseCapture();
            }
        }
        emit(st, Event::MouseButton { button, pressed });
    }
}

/// Emits a release for every button still held and clears the mask (capture or focus was lost).
unsafe fn release_held_buttons(st: *mut State) {
    unsafe {
        let held = core::mem::take(&mut (*st).buttons);
        for (index, &button) in HELD_BUTTONS.iter().enumerate() {
            if held & (1 << index) != 0 {
                emit(
                    st,
                    Event::MouseButton {
                        button,
                        pressed: false,
                    },
                );
            }
        }
    }
}

unsafe fn on_raw_input(st: *mut State, lp: LPARAM) {
    let mut raw: RAWINPUT_MOUSE = unsafe { zeroed() };
    let mut size = size_of::<RAWINPUT_MOUSE>() as u32;
    let n = unsafe {
        GetRawInputData(
            lp as *mut c_void,
            RID_INPUT,
            (&raw mut raw).cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if n == u32::MAX
        || raw.header.dwType != RIM_TYPEMOUSE
        || raw.mouse.usFlags & MOUSE_MOVE_ABSOLUTE != 0
    {
        return;
    }
    let (dx, dy) = (raw.mouse.lLastX, raw.mouse.lLastY);
    if dx != 0 || dy != 0 {
        unsafe {
            emit(
                st,
                Event::MouseMotion {
                    dx: f64::from(dx),
                    dy: f64::from(dy),
                },
            )
        };
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    unsafe {
        let mut st = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut State;
        if msg == WM_NCCREATE {
            st = (*(lp as *const CREATESTRUCTW)).lpCreateParams.cast();
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, st as isize);
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        if st.is_null() {
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        match msg {
            WM_CLOSE => {
                emit(st, Event::CloseRequested);
                0
            }
            WM_SIZE => {
                if wp != SIZE_MINIMIZED {
                    emit(
                        st,
                        Event::Resized {
                            width: loword(lp),
                            height: hiword(lp as usize),
                        },
                    );
                }
                0
            }
            WM_MOVE => {
                emit(st, Event::Moved);
                0
            }
            WM_DPICHANGED => {
                let dpi = (wp & 0xFFFF) as u32;
                if (*st).mode == Mode::Windowed {
                    let r = *(lp as *const RECT);
                    SetWindowPos(
                        hwnd,
                        null_mut(),
                        r.left,
                        r.top,
                        r.right - r.left,
                        r.bottom - r.top,
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    );
                }
                emit(st, Event::ScaleFactor(f64::from(dpi) / 96.0));
                0
            }
            WM_GETMINMAXINFO => {
                let info = &mut *(lp as *mut MINMAXINFO);
                let dpi = dpi_of(hwnd);
                let scale = |v: i32| (i64::from(v) * i64::from(dpi) / 96) as i32;
                let mut r = RECT {
                    left: 0,
                    top: 0,
                    right: scale(MIN_SIZE.0),
                    bottom: scale(MIN_SIZE.1),
                };
                let style = GetWindowLongPtrW(hwnd, GWL_STYLE) as u32;
                AdjustWindowRectExForDpi(&mut r, style, 0, 0, dpi);
                info.ptMinTrackSize = POINT {
                    x: r.right - r.left,
                    y: r.bottom - r.top,
                };
                if (*st).mode != Mode::Windowed {
                    // A popup covering a monitor larger than the primary one would otherwise be clamped.
                    info.ptMaxTrackSize = POINT { x: 32767, y: 32767 };
                }
                0
            }
            WM_SETFOCUS => {
                emit(st, Event::Focused(true));
                emit_modifiers(st);
                0
            }
            WM_KILLFOCUS => {
                release_held_buttons(st);
                if GetCapture() == hwnd {
                    ReleaseCapture();
                }
                emit(st, Event::Focused(false));
                0
            }
            WM_KEYDOWN | WM_KEYUP | WM_SYSKEYDOWN | WM_SYSKEYUP => on_key(st, hwnd, msg, wp, lp),
            // Leftovers of translated keys (control characters, Alt combinations): handled, not beeped at.
            WM_CHAR | WM_SYSCHAR => 0,
            WM_MOUSEMOVE => {
                if !(*st).tracking {
                    let mut t = TRACKMOUSEEVENT {
                        cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: hwnd,
                        dwHoverTime: 0,
                    };
                    (*st).tracking = TrackMouseEvent(&mut t) != 0;
                }
                let x = f64::from(lp as i16);
                let y = f64::from((lp >> 16) as i16);
                emit(st, Event::PointerMoved { x, y });
                0
            }
            WM_MOUSELEAVE => {
                (*st).tracking = false;
                emit(st, Event::PointerLeft);
                0
            }
            WM_LBUTTONDOWN | WM_LBUTTONUP => {
                on_button(st, hwnd, Button::Left, msg == WM_LBUTTONDOWN);
                0
            }
            WM_RBUTTONDOWN | WM_RBUTTONUP => {
                on_button(st, hwnd, Button::Right, msg == WM_RBUTTONDOWN);
                0
            }
            WM_MBUTTONDOWN | WM_MBUTTONUP => {
                on_button(st, hwnd, Button::Middle, msg == WM_MBUTTONDOWN);
                0
            }
            WM_XBUTTONDOWN | WM_XBUTTONUP => {
                let button = match hiword(wp) {
                    XBUTTON1 => Button::Back,
                    XBUTTON2 => Button::Forward,
                    _ => return DefWindowProcW(hwnd, msg, wp, lp),
                };
                on_button(st, hwnd, button, msg == WM_XBUTTONDOWN);
                1
            }
            WM_CAPTURECHANGED => {
                release_held_buttons(st);
                0
            }
            WM_MOUSEWHEEL | WM_MOUSEHWHEEL => {
                let delta = f32::from((wp >> 16) as u16 as i16) / 120.0;
                let (x, y) = if msg == WM_MOUSEWHEEL {
                    (0.0, delta)
                } else {
                    (delta, 0.0)
                };
                emit(st, Event::Wheel { lines: true, x, y });
                0
            }
            WM_INPUT => {
                on_raw_input(st, lp);
                // The application must still call DefWindowProc so the system can clean up the input.
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_ENTERSIZEMOVE => {
                SetTimer(hwnd, MODAL_TIMER, USER_TIMER_MINIMUM, null());
                0
            }
            WM_EXITSIZEMOVE => {
                KillTimer(hwnd, MODAL_TIMER);
                0
            }
            WM_TIMER => {
                if wp == MODAL_TIMER {
                    emit(st, Event::ModalTick);
                }
                0
            }
            WM_DISPLAYCHANGE => {
                (*st).monitors = enum_monitors();
                emit(st, Event::MonitorsChanged);
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_SETCURSOR if loword(lp) == HTCLIENT => {
                SetCursor(if (*st).visible {
                    (*st).current
                } else {
                    null_mut()
                });
                1
            }
            WM_ERASEBKGND => 1,
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }
}

unsafe extern "system" fn monitor_cb(
    monitor: HMONITOR,
    _: HDC,
    _: *mut RECT,
    data: LPARAM,
) -> BOOL {
    let out = unsafe { &mut *(data as *mut Vec<MonitorInfo>) };
    let mut info: MONITORINFOEXW = unsafe { zeroed() };
    info.cbSize = size_of::<MONITORINFOEXW>() as u32;
    if unsafe { GetMonitorInfoW(monitor, &mut info) } == 0 {
        return 1;
    }
    let r = info.rcMonitor;
    let mut modes: Vec<(u32, u32, u32)> = Vec::new();
    let mut dm: DEVMODEW = unsafe { zeroed() };
    let mut i = 0;
    loop {
        dm.dmSize = size_of::<DEVMODEW>() as u16;
        if unsafe { EnumDisplaySettingsExW(info.szDevice.as_ptr(), i, &mut dm, 0) } == 0 {
            break;
        }
        i += 1;
        // 0 and 1 mean "the hardware default"; the rate is then unknown.
        let hz = if dm.dmDisplayFrequency <= 1 {
            0
        } else {
            dm.dmDisplayFrequency
        };
        let mode = (dm.dmPelsWidth, dm.dmPelsHeight, hz * 1000);
        if !modes.contains(&mode) {
            modes.push(mode);
        }
    }
    out.push(MonitorInfo {
        size: ((r.right - r.left) as u32, (r.bottom - r.top) as u32),
        position: (r.left, r.top),
        primary: info.dwFlags & MONITORINFOF_PRIMARY != 0,
        modes,
    });
    1
}

fn enum_monitors() -> Vec<MonitorInfo> {
    let mut out: Vec<MonitorInfo> = Vec::new();
    unsafe { EnumDisplayMonitors(null_mut(), null(), monitor_cb, (&raw mut out) as LPARAM) };
    out
}

/// Whether the pointer is over this window's client area (so `SetCursor` is ours to call).
unsafe fn pointer_in_client(hwnd: HWND) -> bool {
    let mut p = POINT::default();
    if unsafe { GetCursorPos(&mut p) } == 0 || unsafe { WindowFromPoint(p) } != hwnd {
        return false;
    }
    let mut r = RECT::default();
    unsafe {
        ScreenToClient(hwnd, &mut p);
        GetClientRect(hwnd, &mut r);
    }
    p.x >= r.left && p.x < r.right && p.y >= r.top && p.y < r.bottom
}

unsafe fn apply_cursor(st: *mut State) {
    unsafe {
        if pointer_in_client((*st).hwnd) {
            SetCursor(if (*st).visible {
                (*st).current
            } else {
                null_mut()
            });
        }
    }
}

unsafe fn apply_mode(st: *mut State, mode: Mode) {
    unsafe {
        let hwnd = (*st).hwnd;
        let cur = (*st).mode;
        if cur == mode {
            return;
        }
        if mode == Mode::Windowed {
            (*st).mode = mode;
            let s = &(*st).saved;
            let (style, r, maximized) = (s.style, s.rect, s.maximized);
            SetWindowLongPtrW(hwnd, GWL_STYLE, style);
            SetWindowPos(
                hwnd,
                null_mut(),
                r.left,
                r.top,
                r.right - r.left,
                r.bottom - r.top,
                SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
            if maximized {
                ShowWindow(hwnd, SW_MAXIMIZE);
            }
            return;
        }
        let mut maximized = false;
        if cur == Mode::Windowed {
            let mut pl: WINDOWPLACEMENT = zeroed();
            pl.length = size_of::<WINDOWPLACEMENT>() as u32;
            GetWindowPlacement(hwnd, &mut pl);
            maximized = pl.showCmd == SW_SHOWMAXIMIZED;
            (*st).saved = Saved {
                style: GetWindowLongPtrW(hwnd, GWL_STYLE),
                rect: pl.rcNormalPosition,
                maximized,
            };
        }
        let mut info: MONITORINFOEXW = zeroed();
        info.cbSize = size_of::<MONITORINFOEXW>() as u32;
        GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut info);
        let r = info.rcMonitor;
        (*st).mode = mode;
        if maximized {
            ShowWindow(hwnd, SW_SHOWNORMAL as i32);
        }
        SetWindowLongPtrW(hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as i32 as isize);
        SetWindowPos(
            hwnd,
            null_mut(),
            r.left,
            r.top,
            r.right - r.left,
            r.bottom - r.top,
            SWP_NOACTIVATE | SWP_FRAMECHANGED,
        );
    }
}

fn ceil_ms(d: Duration) -> u32 {
    d.as_nanos()
        .div_ceil(1_000_000)
        .min(u128::from(u32::MAX - 1)) as u32
}

impl Window {
    pub fn open(config: &Config) -> Result<Window, Error> {
        unsafe {
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            let hinstance =
                NonNull::new(GetModuleHandleW(null())).ok_or(Error::Os(GetLastError() as i32))?;
            let class = wide(config.app_id);
            let arrow = LoadCursorW(null_mut(), IDC_ARROW);
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_OWNDC,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance.as_ptr(),
                hIcon: null_mut(),
                hCursor: arrow,
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class.as_ptr(),
                hIconSm: null_mut(),
            };
            if RegisterClassExW(&wc) == 0 {
                let e = GetLastError();
                if e != ERROR_CLASS_ALREADY_EXISTS {
                    return Err(Error::Os(e as i32));
                }
            }

            // The window does not exist yet: the system DPI stands in until WM_DPICHANGED says otherwise.
            let dpi = match GetDpiForSystem() {
                0 => 96,
                d => d,
            };
            let px = |v: u32| (u64::from(v) * u64::from(dpi)).div_ceil(96) as i32;
            let mut r = RECT {
                left: 0,
                top: 0,
                right: px(config.logical_size.0),
                bottom: px(config.logical_size.1),
            };
            AdjustWindowRectExForDpi(&mut r, WS_OVERLAPPEDWINDOW, 0, 0, dpi);
            let (w, h) = (r.right - r.left, r.bottom - r.top);
            let mut mi: MONITORINFOEXW = zeroed();
            mi.cbSize = size_of::<MONITORINFOEXW>() as u32;
            let (mut x, mut y) = (CW_USEDEFAULT, CW_USEDEFAULT);
            if GetMonitorInfoW(
                MonitorFromPoint(POINT::default(), MONITOR_DEFAULTTOPRIMARY),
                &mut mi,
            ) != 0
            {
                let work = mi.rcWork;
                x = work.left + ((work.right - work.left - w) / 2).max(0);
                y = work.top + ((work.bottom - work.top - h) / 2).max(0);
            }

            let state = Box::into_raw(Box::new(State {
                hwnd: null_mut(),
                sink: None,
                queue: Vec::new(),
                tracking: false,
                buttons: 0,
                visible: config.cursor_visible,
                arrow,
                current: arrow,
                cursors: Vec::new(),
                mode: Mode::Windowed,
                saved: Saved {
                    style: 0,
                    rect: RECT::default(),
                    maximized: false,
                },
                monitors: Vec::new(),
            }));
            let title = wide(&config.title);
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW,
                x,
                y,
                w,
                h,
                null_mut(),
                null_mut(),
                hinstance.as_ptr(),
                state.cast(),
            );
            let Some(hwnd) = NonNull::new(hwnd) else {
                let e = GetLastError();
                drop(Box::from_raw(state));
                UnregisterClassW(class.as_ptr(), hinstance.as_ptr());
                return Err(Error::Os(e as i32));
            };
            (*state).hwnd = hwnd.as_ptr();

            // Relative mouse motion (WM_INPUT); a failure only loses `MouseMotion`.
            let mouse = RAWINPUTDEVICE {
                usUsagePage: 1,
                usUsage: 2,
                dwFlags: 0,
                hwndTarget: hwnd.as_ptr(),
            };
            RegisterRawInputDevices(&mouse, 1, size_of::<RAWINPUTDEVICE>() as u32);

            (*state).monitors = enum_monitors();
            ShowWindow(hwnd.as_ptr(), SW_SHOW);
            apply_mode(state, config.mode);
            Ok(Window {
                state,
                hwnd,
                hinstance,
                class,
            })
        }
    }

    pub fn raw(&self) -> RawWindow {
        RawWindow::Win32 {
            hinstance: self.hinstance,
            hwnd: self.hwnd,
        }
    }

    pub fn pump<F: FnMut(Event)>(&mut self, timeout: Option<Duration>, sink: &mut F) {
        let st = self.state;
        unsafe {
            // Nothing is queued while the sink runs, so the buffer keeps its allocation.
            let mut queued = core::mem::take(&mut (*st).queue);
            for ev in queued.drain(..) {
                sink(ev);
            }
            (*st).queue = queued;
            let zero = matches!(timeout, Some(d) if d.is_zero());
            if !zero {
                let start = anvil_platform::time::Instant::now();
                loop {
                    let ms = match timeout {
                        None => WAIT_SLICE_MS,
                        Some(d) => ceil_ms(d.saturating_sub(start.elapsed())).min(WAIT_SLICE_MS),
                    };
                    let r = MsgWaitForMultipleObjectsEx(
                        0,
                        null(),
                        ms,
                        QS_ALLINPUT,
                        MWMO_INPUTAVAILABLE,
                    );
                    if r != WAIT_TIMEOUT || anvil_platform::signal::interrupted() {
                        break;
                    }
                    if matches!(timeout, Some(d) if start.elapsed() >= d) {
                        break;
                    }
                }
            }
            unsafe fn call<F: FnMut(Event)>(data: *mut (), ev: Event) {
                unsafe { (*data.cast::<F>())(ev) }
            }
            // The pointer is valid only until this function returns, and `sink` is cleared before that.
            (*st).sink = Some((core::ptr::from_mut(sink).cast(), call::<F>));
            let mut msg: MSG = zeroed();
            while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            (*st).sink = None;
        }
    }

    pub fn inner_size(&self) -> (u32, u32) {
        let mut r = RECT::default();
        unsafe { GetClientRect(self.hwnd.as_ptr(), &mut r) };
        (
            (r.right - r.left).max(0) as u32,
            (r.bottom - r.top).max(0) as u32,
        )
    }

    pub fn scale_factor(&self) -> f64 {
        f64::from(unsafe { dpi_of(self.hwnd.as_ptr()) }) / 96.0
    }

    pub fn monitors(&self) -> &[MonitorInfo] {
        unsafe { &(*self.state).monitors }
    }

    pub fn set_title(&mut self, title: &str) {
        let t = wide(title);
        unsafe { SetWindowTextW(self.hwnd.as_ptr(), t.as_ptr()) };
    }

    pub fn set_mode(&mut self, mode: Mode) {
        unsafe { apply_mode(self.state, mode) };
    }

    pub fn request_size(&mut self, physical: (u32, u32)) -> Option<(u32, u32)> {
        let hwnd = self.hwnd.as_ptr();
        unsafe {
            if (*self.state).mode != Mode::Windowed || IsZoomed(hwnd) != 0 {
                return None;
            }
            let dpi = dpi_of(hwnd);
            let mut r = RECT {
                left: 0,
                top: 0,
                right: physical.0 as i32,
                bottom: physical.1 as i32,
            };
            AdjustWindowRectExForDpi(&mut r, GetWindowLongPtrW(hwnd, GWL_STYLE) as u32, 0, 0, dpi);
            // Only an observed client size counts: the system may clamp or refuse the request.
            if SetWindowPos(
                hwnd,
                null_mut(),
                0,
                0,
                r.right - r.left,
                r.bottom - r.top,
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
            ) == 0
            {
                return None;
            }
            let mut client = RECT::default();
            if GetClientRect(hwnd, &mut client) == 0 {
                return None;
            }
            Some((
                (client.right - client.left).max(0) as u32,
                (client.bottom - client.top).max(0) as u32,
            ))
        }
    }

    pub fn set_cursor_position(&mut self, x: f64, y: f64) -> Result<(), Error> {
        let mut p = POINT {
            x: x as i32,
            y: y as i32,
        };
        unsafe {
            if ClientToScreen(self.hwnd.as_ptr(), &mut p) == 0 || SetCursorPos(p.x, p.y) == 0 {
                return Err(Error::Os(GetLastError() as i32));
            }
        }
        Ok(())
    }

    pub fn set_cursor_visible(&mut self, visible: bool) {
        unsafe {
            (*self.state).visible = visible;
            apply_cursor(self.state);
        }
    }

    pub fn create_cursor(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<CursorId> {
        let (w, h) = (i32::try_from(width).ok()?, i32::try_from(height).ok()?);
        let pixels = (width as usize).checked_mul(height as usize)?;
        if w == 0 || h == 0 || rgba.len() != pixels.checked_mul(4)? {
            return None;
        }
        unsafe {
            let header = BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            };
            let mut bits: *mut c_void = null_mut();
            let color = CreateDIBSection(
                null_mut(),
                &header,
                DIB_RGB_COLORS,
                &mut bits,
                null_mut(),
                0,
            );
            if color.is_null() || bits.is_null() {
                return None;
            }
            // Straight RGBA -> premultiplied BGRA.
            let dst = core::slice::from_raw_parts_mut(bits.cast::<u8>(), pixels * 4);
            for (d, s) in dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(rgba.as_chunks::<4>().0)
            {
                let a = u32::from(s[3]);
                let pm = |c: u8| ((u32::from(c) * a + 127) / 255) as u8;
                *d = [pm(s[2]), pm(s[1]), pm(s[0]), s[3]];
            }
            // The 1 bpp AND mask is all zero (word-aligned rows); the alpha channel does the shaping.
            let mask_bytes = (width as usize).div_ceil(16) * 2 * height as usize;
            let zeros = anvil_platform::vec![0u8; mask_bytes];
            let mask = CreateBitmap(w, h, 1, 1, zeros.as_ptr().cast());
            if mask.is_null() {
                DeleteObject(color);
                return None;
            }
            let info = ICONINFO {
                fIcon: 0,
                xHotspot: 0,
                yHotspot: 0,
                hbmMask: mask,
                hbmColor: color,
            };
            let cursor = CreateIconIndirect(&info);
            DeleteObject(color);
            DeleteObject(mask);
            if cursor.is_null() {
                return None;
            }
            let cursors = &mut (*self.state).cursors;
            cursors.push(cursor);
            Some(CursorId(cursors.len() as u32 - 1))
        }
    }

    /// `None` returns to the arrow.
    pub fn set_cursor(&mut self, cursor: Option<CursorId>) {
        unsafe {
            let c = match cursor {
                None => (*self.state).arrow,
                Some(cursor) => {
                    let cursors = &(*self.state).cursors;
                    match cursors.get(cursor.0 as usize) {
                        Some(&c) => c,
                        None => return,
                    }
                }
            };
            (*self.state).current = c;
            apply_cursor(self.state);
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            let st = self.state;
            // From here the procedure sees no state: the messages DestroyWindow sends go to DefWindowProc.
            SetWindowLongPtrW(self.hwnd.as_ptr(), GWLP_USERDATA, 0);
            SetCursor((*st).arrow);
            DestroyWindow(self.hwnd.as_ptr());
            for &c in &(*st).cursors {
                DestroyIcon(c);
            }
            UnregisterClassW(self.class.as_ptr(), self.hinstance.as_ptr());
            drop(Box::from_raw(st));
        }
    }
}
