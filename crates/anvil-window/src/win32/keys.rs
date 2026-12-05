//! Win32 set-1 scancodes (lParam bits 16-23, bit 24 = extended `E0` prefix) to Linux evdev `KEY_*` codes.
//! For the plain scancodes 1..=0x58 the two numberings coincide; the extended and the rarer keys are listed.
//! 0 means "no key" (fake shift events Windows injects around numpad keys, unknown scancodes).

const fn plain() -> [u16; 256] {
    let mut t = [0u16; 256];
    let mut i = 1;
    while i <= 0x58 {
        t[i] = i as u16;
        i += 1;
    }
    t[0x54] = 99; // Alt+PrintScreen (KEY_SYSRQ)
    t[0x55] = 0;
    // F13..F23 (KEY_F13 = 183 ..), F24.
    let mut f = 0;
    while f < 11 {
        t[0x64 + f] = 183 + f as u16;
        f += 1;
    }
    t[0x76] = 194;
    t[0x70] = 93; // KEY_KATAKANAHIRAGANA
    t[0x71] = 122; // KEY_HANGEUL
    t[0x72] = 123; // KEY_HANJA
    t[0x73] = 89; // KEY_RO
    t[0x79] = 92; // KEY_HENKAN
    t[0x7B] = 94; // KEY_MUHENKAN
    t[0x7D] = 124; // KEY_YEN
    t[0x7E] = 121; // KEY_KPCOMMA
    t
}

const fn extended() -> [u16; 256] {
    let mut t = [0u16; 256];
    t[0x1C] = 96; // KEY_KPENTER
    t[0x1D] = 97; // KEY_RIGHTCTRL
    t[0x35] = 98; // KEY_KPSLASH
    t[0x37] = 99; // KEY_SYSRQ (PrintScreen)
    t[0x38] = 100; // KEY_RIGHTALT
    t[0x45] = 119; // KEY_PAUSE
    t[0x46] = 119; // Ctrl+Break
    t[0x47] = 102; // KEY_HOME
    t[0x48] = 103; // KEY_UP
    t[0x49] = 104; // KEY_PAGEUP
    t[0x4B] = 105; // KEY_LEFT
    t[0x4D] = 106; // KEY_RIGHT
    t[0x4F] = 107; // KEY_END
    t[0x50] = 108; // KEY_DOWN
    t[0x51] = 109; // KEY_PAGEDOWN
    t[0x52] = 110; // KEY_INSERT
    t[0x53] = 111; // KEY_DELETE
    t[0x5B] = 125; // KEY_LEFTMETA
    t[0x5C] = 126; // KEY_RIGHTMETA
    t[0x5D] = 127; // KEY_COMPOSE
    t[0x5E] = 116; // KEY_POWER
    t[0x5F] = 142; // KEY_SLEEP
    t[0x20] = 113; // KEY_MUTE
    t[0x2E] = 114; // KEY_VOLUMEDOWN
    t[0x30] = 115; // KEY_VOLUMEUP
    t[0x10] = 165; // KEY_PREVIOUSSONG
    t[0x19] = 163; // KEY_NEXTSONG
    t[0x22] = 164; // KEY_PLAYPAUSE
    t[0x24] = 166; // KEY_STOPCD
    t
}

static PLAIN: [u16; 256] = plain();
static EXTENDED: [u16; 256] = extended();

pub fn evdev(scancode: u8, extended: bool) -> u16 {
    if extended {
        EXTENDED[scancode as usize]
    } else {
        PLAIN[scancode as usize]
    }
}
