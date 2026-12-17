//! The kernel's vDSO: `__vdso_clock_gettime`, found once at start by walking the mapped image's dynamic symbol
//! table (`AT_SYSINFO_EHDR` in the auxiliary vector). The clocks are read in user space; a kernel without a vDSO,
//! or one without the symbol, falls back to the `clock_gettime` system call.

use super::{SYS_CLOCK_GETTIME, Timespec, syscall2};

type ClockGettime = unsafe extern "C" fn(i32, *mut Timespec) -> i32;

const AT_NULL: usize = 0;
const AT_SYSINFO_EHDR: usize = 33;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const DT_NULL: i64 = 0;
const DT_HASH: i64 = 4;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_GNU_HASH: i64 = 0x6fff_fef5;
const STT_FUNC: u8 = 2;

#[repr(C)]
struct Ehdr {
    ident: [u8; 16],
    kind: u16,
    machine: u16,
    version: u32,
    entry: u64,
    phoff: u64,
    shoff: u64,
    flags: u32,
    ehsize: u16,
    phentsize: u16,
    phnum: u16,
    shentsize: u16,
    shnum: u16,
    shstrndx: u16,
}

#[repr(C)]
struct Phdr {
    kind: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    paddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
}

#[repr(C)]
struct Dyn {
    tag: i64,
    val: u64,
}

#[repr(C)]
struct Sym {
    name: u32,
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

unsafe extern "C" fn clock_gettime_syscall(clock: i32, ts: *mut Timespec) -> i32 {
    // SAFETY: `ts` is writable.
    unsafe { syscall2(SYS_CLOCK_GETTIME, clock as usize, ts as usize) as i32 }
}

// Written once by `init` before any other thread runs, read-only afterwards.
static mut CLOCK_GETTIME: ClockGettime = clock_gettime_syscall;

#[inline]
pub fn clock_gettime(clock: i32) -> Timespec {
    let mut ts = Timespec::default();
    // SAFETY: `CLOCK_GETTIME` is set before any reader runs; the clock ids used are valid, so the call fills `ts`.
    unsafe {
        let f = CLOCK_GETTIME;
        let r = f(clock, &mut ts);
        debug_assert!(r == 0);
    }
    ts
}

/// Resolves the vDSO clock from the auxiliary vector at `auxv` (`(type, value)` pairs ending in `AT_NULL`).
///
/// # Safety
/// `auxv` is the process's auxiliary vector; no other thread runs.
pub unsafe fn init(auxv: *const [usize; 2]) {
    // SAFETY: by the contract; the kernel maps a well-formed vDSO image at `AT_SYSINFO_EHDR`.
    unsafe {
        let mut a = auxv;
        while (*a)[0] != AT_NULL {
            if (*a)[0] == AT_SYSINFO_EHDR {
                if let Some(f) = lookup((*a)[1] as *const u8, b"__vdso_clock_gettime") {
                    CLOCK_GETTIME = core::mem::transmute::<*const u8, ClockGettime>(f);
                }
                return;
            }
            a = a.add(1);
        }
    }
}

/// The address of the function `name` in the ELF image mapped at `base`.
///
/// # Safety
/// `base` is a mapped, well-formed ELF64 shared object with a dynamic section.
unsafe fn lookup(base: *const u8, name: &[u8]) -> Option<*const u8> {
    // SAFETY: by the contract, every offset below lies inside the image.
    unsafe {
        let eh = &*base.cast::<Ehdr>();
        let ph = base.add(eh.phoff as usize);
        let mut bias = None;
        let mut dynamic = None;
        for i in 0..eh.phnum as usize {
            let p = &*ph.add(i * eh.phentsize as usize).cast::<Phdr>();
            match p.kind {
                PT_LOAD if bias.is_none() => {
                    bias = Some(
                        base.wrapping_add(p.offset as usize)
                            .wrapping_sub(p.vaddr as usize),
                    )
                }
                PT_DYNAMIC => dynamic = Some(p.vaddr as usize),
                _ => {}
            }
        }
        let bias = bias?;
        let mut d = bias.wrapping_add(dynamic?).cast::<Dyn>();
        let (mut strtab, mut symtab, mut hash, mut gnu_hash) = (None, None, None, None);
        while (*d).tag != DT_NULL {
            let at = bias.wrapping_add((*d).val as usize);
            match (*d).tag {
                DT_STRTAB => strtab = Some(at),
                DT_SYMTAB => symtab = Some(at.cast::<Sym>()),
                DT_HASH => hash = Some(at.cast::<u32>()),
                DT_GNU_HASH => gnu_hash = Some(at.cast::<u32>()),
                _ => {}
            }
            d = d.add(1);
        }
        let (strtab, symtab) = (strtab?, symtab?);
        let count = match (hash, gnu_hash) {
            // `nchain` is the symbol count.
            (Some(h), _) => *h.add(1) as usize,
            (None, Some(g)) => gnu_symbol_count(g),
            (None, None) => return None,
        };
        for i in 0..count {
            let s = &*symtab.add(i);
            if s.shndx == 0 || s.info & 0xf != STT_FUNC {
                continue;
            }
            let n = strtab.add(s.name as usize);
            if core::ffi::CStr::from_ptr(n.cast()).to_bytes() == name {
                return Some(bias.wrapping_add(s.value as usize));
            }
        }
        None
    }
}

/// The dynamic symbol count from a `DT_GNU_HASH` table: one past the last symbol of the highest bucket's chain.
///
/// # Safety
/// `g` points at a well-formed GNU hash table.
unsafe fn gnu_symbol_count(g: *const u32) -> usize {
    // SAFETY: by the contract; the header is `[nbuckets, symoffset, bloom_size, bloom_shift]`, then `bloom_size`
    // 64-bit bloom words, the buckets and the chains (bit 0 ends a chain).
    unsafe {
        let (nbuckets, symoffset, bloom) = (*g as usize, *g.add(1) as usize, *g.add(2) as usize);
        let buckets = g.add(4 + bloom * 2);
        let chains = buckets.add(nbuckets);
        let last = (0..nbuckets)
            .map(|i| *buckets.add(i) as usize)
            .max()
            .unwrap_or(0);
        if last < symoffset {
            return symoffset;
        }
        let mut i = last;
        while *chains.add(i - symoffset) & 1 == 0 {
            i += 1;
        }
        i + 1
    }
}
