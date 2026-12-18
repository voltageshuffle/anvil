//! The engine's allocator: our own, over the OS's virtual memory (no C runtime `malloc`, no `alloc` crate). The
//! containers ([`crate::vec`](mod@crate::vec), [`crate::string`], [`crate::boxed`], [`crate::collections`]) and raw storages call
//! [`alloc`], [`alloc_zeroed`], [`realloc`] and [`dealloc`] directly. They never return null: running out of
//! memory aborts, so no caller carries a failure path.
//!
//! Callers hand the [`Layout`] to `dealloc` and `realloc`, so a block carries no header and freeing needs no
//! lookup: the size class is a function of `(size, align)` on both sides. Every layout is non-zero-sized.
//! - **Small** (class size up to 64 KiB): 44 classes, 16-byte steps to 128, then four per power of
//!   two. `align > 16` rounds the size up to a power of two (its class blocks are aligned to their size). Each
//!   thread caches freed blocks per class in a `#[thread_local]` free list: allocation pops, freeing pushes, no
//!   atomics. An empty list refills a batch from the class's central slabs, an overfull one returns the colder half
//!   (one futex lock per batch). Blocks freed on another thread go to that thread's cache. Threads started by
//!   [`crate::thread`] return their cache on exit; a foreign thread's cache stays with it (bounded).
//! - **Slabs**: power-of-two runs (64 KiB, up to 1 MiB for the largest classes: at least 16 blocks), aligned to
//!   their size inside one region reserved at first use (64 GiB of address space, halved until the OS agrees; Linux
//!   maps it without reserving swap, Windows commits per slab and per metadata page). Their metadata is a dense
//!   array in front of the region, indexed by offset / 64 KiB. A slab whose blocks all came back goes to the warm
//!   pool (pages kept) of its slab size, shared by every class with that size; new slabs come from the warm pool
//!   first, then the cold one (pages given back), then never-used space. Freeing never makes a syscall: only
//!   [`trim`] moves warm slabs to the cold pool (`MADV_DONTNEED` / `MEM_DECOMMIT`), outside the lock.
//! - **Large** (above 64 KiB): pages mapped for the block alone (`mmap` / `VirtualAlloc`); Linux grows and shrinks
//!   them in place or by moving the mapping (`mremap`), with no copy. A freed one (page-aligned or less) is kept
//!   in a small cache of 32 mappings up to 64 MiB, oldest evicted first, so a reload reuses mapped, faulted-in
//!   pages instead of paying a syscall and a fault per page. An allocation takes the
//!   smallest cached mapping that fits within twice its size and gives the surplus pages back. `alloc_zeroed`
//!   maps fresh (zero) pages, skipping both the cache and the clear. [`trim`] empties the cache.
//!
//! Freed memory stays with the allocator until [`trim`] (run it after a large unload), so freeing never pays a
//! page fault or `madvise` for memory that is about to be reused.
//!
//! [`stats`] reports the bytes handed out, the free bytes the allocator holds, and the large bytes.
//!
//! Lock order: a class lock, then the global one (slab pools and region bump), never the reverse. The large
//! cache's lock is taken alone.

use crate::sync::Mutex;
use crate::sync::atomic::{AtomicUsize, Ordering::*};
use core::alloc::Layout;
use core::ptr::null_mut;

/// The largest small class; larger blocks are mapped on their own.
const MAX_SMALL: usize = 64 * 1024;
const CLASSES: usize = 44;
/// The metadata granule and smallest slab: 64 KiB.
const GRANULE_SHIFT: u32 = 16;
/// The largest slab (the 64 KiB class's): the region is aligned to it.
const MAX_SLAB: usize = 1 << 20;
/// Freed large mappings the cache keeps, at most, and their bytes, at most.
const LARGE_SLOTS: usize = 32;
const LARGE_KEEP: usize = 64 << 20;
/// The region size asked for first, halved on refusal down to [`MIN_REGION`].
const REGION: usize = 64 << 30;
const MIN_REGION: usize = 1 << 30;
const PAGE: usize = 4096;
/// No slab (list end).
const NONE: u32 = u32::MAX;

/// The block size of class `c`.
const fn class_size(c: usize) -> usize {
    if c < 8 {
        (c + 1) * 16
    } else {
        let k = c - 8;
        let lg = 7 + k / 4;
        (1 << lg) + (k % 4 + 1) * (1 << (lg - 2))
    }
}

const fn tables() -> ([u32; CLASSES], [u8; CLASSES], [u16; CLASSES]) {
    let mut size = [0u32; CLASSES];
    let mut shift = [0u8; CLASSES];
    let mut cap = [0u16; CLASSES];
    let mut c = 0;
    while c < CLASSES {
        let s = class_size(c);
        size[c] = s as u32;
        // At least 16 blocks per slab, at least 64 KiB.
        let mut sh = GRANULE_SHIFT;
        while (1usize << sh) < s * 16 {
            sh += 1;
        }
        shift[c] = sh as u8;
        // A thread caches up to 32 KiB per class (2 to 128 blocks).
        let n = 32 * 1024 / s;
        cap[c] = if n < 2 {
            2
        } else if n > 128 {
            128
        } else {
            n as u16
        };
        c += 1;
    }
    (size, shift, cap)
}

const TABLES: ([u32; CLASSES], [u8; CLASSES], [u16; CLASSES]) = tables();
static SIZE: [u32; CLASSES] = TABLES.0;
static SLAB_SHIFT: [u8; CLASSES] = TABLES.1;
static CAP: [u16; CLASSES] = TABLES.2;
const _: () = assert!(class_size(CLASSES - 1) == MAX_SMALL);

/// The block size a layout is served with: the size, or for `align > 16` the next power of two of
/// `max(size, align)`.
#[inline(always)]
fn effective(l: &Layout) -> usize {
    if l.align() <= 16 {
        l.size()
    } else {
        l.size().max(l.align()).next_power_of_two()
    }
}

/// The class of an effective size `1..=MAX_SMALL`.
#[inline(always)]
fn class_of(s: usize) -> usize {
    debug_assert!((1..=MAX_SMALL).contains(&s));
    if s <= 128 {
        s.div_ceil(16) - 1
    } else {
        let lg = (usize::BITS - 1 - (s - 1).leading_zeros()) as usize;
        8 + ((lg - 7) << 2) + (((s - 1) >> (lg - 2)) & 3)
    }
}

/// A free block: the next one of its list.
struct Free {
    next: *mut Free,
}

/// The calling thread's cache: a free list and its length per class.
struct Cache {
    head: [*mut Free; CLASSES],
    len: [u32; CLASSES],
}

#[thread_local]
static mut CACHE: Cache = Cache {
    head: [null_mut(); CLASSES],
    len: [0; CLASSES],
};

/// A slab's metadata (in the dense array before the region). Owned by its class's lock while assigned to a
/// class, by the global lock while pooled.
#[repr(C)]
struct Slab {
    /// Returned blocks.
    free: *mut Free,
    /// Bytes from the slab start never handed out yet (carved lazily, so untouched pages stay untouched).
    carve: u32,
    /// Blocks out: live or in a thread cache.
    used: u32,
    /// The class's partial list (slabs with blocks to give), or a pool list.
    prev: u32,
    next: u32,
    /// In the class's partial list.
    listed: bool,
}

/// A class's central state.
struct Class {
    /// Head of the partial list.
    partial: u32,
    /// Blocks out of the class's slabs.
    out: usize,
}

/// The bump of never-used slab space and the empty pools, per slab size (64 KiB to 1 MiB).
struct Global {
    bump: usize,
    /// Empty slabs holding their pages.
    warm: [u32; 5],
    /// Empty slabs whose pages went back to the OS (Windows: need a commit before reuse).
    cold: [u32; 5],
    /// Bytes of the warm slabs.
    pooled: usize,
    /// Bytes of slabs assigned to a class.
    active: usize,
}

static CLASS: [Mutex<Class>; CLASSES] = [const {
    Mutex::new(Class {
        partial: NONE,
        out: 0,
    })
}; CLASSES];
static GLOBAL: Mutex<Global> = Mutex::new(Global {
    bump: 0,
    warm: [NONE; 5],
    cold: [NONE; 5],
    pooled: 0,
    active: 0,
});
/// The slab space's start (aligned to [`MAX_SLAB`]), 0 before the first slab; the metadata array ends below it.
/// Written once, under the global lock, after [`META`] and [`LIMIT`]: a thread that sees it sees them.
static BASE: AtomicUsize = AtomicUsize::new(0);
static META: AtomicUsize = AtomicUsize::new(0);
static LIMIT: AtomicUsize = AtomicUsize::new(0);
/// Bytes mapped for live large blocks.
static LARGE: AtomicUsize = AtomicUsize::new(0);

/// Reserves the region (first slab), 0 when the OS refuses even [`MIN_REGION`]. Called under the global lock.
#[cold]
fn reserve() -> usize {
    let mut size = REGION;
    loop {
        let meta = (size >> GRANULE_SHIFT) * core::mem::size_of::<Slab>();
        let p = sys::reserve(meta + size + MAX_SLAB);
        if !p.is_null() {
            let base = (p as usize + meta + MAX_SLAB - 1) & !(MAX_SLAB - 1);
            META.store(base - meta, Relaxed);
            LIMIT.store(size, Relaxed);
            BASE.store(base, Release);
            return base;
        }
        if size <= MIN_REGION {
            return 0;
        }
        size /= 2;
    }
}

#[inline]
fn meta(i: u32) -> *mut Slab {
    (META.load(Relaxed) as *mut Slab).wrapping_add(i as usize)
}

/// A slab of class `c` (warm, cold or fresh), or `NONE` when the region is exhausted or the OS refuses the
/// commit (Windows). Called under the class lock.
fn new_slab(c: usize) -> u32 {
    let shift = u32::from(SLAB_SHIFT[c]);
    let bytes = 1usize << shift;
    let k = (shift - GRANULE_SHIFT) as usize;
    let mut g = GLOBAL.lock();
    let mut base = BASE.load(Relaxed);
    if base == 0 {
        base = reserve();
        if base == 0 {
            return NONE;
        }
    }
    // SAFETY: pooled slabs belong to the global lock, which is held; the region and metadata are reserved.
    unsafe {
        let i = if g.warm[k] != NONE {
            let i = g.warm[k];
            g.warm[k] = (*meta(i)).next;
            g.pooled -= bytes;
            i
        } else if g.cold[k] != NONE {
            let i = g.cold[k];
            if !sys::commit((base + ((i as usize) << GRANULE_SHIFT)) as *mut u8, bytes) {
                return NONE;
            }
            g.cold[k] = (*meta(i)).next;
            i
        } else {
            let off = (g.bump + bytes - 1) & !(bytes - 1);
            if off + bytes > LIMIT.load(Relaxed) {
                return NONE;
            }
            let i = (off >> GRANULE_SHIFT) as u32;
            // The metadata array is reserved like the slabs (Windows): commit the pages holding this entry too.
            if !sys::commit((base + off) as *mut u8, bytes)
                || !sys::commit(meta(i).cast(), core::mem::size_of::<Slab>())
            {
                return NONE;
            }
            g.bump = off + bytes;
            i
        };
        g.active += bytes;
        meta(i).write(Slab {
            free: null_mut(),
            carve: 0,
            used: 0,
            prev: NONE,
            next: NONE,
            listed: false,
        });
        i
    }
}

/// Puts the empty slab `i` of class `c` into the warm pool. Called under the class lock, after unlinking it.
fn release_slab(c: usize, i: u32) {
    let shift = u32::from(SLAB_SHIFT[c]);
    let bytes = 1usize << shift;
    let k = (shift - GRANULE_SHIFT) as usize;
    let mut g = GLOBAL.lock();
    g.active -= bytes;
    g.pooled += bytes;
    // SAFETY: the slab is unlinked and empty; its metadata passes to the global lock, which is held.
    unsafe { (*meta(i)).next = g.warm[k] };
    g.warm[k] = i;
}

/// Links slab `i` at the head of the partial list.
///
/// # Safety
/// The class lock is held; `i` is an unlisted slab of the class.
unsafe fn link(st: &mut Class, i: u32) {
    // SAFETY: by the contract.
    unsafe {
        let s = meta(i);
        (*s).prev = NONE;
        (*s).next = st.partial;
        if st.partial != NONE {
            (*meta(st.partial)).prev = i;
        }
        st.partial = i;
        (*s).listed = true;
    }
}

/// Unlinks slab `i` from the partial list.
///
/// # Safety
/// The class lock is held; `i` is a listed slab of the class.
unsafe fn unlink(st: &mut Class, i: u32) {
    // SAFETY: by the contract.
    unsafe {
        let s = meta(i);
        let (p, n) = ((*s).prev, (*s).next);
        if p == NONE {
            st.partial = n;
        } else {
            (*meta(p)).next = n;
        }
        if n != NONE {
            (*meta(n)).prev = p;
        }
        (*s).listed = false;
    }
}

/// Takes a batch of class `c` from the central slabs: returns one block and caches the rest (the cache's list
/// is empty). Null when the region is exhausted.
#[cold]
#[inline(never)]
unsafe fn refill(c: usize) -> *mut u8 {
    let size = SIZE[c] as usize;
    let end = 1usize << SLAB_SHIFT[c];
    let want = (CAP[c] as usize).div_ceil(2);
    let mut chain: *mut Free = null_mut();
    let mut got = 0usize;
    let mut st = CLASS[c].lock();
    // SAFETY: the class lock owns the class's slabs; every block lies inside its slab.
    unsafe {
        while got < want {
            let mut i = st.partial;
            if i == NONE {
                i = new_slab(c);
                if i == NONE {
                    break;
                }
                link(&mut st, i);
            }
            let s = meta(i);
            let start = BASE.load(Relaxed) + ((i as usize) << GRANULE_SHIFT);
            while got < want && !(*s).free.is_null() {
                let b = (*s).free;
                (*s).free = (*b).next;
                (*b).next = chain;
                chain = b;
                got += 1;
                (*s).used += 1;
            }
            while got < want && (*s).carve as usize + size <= end {
                let b = (start + (*s).carve as usize) as *mut Free;
                (*s).carve += size as u32;
                (*b).next = chain;
                chain = b;
                got += 1;
                (*s).used += 1;
            }
            if (*s).free.is_null() && (*s).carve as usize + size > end {
                unlink(&mut st, i);
            }
        }
        st.out += got;
        drop(st);
        if chain.is_null() {
            return null_mut();
        }
        let cache = &raw mut CACHE;
        (*cache).head[c] = (*chain).next;
        (*cache).len[c] = got as u32 - 1;
        chain.cast()
    }
}

/// Returns the `n` blocks of the list `chain` (class `c`) to their slabs.
///
/// # Safety
/// The blocks are of class `c`, out of their slabs, and no longer used.
unsafe fn give_back(c: usize, mut chain: *mut Free, n: usize) {
    let shift = SLAB_SHIFT[c];
    let base = BASE.load(Relaxed);
    let mut st = CLASS[c].lock();
    // SAFETY: by the contract; the class lock owns the class's slabs.
    unsafe {
        while !chain.is_null() {
            let b = chain;
            chain = (*b).next;
            let i = ((((b as usize - base) >> shift) << shift) >> GRANULE_SHIFT) as u32;
            let s = meta(i);
            (*b).next = (*s).free;
            (*s).free = b;
            (*s).used -= 1;
            if (*s).used == 0 {
                if (*s).listed {
                    unlink(&mut st, i);
                }
                release_slab(c, i);
            } else if !(*s).listed {
                link(&mut st, i);
            }
        }
        st.out -= n;
    }
}

/// The cache of class `c` is over its cap: keeps the most recently freed half, returns the rest.
#[cold]
#[inline(never)]
unsafe fn flush(c: usize) {
    let keep = CAP[c] as usize / 2;
    // SAFETY: the calling thread's cache, which holds more than `keep` blocks of class `c`.
    unsafe {
        let cache = &raw mut CACHE;
        let mut last = (*cache).head[c];
        for _ in 1..keep {
            last = (*last).next;
        }
        let n = (*cache).len[c] as usize - keep;
        let tail = (*last).next;
        (*last).next = null_mut();
        (*cache).len[c] = keep as u32;
        give_back(c, tail, n);
    }
}

/// Returns the calling thread's whole cache to the slabs (thread exit, [`trim`]).
pub(crate) fn release_cache() {
    // SAFETY: the calling thread's cache; its blocks are free.
    unsafe {
        let cache = &raw mut CACHE;
        for c in 0..CLASSES {
            let n = (*cache).len[c] as usize;
            if n != 0 {
                let chain = (*cache).head[c];
                (*cache).head[c] = null_mut();
                (*cache).len[c] = 0;
                give_back(c, chain, n);
            }
        }
    }
}

/// Gives the calling thread's cached blocks back to their slabs, every warm slab's pages and every cached large
/// mapping back to the OS. Other threads' caches stay (up to 32 KiB per class each). The syscalls run outside
/// the locks, so allocating threads only wait for list splices.
pub fn trim() {
    release_cache();
    large_drain(0);
    let base = BASE.load(Acquire);
    if base == 0 {
        return;
    }
    for k in 0..5 {
        let bytes = 1usize << (GRANULE_SHIFT as usize + k);
        // Detach the warm list, decommit it unlocked, splice it onto the cold list.
        let head = {
            let mut g = GLOBAL.lock();
            let head = core::mem::replace(&mut g.warm[k], NONE);
            if head == NONE {
                continue;
            }
            head
        };
        let (mut i, mut tail, mut n) = (head, head, 0usize);
        while i != NONE {
            // SAFETY: the detached slabs are this call's alone; their metadata is committed.
            unsafe {
                sys::decommit((base + ((i as usize) << GRANULE_SHIFT)) as *mut u8, bytes);
                tail = i;
                i = (*meta(i)).next;
            }
            n += 1;
        }
        let mut g = GLOBAL.lock();
        g.pooled -= n * bytes;
        // SAFETY: `tail` ends the detached list; the cold list belongs to the global lock, which is held.
        unsafe { (*meta(tail)).next = g.cold[k] };
        g.cold[k] = head;
    }
}

/// What the allocator holds, in bytes.
#[derive(Clone, Copy, Default)]
pub struct Stats {
    /// Small blocks out (live, or cached by a thread).
    pub small: usize,
    /// Committed bytes not out: free space in class slabs, warm empty slabs and cached large mappings.
    pub free: usize,
    /// Pages mapped for live large blocks.
    pub large: usize,
}

/// A snapshot of [`Stats`] (each class locked in turn, so not one instant).
pub fn stats() -> Stats {
    let small: usize = (0..CLASSES)
        .map(|c| CLASS[c].lock().out * SIZE[c] as usize)
        .sum();
    let cached = LARGE_CACHE.lock().bytes;
    let g = GLOBAL.lock();
    Stats {
        small,
        free: (g.active + g.pooled).saturating_sub(small) + cached,
        large: LARGE.load(Relaxed),
    }
}

/// Large blocks: whole pages of their own.
#[inline(always)]
fn pages(size: usize) -> usize {
    (size + PAGE - 1) & !(PAGE - 1)
}

/// Freed large mappings, oldest first: start and length (a page multiple) per slot.
struct LargeCache {
    ptr: [usize; LARGE_SLOTS],
    len: [usize; LARGE_SLOTS],
    n: usize,
    bytes: usize,
}

static LARGE_CACHE: Mutex<LargeCache> = Mutex::new(LargeCache {
    ptr: [0; LARGE_SLOTS],
    len: [0; LARGE_SLOTS],
    n: 0,
    bytes: 0,
});

impl LargeCache {
    /// Removes slot `j`, keeping the age order.
    #[inline]
    fn remove(&mut self, j: usize) -> (usize, usize) {
        let e = (self.ptr[j], self.len[j]);
        self.ptr.copy_within(j + 1..self.n, j);
        self.len.copy_within(j + 1..self.n, j);
        self.n -= 1;
        self.bytes -= e.1;
        e
    }
}

/// Unmaps cached mappings, oldest first, until at most `keep_bytes` remain (`keep_bytes == 0`: all). The unmaps
/// run unlocked, a few slots at a time.
fn large_drain(keep_bytes: usize) {
    loop {
        let mut out = [(0usize, 0usize); 8];
        let mut m = 0;
        {
            let mut lc = LARGE_CACHE.lock();
            while m < out.len() && lc.n != 0 && (keep_bytes == 0 || lc.bytes > keep_bytes) {
                out[m] = lc.remove(0);
                m += 1;
            }
        }
        for &(p, len) in &out[..m] {
            // SAFETY: a cached mapping with at most the cache's alignment, now unreferenced.
            unsafe { sys::unmap(p as *mut u8, len, PAGE) };
        }
        if m < out.len() {
            return;
        }
    }
}

/// Whether a freed large block of this alignment can be cached (reused for any page-aligned request).
#[inline(always)]
fn cacheable(align: usize) -> bool {
    align <= PAGE
}

#[cold]
#[inline(never)]
unsafe fn large_alloc(size: usize, align: usize) -> *mut u8 {
    let len = pages(size);
    if cacheable(align) && len <= LARGE_KEEP {
        let hit = {
            let mut lc = LARGE_CACHE.lock();
            // The smallest cached mapping holding `len`, and at most twice it.
            let mut best = usize::MAX;
            let mut bj = 0;
            for (j, &l) in lc.len[..lc.n].iter().enumerate() {
                if l >= len && l <= 2 * len && l < best {
                    best = l;
                    bj = j;
                }
            }
            (best != usize::MAX).then(|| lc.remove(bj))
        };
        if let Some((p, l)) = hit {
            if l > len {
                // SAFETY: the surplus pages of a mapping this call owns.
                unsafe { sys::shrink(p as *mut u8, l, len) };
            }
            LARGE.fetch_add(len, Relaxed);
            return p as *mut u8;
        }
    }
    // SAFETY: a fresh mapping.
    let p = unsafe { sys::map(len, align) };
    if !p.is_null() {
        LARGE.fetch_add(len, Relaxed);
    }
    p
}

/// A large block of `size` bytes with fresh zero pages (never from the cache).
#[cold]
#[inline(never)]
unsafe fn large_alloc_zeroed(size: usize, align: usize) -> *mut u8 {
    let len = pages(size);
    // SAFETY: a fresh mapping.
    let p = unsafe { sys::map(len, align) };
    if !p.is_null() {
        LARGE.fetch_add(len, Relaxed);
    }
    p
}

#[cold]
#[inline(never)]
unsafe fn large_free(p: *mut u8, size: usize, align: usize) {
    let len = pages(size);
    LARGE.fetch_sub(len, Relaxed);
    if cacheable(align) && len <= LARGE_KEEP {
        let (evicted, over) = {
            let mut lc = LARGE_CACHE.lock();
            let evicted = (lc.n == LARGE_SLOTS).then(|| lc.remove(0));
            let n = lc.n;
            lc.ptr[n] = p as usize;
            lc.len[n] = len;
            lc.n += 1;
            lc.bytes += len;
            (evicted, lc.bytes > LARGE_KEEP)
        };
        if let Some((q, l)) = evicted {
            // SAFETY: the evicted mapping, now unreferenced.
            unsafe { sys::unmap(q as *mut u8, l, PAGE) };
        }
        if over {
            large_drain(LARGE_KEEP);
        }
        return;
    }
    // SAFETY: the mapping `large_alloc` made for this layout.
    unsafe { sys::unmap(p, len, align) };
}

/// Out of memory (or address space): abort. Containers call this for capacity overflow too.
#[cold]
#[inline(never)]
pub fn oom() -> ! {
    crate::process::abort()
}

/// A block of at least `l.size()` bytes aligned to `l.align()`, uninitialised. `l` is non-zero-sized.
///
/// # Safety
/// Free it with [`dealloc`] (or resize it with [`realloc`]) with the same layout.
#[inline]
pub unsafe fn alloc(l: Layout) -> *mut u8 {
    debug_assert!(l.size() != 0);
    let s = effective(&l);
    let p = if s > MAX_SMALL {
        // SAFETY: a non-zero layout.
        unsafe { large_alloc(l.size(), l.align()) }
    } else {
        let c = class_of(s);
        // SAFETY: the calling thread's cache.
        unsafe {
            let cache = &raw mut CACHE;
            let b = (*cache).head[c];
            if b.is_null() {
                refill(c)
            } else {
                (*cache).head[c] = (*b).next;
                (*cache).len[c] -= 1;
                b.cast()
            }
        }
    };
    if p.is_null() {
        oom();
    }
    p
}

/// [`alloc`], with the bytes zeroed. Large blocks are fresh mapped pages, zero without a clear.
///
/// # Safety
/// As [`alloc`].
#[inline]
pub unsafe fn alloc_zeroed(l: Layout) -> *mut u8 {
    debug_assert!(l.size() != 0);
    if effective(&l) > MAX_SMALL {
        // SAFETY: a non-zero layout.
        let p = unsafe { large_alloc_zeroed(l.size(), l.align()) };
        if p.is_null() {
            oom();
        }
        return p;
    }
    // SAFETY: a non-zero layout; the block holds `l.size()` bytes.
    unsafe {
        let p = alloc(l);
        p.write_bytes(0, l.size());
        p
    }
}

/// Frees a block [`alloc`] (or [`realloc`]) returned for layout `l`.
///
/// # Safety
/// `p` is such a live block and `l` its layout.
#[inline]
pub unsafe fn dealloc(p: *mut u8, l: Layout) {
    let s = effective(&l);
    if s > MAX_SMALL {
        // SAFETY: a large block of this layout.
        return unsafe { large_free(p, l.size(), l.align()) };
    }
    let c = class_of(s);
    // SAFETY: the calling thread's cache; `p` is a free block of class `c`.
    unsafe {
        let cache = &raw mut CACHE;
        let b = p.cast::<Free>();
        (*b).next = (*cache).head[c];
        (*cache).head[c] = b;
        (*cache).len[c] += 1;
        if (*cache).len[c] > u32::from(CAP[c]) {
            flush(c);
        }
    }
}

/// Resizes block `p` of layout `l` to `new_size` (non-zero) bytes of the same alignment, keeping the first
/// `min(l.size(), new_size)` bytes. Stays in place within one size class or page count; Linux moves large
/// blocks by remapping, without a copy.
///
/// # Safety
/// `p` is a live block of layout `l`; afterwards only the returned block (layout `new_size`, `l.align()`) is.
#[inline]
pub unsafe fn realloc(p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
    debug_assert!(new_size != 0);
    // SAFETY: `new_size` rounded to `l.align()` does not overflow `isize` (the callers' capacities are `u32`).
    let nl = unsafe { Layout::from_size_align_unchecked(new_size, l.align()) };
    let (old, new) = (effective(&l), effective(&nl));
    if old <= MAX_SMALL && new <= MAX_SMALL && class_of(old) == class_of(new) {
        return p;
    }
    if old > MAX_SMALL && new > MAX_SMALL {
        if pages(l.size()) == pages(new_size) {
            return p;
        }
        // SAFETY: the mapping of this layout; on success the old pages are the new mapping's.
        if let Some(q) = unsafe { sys::remap(p, pages(l.size()), pages(new_size), l.align()) } {
            LARGE.fetch_add(pages(new_size), Relaxed);
            LARGE.fetch_sub(pages(l.size()), Relaxed);
            return q;
        }
    }
    // SAFETY: `nl` is non-zero; `p` holds `l.size()` bytes and is freed with its layout.
    unsafe {
        let q = alloc(nl);
        core::ptr::copy_nonoverlapping(p, q, l.size().min(new_size));
        dealloc(p, l);
        q
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use crate::sys::linux::*;

    const PROT_RW: usize = 3;
    const MAP_PRIVATE_ANON: usize = 0x22;
    const MAP_NORESERVE: usize = 0x4000;
    const MADV_DONTNEED: usize = 4;
    const MREMAP_MAYMOVE: usize = 1;

    unsafe fn mmap(len: usize, flags: usize) -> *mut u8 {
        // SAFETY: an anonymous mapping.
        let p = unsafe {
            syscall6(
                SYS_MMAP,
                0,
                len,
                PROT_RW,
                MAP_PRIVATE_ANON | flags,
                usize::MAX,
                0,
            )
        };
        if p < 0 {
            core::ptr::null_mut()
        } else {
            p as *mut u8
        }
    }

    /// Address space for the region; pages are committed on first touch (no swap reserved).
    pub fn reserve(len: usize) -> *mut u8 {
        // SAFETY: an anonymous mapping.
        unsafe { mmap(len, MAP_NORESERVE) }
    }

    /// Nothing to do: the region's pages are committed on first touch.
    #[inline(always)]
    pub unsafe fn commit(_: *mut u8, _: usize) -> bool {
        true
    }

    pub unsafe fn decommit(p: *mut u8, len: usize) {
        // SAFETY: by the caller; the range stays mapped and reads zero afterwards.
        unsafe { syscall3(SYS_MADVISE, p as usize, len, MADV_DONTNEED) };
    }

    /// Zeroed pages of `len` bytes (a multiple of the page size) aligned to `align`.
    pub unsafe fn map(len: usize, align: usize) -> *mut u8 {
        // SAFETY: fresh mappings; the trimmed ends are ours.
        unsafe {
            if align <= super::PAGE {
                return mmap(len, 0);
            }
            let p = mmap(len + align, 0);
            if p.is_null() {
                return p;
            }
            let start = (p as usize + align - 1) & !(align - 1);
            let head = start - p as usize;
            if head != 0 {
                syscall2(SYS_MUNMAP, p as usize, head);
            }
            let tail = align - head;
            if tail != 0 {
                syscall2(SYS_MUNMAP, start + len, tail);
            }
            start as *mut u8
        }
    }

    pub unsafe fn unmap(p: *mut u8, len: usize, _align: usize) {
        // SAFETY: by the caller.
        unsafe { syscall2(SYS_MUNMAP, p as usize, len) };
    }

    /// Gives back the pages of the page-aligned mapping `p` past `new` bytes (of `old`).
    pub unsafe fn shrink(p: *mut u8, old: usize, new: usize) {
        // SAFETY: by the caller.
        unsafe { syscall2(SYS_MUNMAP, p as usize + new, old - new) };
    }

    /// Resizes the mapping `p` of `old` bytes to `new` in place or by moving it (no copy); `None` when the
    /// alignment could be lost.
    pub unsafe fn remap(p: *mut u8, old: usize, new: usize, align: usize) -> Option<*mut u8> {
        if align > super::PAGE {
            return None;
        }
        // SAFETY: by the caller.
        let q = unsafe { syscall5(SYS_MREMAP, p as usize, old, new, MREMAP_MAYMOVE, 0) };
        (q >= 0).then_some(q as *mut u8)
    }
}

#[cfg(windows)]
mod sys {
    use crate::sys::windows::*;

    /// Address space for the region; slabs are committed one by one.
    pub fn reserve(len: usize) -> *mut u8 {
        // SAFETY: a fresh reservation.
        unsafe { VirtualAlloc(core::ptr::null_mut(), len, MEM_RESERVE, PAGE_NOACCESS).cast() }
    }

    /// False when the commit limit refuses the pages.
    pub unsafe fn commit(p: *mut u8, len: usize) -> bool {
        // SAFETY: by the caller: a range of the reservation.
        unsafe { !VirtualAlloc(p.cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null() }
    }

    pub unsafe fn decommit(p: *mut u8, len: usize) {
        // SAFETY: by the caller.
        unsafe { VirtualFree(p.cast(), len, MEM_DECOMMIT) };
    }

    /// Zeroed pages of `len` bytes aligned to `align`. Mappings are 64 KiB aligned; a larger alignment
    /// over-allocates by `align` and keeps the mapping's start in the word before the block.
    pub unsafe fn map(len: usize, align: usize) -> *mut u8 {
        // SAFETY: fresh mappings; the word before an over-aligned block lies inside its mapping.
        unsafe {
            if align <= 1 << 16 {
                return VirtualAlloc(
                    core::ptr::null_mut(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .cast();
            }
            let p = VirtualAlloc(
                core::ptr::null_mut(),
                len + align,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            if p.is_null() {
                return p;
            }
            let start = (p as usize + 1).next_multiple_of(align) as *mut u8;
            start.cast::<*mut u8>().sub(1).write(p);
            start
        }
    }

    pub unsafe fn unmap(p: *mut u8, _len: usize, align: usize) {
        // SAFETY: by the caller: a block from `map` with this alignment.
        unsafe {
            let base = if align <= 1 << 16 {
                p
            } else {
                p.cast::<*mut u8>().sub(1).read()
            };
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }

    /// Decommits the pages of the mapping `p` past `new` bytes (of `old`); `MEM_RELEASE` of the start frees them
    /// with the rest. The mapping's length stays `old` in address space, so it is cached again as `new` bytes.
    pub unsafe fn shrink(p: *mut u8, old: usize, new: usize) {
        // SAFETY: by the caller.
        unsafe { VirtualFree(p.add(new).cast(), old - new, MEM_DECOMMIT) };
    }

    pub unsafe fn remap(_: *mut u8, _: usize, _: usize, _: usize) -> Option<*mut u8> {
        None
    }
}
