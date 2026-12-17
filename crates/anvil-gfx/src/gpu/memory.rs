//! Device memory: blocks per memory type, sub-allocated by an O(1) two-level-bin offset allocator
//! (Sebastian Aaltonen's OffsetAllocator).
//!
//! Every memory type has two pools (one for linear resources, buffers, and one for optimal-tiling images, so
//! `bufferImageGranularity` never applies) per priority class. With `VK_EXT_memory_priority` enabled there are
//! three classes, and every `vkAllocateMemory` chains the class's priority: render targets and depth (1.0),
//! other device-local resources (0.5), host-visible staging and readback (0.0). A block belongs to one class, so
//! an allocation lands in a block of its own class. Without the extension there is one class and no priority
//! struct. A pool's blocks start at 64 MiB and double up to 512 MiB (small heaps
//! cap them lower). A resource that asks for a dedicated allocation (`VkMemoryDedicatedRequirements`), is larger
//! than half a block, or is an upload staging buffer gets its own `VkDeviceMemory` (with its class's priority).
//! Host-visible memory is mapped for good: a sub-allocation's pointer is its block's base plus its offset.
//!
//! Where a resource lives is a [`Place`]: device-local, upload staging (host-visible, coherent, not device-local)
//! (with `upload-rebar`: also static data, host-visible and device-local only, in the normal priority class, and
//! only on a heap larger than 256 MiB: not the small window of a non-resizable BAR)
//! or readback (host-visible, coherent, cached when available). Memory is never non-coherent: the layer has no
//! flush / invalidate.

use anvil_platform::vec::Vec;
use core::ffi::c_void;
use core::ptr::{null, null_mut};

use anvil_vk as vk;

use super::conv::align_up;

const UNIT: u64 = 256;
const FIRST_BLOCK: u64 = 64 << 20;
const MAX_BLOCK: u64 = 512 << 20;
const NONE: u32 = u32::MAX;
/// Priority classes: low (host-visible), normal (device-local), high (render targets).
const CLASSES: usize = 3;
const PRIORITIES: [f32; CLASSES] = [0.0, 0.5, 1.0];

// ---- the offset allocator ----

const MANTISSA_BITS: u32 = 3;
const MANTISSA_VALUE: u32 = 1 << MANTISSA_BITS;
const MANTISSA_MASK: u32 = MANTISSA_VALUE - 1;
const LEAF_BINS: u32 = 8;
const NUM_BINS: usize = 32 * LEAF_BINS as usize;

fn bin_round_up(size: u32) -> u32 {
    let (mut exp, mut mantissa) = (0, size);
    if size >= MANTISSA_VALUE {
        let highest = 31 - size.leading_zeros();
        let start = highest - MANTISSA_BITS;
        exp = start + 1;
        mantissa = (size >> start) & MANTISSA_MASK;
        if size & ((1 << start) - 1) != 0 {
            mantissa += 1;
        }
    }
    // A mantissa overflow carries into the exponent, which is the right bin.
    (exp << MANTISSA_BITS) + mantissa
}

/// The bin a free range of `size` is filed under: the largest bin not above it.
fn bin_round_down(size: u32) -> u32 {
    let (mut exp, mut mantissa) = (0, size);
    if size >= MANTISSA_VALUE {
        let highest = 31 - size.leading_zeros();
        let start = highest - MANTISSA_BITS;
        exp = start + 1;
        mantissa = (size >> start) & MANTISSA_MASK;
    }
    (exp << MANTISSA_BITS) | mantissa
}

fn lowest_set_bit_from(mask: u32, start: u32) -> u32 {
    if start >= 32 {
        return NONE;
    }
    let after = mask & !((1u32 << start) - 1);
    if after == 0 {
        NONE
    } else {
        after.trailing_zeros()
    }
}

#[derive(Clone, Copy)]
struct Node {
    offset: u32,
    size: u32,
    bin_prev: u32,
    bin_next: u32,
    neighbor_prev: u32,
    neighbor_next: u32,
    used: bool,
}

pub(super) struct OffsetAllocator {
    size: u32,
    free_storage: u32,
    used_bins_top: u32,
    used_bins: [u8; 32],
    bin_heads: [u32; NUM_BINS],
    nodes: Vec<Node>,
    free_nodes: Vec<u32>,
}

impl OffsetAllocator {
    fn new(size: u32) -> Self {
        let mut a = Self {
            size,
            free_storage: 0,
            used_bins_top: 0,
            used_bins: [0; 32],
            bin_heads: [NONE; NUM_BINS],
            nodes: Vec::new(),
            free_nodes: Vec::new(),
        };
        a.insert_free(size, 0);
        a
    }

    fn is_empty(&self) -> bool {
        self.free_storage == self.size
    }

    fn new_node(&mut self) -> u32 {
        if let Some(n) = self.free_nodes.pop() {
            return n;
        }
        self.nodes.push(Node {
            offset: 0,
            size: 0,
            bin_prev: NONE,
            bin_next: NONE,
            neighbor_prev: NONE,
            neighbor_next: NONE,
            used: false,
        });
        (self.nodes.len() - 1) as u32
    }

    fn insert_free(&mut self, size: u32, offset: u32) -> u32 {
        let bin = bin_round_down(size) as usize;
        let (top, leaf) = (bin as u32 >> MANTISSA_BITS, bin as u32 & MANTISSA_MASK);
        if self.bin_heads[bin] == NONE {
            self.used_bins[top as usize] |= 1 << leaf;
            self.used_bins_top |= 1 << top;
        }
        let head = self.bin_heads[bin];
        let n = self.new_node();
        self.nodes[n as usize] = Node {
            offset,
            size,
            bin_prev: NONE,
            bin_next: head,
            neighbor_prev: NONE,
            neighbor_next: NONE,
            used: false,
        };
        if head != NONE {
            self.nodes[head as usize].bin_prev = n;
        }
        self.bin_heads[bin] = n;
        self.free_storage += size;
        n
    }

    fn remove_free(&mut self, n: u32) {
        self.unlink_free(n);
        self.free_nodes.push(n);
    }

    /// Takes free node `n` out of its bin (its storage no longer counts as free); the node itself stays.
    fn unlink_free(&mut self, n: u32) {
        let node = self.nodes[n as usize];
        if node.bin_prev != NONE {
            self.nodes[node.bin_prev as usize].bin_next = node.bin_next;
            if node.bin_next != NONE {
                self.nodes[node.bin_next as usize].bin_prev = node.bin_prev;
            }
        } else {
            let bin = bin_round_down(node.size) as usize;
            self.bin_heads[bin] = node.bin_next;
            if node.bin_next != NONE {
                self.nodes[node.bin_next as usize].bin_prev = NONE;
            }
            if self.bin_heads[bin] == NONE {
                self.clear_bin_bit(bin);
            }
        }
        self.free_storage -= node.size;
    }

    fn clear_bin_bit(&mut self, bin: usize) {
        let (top, leaf) = (bin >> MANTISSA_BITS, bin & MANTISSA_MASK as usize);
        self.used_bins[top] &= !(1 << leaf);
        if self.used_bins[top] == 0 {
            self.used_bins_top &= !(1 << top);
        }
    }

    /// `size` units: `(offset, node)`, `None` when no free range is large enough.
    fn allocate(&mut self, size: u32) -> Option<(u32, u32)> {
        let min_bin = bin_round_up(size);
        let (min_top, min_leaf) = (min_bin >> MANTISSA_BITS, min_bin & MANTISSA_MASK);
        let mut top = min_top;
        let mut leaf = NONE;
        if min_top < 32 && self.used_bins_top & (1 << min_top) != 0 {
            leaf = lowest_set_bit_from(u32::from(self.used_bins[min_top as usize]), min_leaf);
        }
        let n = if leaf == NONE {
            top = lowest_set_bit_from(self.used_bins_top, min_top + 1);
            if top != NONE {
                let leaf = self.used_bins[top as usize].trailing_zeros();
                self.bin_heads[((top << MANTISSA_BITS) | leaf) as usize]
            } else {
                // No bin above the rounded-up one is filed: a range in the rounded-down bin may still hold
                // `size` (its members span a range of sizes), so walk that one chain.
                let down = bin_round_down(size) as usize;
                let mut n = if down < NUM_BINS {
                    self.bin_heads[down]
                } else {
                    NONE
                };
                while n != NONE && self.nodes[n as usize].size < size {
                    n = self.nodes[n as usize].bin_next;
                }
                if n == NONE {
                    return None;
                }
                n
            }
        } else {
            self.bin_heads[((top << MANTISSA_BITS) | leaf) as usize]
        };
        let node = self.nodes[n as usize];
        let total = node.size;
        self.unlink_free(n);
        self.nodes[n as usize].size = size;
        self.nodes[n as usize].used = true;
        let rest = total - size;
        if rest > 0 {
            let r = self.insert_free(rest, node.offset + size);
            if node.neighbor_next != NONE {
                self.nodes[node.neighbor_next as usize].neighbor_prev = r;
            }
            self.nodes[r as usize].neighbor_prev = n;
            self.nodes[r as usize].neighbor_next = node.neighbor_next;
            self.nodes[n as usize].neighbor_next = r;
        }
        Some((node.offset, n))
    }

    fn free(&mut self, n: u32) {
        let node = self.nodes[n as usize];
        debug_assert!(node.used);
        let (mut offset, mut size) = (node.offset, node.size);
        let (mut prev, mut next) = (node.neighbor_prev, node.neighbor_next);
        if prev != NONE && !self.nodes[prev as usize].used {
            let p = self.nodes[prev as usize];
            offset = p.offset;
            size += p.size;
            self.remove_free(prev);
            prev = p.neighbor_prev;
        }
        if next != NONE && !self.nodes[next as usize].used {
            let nx = self.nodes[next as usize];
            size += nx.size;
            self.remove_free(next);
            next = nx.neighbor_next;
        }
        self.free_nodes.push(n);
        let merged = self.insert_free(size, offset);
        if next != NONE {
            self.nodes[merged as usize].neighbor_next = next;
            self.nodes[next as usize].neighbor_prev = merged;
        }
        if prev != NONE {
            self.nodes[merged as usize].neighbor_prev = prev;
            self.nodes[prev as usize].neighbor_next = merged;
        }
    }
}

// ---- blocks, pools, the allocator ----

/// A host pointer into mapped memory (null when the memory is not host-visible).
#[derive(Clone, Copy)]
pub(super) struct MappedPtr(pub(super) *mut u8);

// SAFETY: the pointer is a plain address into memory mapped for the device's lifetime; the layer's own
// synchronisation (frame fences) decides who reads and writes it.
unsafe impl Send for MappedPtr {}
// SAFETY: as above.
unsafe impl Sync for MappedPtr {}

impl MappedPtr {
    pub(super) const NULL: Self = Self(null_mut());

    fn add(self, offset: u64) -> Self {
        if self.0.is_null() {
            self
        } else {
            // SAFETY: `offset` is inside the mapped block.
            Self(unsafe { self.0.add(offset as usize) })
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Allocation {
    pub(super) memory: vk::DeviceMemory,
    pub(super) offset: u64,
    pub(super) mapped: MappedPtr,
    memory_type: u32,
    /// Index into the memory type's pools: class and tiling (see [`Allocator::slot`]).
    slot: u8,
    /// The block's index in its pool, or [`NONE`] for a dedicated allocation.
    block: u32,
    node: u32,
}

struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    allocator: OffsetAllocator,
    mapped: MappedPtr,
}

struct Pool {
    /// A freed block leaves a `None` so the others keep their indices.
    blocks: Vec<Option<Block>>,
    next_size: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Place {
    /// `DEVICE_LOCAL`, preferably not host-visible.
    Device,
    /// Host-visible and coherent, preferably in system memory: the staging buffers.
    Upload,
    /// Host-visible and coherent, preferably also `DEVICE_LOCAL`: the per-frame arena the CPU writes and the GPU
    /// reads.
    Stream,
    /// Host-visible and coherent, preferably cached: readback buffers.
    Readback,
    /// Host-visible, coherent and `DEVICE_LOCAL`, on a heap past [`STATIC_MIN_HEAP`], and nothing else (the request
    /// fails where there is no such type): static data the CPU writes once, straight into the memory the GPU reads.
    #[cfg(feature = "upload-rebar")]
    Static,
}

/// A heap this small is the window of a non-resizable BAR, which the frame arenas need.
#[cfg(feature = "upload-rebar")]
const STATIC_MIN_HEAP: u64 = 256 << 20;

impl Place {
    /// Placed in device memory: the normal priority class.
    const fn resident(self) -> bool {
        match self {
            Place::Device => true,
            #[cfg(feature = "upload-rebar")]
            Place::Static => true,
            _ => false,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Owner {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

pub(super) struct Request {
    pub(super) reqs: vk::MemoryRequirements,
    pub(super) place: Place,
    pub(super) linear: bool,
    /// The resource is a render target or depth attachment (the highest priority class).
    pub(super) render_target: bool,
    /// The driver prefers or requires a dedicated allocation, or the caller wants one.
    pub(super) dedicated: bool,
    pub(super) owner: Owner,
}

/// The memory type for `place` among those in `type_bits`: the first of the place's tiers that has one.
fn pick_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    place: Place,
) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    // (must have, must not have), tried in order.
    let tiers: &[(F, F)] = match place {
        Place::Device => &[
            (F::DEVICE_LOCAL, F::HOST_VISIBLE),
            (F::DEVICE_LOCAL, F::empty()),
            (F::empty(), F::empty()),
        ],
        Place::Upload => &[(host, F::DEVICE_LOCAL), (host, F::empty())],
        Place::Stream => &[
            (host | F::DEVICE_LOCAL, F::empty()),
            (host, F::DEVICE_LOCAL),
            (host, F::empty()),
        ],
        Place::Readback => &[(host | F::HOST_CACHED, F::empty()), (host, F::empty())],
        #[cfg(feature = "upload-rebar")]
        Place::Static => &[(host | F::DEVICE_LOCAL, F::empty())],
    };
    let min_heap = match place {
        #[cfg(feature = "upload-rebar")]
        Place::Static => STATIC_MIN_HEAP,
        _ => 0,
    };
    tiers.iter().find_map(|&(want, avoid)| {
        (0..props.memory_type_count).find(|&i| {
            let ty = props.memory_types[i as usize];
            type_bits & (1 << i) != 0
                && ty.property_flags.contains(want)
                && ty.property_flags.bits() & avoid.bits() == 0
                && props.memory_heaps[ty.heap_index as usize].size > min_heap
        })
    })
}

pub(super) struct Allocator {
    props: vk::PhysicalDeviceMemoryProperties,
    /// `[class][linear, optimal]` per memory type, flattened: see [`Allocator::slot`].
    pools: Vec<[Pool; CLASSES * 2]>,
    /// `VK_EXT_memory_priority` is enabled: allocations are split by class and chain their priority.
    priority: bool,
    /// Some memory type qualifies for [`Place::Static`]: without one, `upload-rebar` creates nothing to probe.
    #[cfg(feature = "upload-rebar")]
    pub(super) has_static: bool,
}

pub(super) struct Raw<'a> {
    pub(super) device: vk::Device,
    pub(super) fns: &'a vk::DeviceFns,
}

impl Allocator {
    pub(super) fn new(props: vk::PhysicalDeviceMemoryProperties, priority: bool) -> Self {
        let pools = (0..props.memory_type_count)
            .map(|_| {
                core::array::from_fn(|_| Pool {
                    blocks: Vec::new(),
                    next_size: FIRST_BLOCK,
                })
            })
            .collect();
        Self {
            #[cfg(feature = "upload-rebar")]
            has_static: pick_type(&props, !0, Place::Static).is_some(),
            props,
            pools,
            priority,
        }
    }

    /// The pool slot of a request: priority class (always 0 without the extension) times two plus the tiling.
    fn slot(&self, req: &Request) -> usize {
        let class = if !self.priority || !req.place.resident() {
            0
        } else if req.render_target {
            2
        } else {
            1
        };
        class * 2 + usize::from(!req.linear)
    }

    fn priority_of(&self, slot: usize) -> Option<f32> {
        self.priority.then(|| PRIORITIES[slot / 2])
    }

    pub(super) fn allocate(
        &mut self,
        raw: &Raw<'_>,
        req: &Request,
    ) -> Result<Allocation, vk::VkResult> {
        let ty = pick_type(&self.props, req.reqs.memory_type_bits, req.place)
            .ok_or(vk::VkResult::ERROR_FEATURE_NOT_PRESENT)?;
        let pool_index = self.slot(req);
        let priority = self.priority_of(pool_index);
        let heap = self.props.memory_types[ty as usize].heap_index as usize;
        let heap_size = self.props.memory_heaps[heap].size;
        let block_size = self.pools[ty as usize][pool_index]
            .next_size
            .min((heap_size / 8).max(16 << 20));
        let size = req.reqs.size;
        if req.dedicated || size > block_size / 2 {
            return self.allocate_dedicated(raw, req, ty, pool_index);
        }
        let align = req.reqs.alignment.max(1);
        // Units are 256-aligned inside a block, so only larger alignments need slack.
        let slack = align.saturating_sub(UNIT);
        let units = (size + slack).div_ceil(UNIT) as u32;
        let found = self.pools[ty as usize][pool_index]
            .blocks
            .iter_mut()
            .enumerate()
            .find_map(|(i, b)| {
                let b = b.as_mut()?;
                let (off, node) = b.allocator.allocate(units)?;
                Some((i, off, node, b.memory, b.mapped))
            });
        let (block, off, node, memory, mapped) = match found {
            Some(f) => f,
            None => {
                let need = u64::from(units) * UNIT;
                let (memory, actual) = match Self::allocate_memory(
                    raw,
                    block_size.max(need),
                    ty,
                    None,
                    priority,
                    req.linear,
                ) {
                    Ok(m) => (m, block_size.max(need)),
                    // A full block does not fit (a small or busy heap): the exact need may.
                    Err(_) => (
                        Self::allocate_memory(raw, need, ty, None, priority, req.linear)?,
                        need,
                    ),
                };
                let mapped = self.map_block(raw, memory, ty)?;
                let mut fresh = Block {
                    memory,
                    size: actual,
                    allocator: OffsetAllocator::new((actual / UNIT) as u32),
                    mapped,
                };
                // A fresh block always has room: it is at least `need` bytes.
                let (off, node) = fresh
                    .allocator
                    .allocate(units)
                    .expect("fresh block holds requested units");
                let pool = &mut self.pools[ty as usize][pool_index];
                pool.next_size = (pool.next_size * 2).min(MAX_BLOCK);
                let i = match pool.blocks.iter().position(Option::is_none) {
                    Some(i) => {
                        pool.blocks[i] = Some(fresh);
                        i
                    }
                    None => {
                        pool.blocks.push(Some(fresh));
                        pool.blocks.len() - 1
                    }
                };
                (i, off, node, memory, mapped)
            }
        };
        let offset = align_up(u64::from(off) * UNIT, align);
        Ok(Allocation {
            memory,
            offset,
            mapped: mapped.add(offset),
            memory_type: ty,
            slot: pool_index as u8,
            block: block as u32,
            node,
        })
    }

    fn allocate_memory(
        raw: &Raw<'_>,
        size: u64,
        ty: u32,
        dedicated: Option<&vk::MemoryDedicatedAllocateInfo>,
        priority: Option<f32>,
        address: bool,
    ) -> Result<vk::DeviceMemory, vk::VkResult> {
        let mut info = vk::MemoryAllocateInfo::default();
        info.allocation_size = size;
        info.memory_type_index = ty;
        if let Some(d) = dedicated {
            info.p_next = (d as *const vk::MemoryDedicatedAllocateInfo).cast::<c_void>();
        }
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default();
        if let Some(p) = priority {
            prio.priority = p;
            prio.p_next = info.p_next;
            info.p_next = (&raw const prio).cast::<c_void>();
        }
        // Buffers are created with `SHADER_DEVICE_ADDRESS`, so their memory must allow addresses.
        let mut flags = vk::MemoryAllocateFlagsInfo::default();
        if address {
            flags.flags = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
            flags.p_next = info.p_next;
            info.p_next = (&raw const flags).cast::<c_void>();
        }
        let mut memory = vk::DeviceMemory::NULL;
        // SAFETY: valid create info (the chain outlives the call) and `memory` is a valid out pointer.
        let r = unsafe { (raw.fns.allocate_memory)(raw.device, &info, null(), &mut memory) };
        if r == vk::VkResult::SUCCESS {
            Ok(memory)
        } else {
            Err(r)
        }
    }

    fn map_block(
        &self,
        raw: &Raw<'_>,
        memory: vk::DeviceMemory,
        ty: u32,
    ) -> Result<MappedPtr, vk::VkResult> {
        if !self.props.memory_types[ty as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            return Ok(MappedPtr::NULL);
        }
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: host-visible memory not mapped yet; `ptr` is a valid out pointer.
        let r = unsafe {
            (raw.fns.map_memory)(
                raw.device,
                memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
                &mut ptr,
            )
        };
        if r == vk::VkResult::SUCCESS {
            Ok(MappedPtr(ptr.cast()))
        } else {
            // SAFETY: the memory was allocated above and is unused.
            unsafe { (raw.fns.free_memory)(raw.device, memory, null()) };
            Err(r)
        }
    }

    fn allocate_dedicated(
        &mut self,
        raw: &Raw<'_>,
        req: &Request,
        ty: u32,
        slot: usize,
    ) -> Result<Allocation, vk::VkResult> {
        let mut d = vk::MemoryDedicatedAllocateInfo::default();
        match req.owner {
            Owner::Buffer(b) => d.buffer = b,
            Owner::Image(i) => d.image = i,
        }
        let size = req.reqs.size;
        let memory = Self::allocate_memory(
            raw,
            size,
            ty,
            Some(&d),
            self.priority_of(slot),
            matches!(req.owner, Owner::Buffer(_)),
        )?;
        let mapped = self.map_block(raw, memory, ty)?;
        Ok(Allocation {
            memory,
            offset: 0,
            mapped,
            memory_type: ty,
            slot: slot as u8,
            block: NONE,
            node: NONE,
        })
    }

    pub(super) fn free(&mut self, raw: &Raw<'_>, a: &Allocation) {
        if a.block == NONE {
            // SAFETY: a dedicated allocation, freed once (its resource is already destroyed).
            unsafe { (raw.fns.free_memory)(raw.device, a.memory, null()) };
        } else {
            let pool = &mut self.pools[a.memory_type as usize][usize::from(a.slot)];
            let block = pool.blocks[a.block as usize]
                .as_mut()
                .expect("a live allocation's block exists");
            block.allocator.free(a.node);
            // An empty block other than the pool's first goes back to the driver (the pool regrows from its size).
            if block.allocator.is_empty()
                && a.block != 0
                && let Some(b) = pool.blocks[a.block as usize].take()
            {
                // SAFETY: nothing lives in the block; the GPU is done with everything that did.
                unsafe { (raw.fns.free_memory)(raw.device, b.memory, null()) };
                pool.next_size = b.size.max(FIRST_BLOCK);
            }
        }
    }

    pub(super) fn destroy(&mut self, raw: &Raw<'_>) {
        for pair in &mut self.pools {
            for pool in pair {
                for b in pool.blocks.drain(..).flatten() {
                    debug_assert!(b.allocator.is_empty() && b.size > 0);
                    // SAFETY: the device is idle and no resource uses the block.
                    unsafe { (raw.fns.free_memory)(raw.device, b.memory, null()) };
                }
            }
        }
    }
}
