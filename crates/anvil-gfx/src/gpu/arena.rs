//! The per-frame bump arena: mapped memory that holds a frame's shader-visible data (views, globals, per-draw
//! records, bone palettes, particle and UI vertex data).
//!
//! Each frame slot owns one. Memory is [`Place::Stream`]: device-local and host-visible where the device has such a
//! type (resizable BAR, unified memory), host-visible otherwise; persistently mapped, coherent, written once and
//! only ever by the CPU in sequential order. Buffers carry `SHADER_DEVICE_ADDRESS | VERTEX | INDEX`, so an
//! allocation is a device address for the shaders and a [`BufferRange`] for vertex and index bindings.
//!
//! The first chunk is 16 MiB. An allocation that does not fit pushes a dedicated chunk of
//! `max(2 x the last chunk, request)`; the next frame's [`FrameArena::reset`] (after the slot's fence) replaces
//! several chunks with one of their summed size, so a steady scene settles on one chunk. The offset restarts at 0
//! each frame: nothing the arena returned outlives its frame.

use alloc::vec::Vec;

use anvil_vk as vk;

use super::device::Device;
use super::memory::{MappedPtr, Place};
use super::resources::{Buffer, BufferRange};
use super::types::BufferUsages;

const FIRST_CHUNK: u64 = 16 << 20;
const ALIGN: u64 = 16;

#[derive(Clone, Copy)]
pub struct ArenaRange {
    pub address: u64,
    pub range: BufferRange,
}

struct Chunk {
    buffer: Buffer,
    mapped: MappedPtr,
    size: u64,
    address: u64,
}

pub struct FrameArena {
    dev: Device,
    chunks: Vec<Chunk>,
    offset: u64,
}

impl FrameArena {
    pub(super) fn new(dev: Device) -> Self {
        let mut a = Self {
            dev,
            chunks: Vec::new(),
            offset: 0,
        };
        a.push_chunk(FIRST_CHUNK);
        a
    }

    fn push_chunk(&mut self, size: u64) {
        let d = self.dev.0;
        let usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
        let buffer = d.new_buffer(
            size,
            usage,
            BufferUsages::empty(),
            Place::Stream,
            true,
            Some("frame arena"),
        );
        self.chunks.push(Chunk {
            buffer,
            mapped: d.buffers.cold(buffer.0).alloc.mapped,
            size,
            address: d.buffers.hot(buffer.0).address,
        });
        self.offset = 0;
    }

    /// Starts a frame (the slot's fence was waited): several chunks become one of their summed size, and the
    /// offset restarts.
    pub(super) fn reset(&mut self) {
        if self.chunks.len() > 1 {
            let total = self.chunks.iter().map(|c| c.size).sum();
            self.release();
            self.push_chunk(total);
        }
        self.offset = 0;
    }

    pub(super) fn release(&mut self) {
        for c in self.chunks.drain(..) {
            self.dev.destroy_buffer(c.buffer);
        }
    }

    /// `size` bytes, 16-aligned: the bytes to fill (their contents are undefined) and where the GPU finds them.
    pub fn alloc(&mut self, size: usize) -> (&mut [u8], ArenaRange) {
        let size = (size as u64).next_multiple_of(ALIGN);
        let fits = self
            .chunks
            .last()
            .is_some_and(|c| self.offset + size <= c.size);
        if !fits {
            let last = self.chunks.last().map_or(FIRST_CHUNK, |c| c.size);
            self.push_chunk((last * 2).max(size));
        }
        let at = self.offset;
        self.offset += size;
        let c = self.chunks.last().expect("the arena has a chunk");
        let range = ArenaRange {
            address: c.address + at,
            range: BufferRange {
                buffer: c.buffer,
                offset: at,
            },
        };
        // SAFETY: the chunk is persistently mapped and `at + size <= c.size`; no other allocation overlaps
        // these bytes and the GPU reads them only after this frame is submitted.
        let bytes =
            unsafe { core::slice::from_raw_parts_mut(c.mapped.0.add(at as usize), size as usize) };
        (bytes, range)
    }

    pub fn push<T: bytemuck::Pod>(&mut self, v: &T) -> u64 {
        let (bytes, range) = self.alloc(core::mem::size_of::<T>());
        bytes[..core::mem::size_of::<T>()].copy_from_slice(bytemuck::bytes_of(v));
        range.address
    }

    pub fn push_slice<T: bytemuck::Pod>(&mut self, v: &[T]) -> ArenaRange {
        let n = core::mem::size_of_val(v);
        let (bytes, range) = self.alloc(n);
        bytes[..n].copy_from_slice(bytemuck::cast_slice(v));
        range
    }
}
