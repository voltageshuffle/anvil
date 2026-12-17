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
//!
//! A [`StreamBuffer`] is the same memory kept across frames: data that rarely changes is written into one buffer per
//! frame slot ([`FrameArena::slot`]) and only rewritten when it changes, instead of being copied into the arena
//! every frame. A slot's buffer is written only while that slot's frame records (the slot's fence was waited, so no
//! frame still reads it).

use anvil_platform::vec::Vec;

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
    /// The frame slot this arena belongs to.
    slot: usize,
    chunks: Vec<Chunk>,
    offset: u64,
}

/// A persistent buffer in the arena's memory ([`Place::Stream`]) with `VERTEX | INDEX` usage, persistently mapped.
pub struct StreamBuffer {
    buffer: Buffer,
    mapped: MappedPtr,
    size: u64,
}

impl StreamBuffer {
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The whole buffer. Write it only while recording the frame of the slot it belongs to (see the module docs).
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the buffer is persistently mapped for `size` bytes and only this owner writes it.
        unsafe { core::slice::from_raw_parts_mut(self.mapped.0, self.size as usize) }
    }

    pub fn range(&self) -> BufferRange {
        self.buffer.range(0)
    }
}

impl Device {
    /// A [`StreamBuffer`] of `size` bytes.
    pub fn create_stream_buffer(&self, size: u64, label: &str) -> StreamBuffer {
        let usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
        let buffer = self.0.new_buffer(
            size,
            usage,
            BufferUsages::empty(),
            Place::Stream,
            false,
            Some(label),
        );
        StreamBuffer {
            buffer,
            mapped: self.0.buffers.cold(buffer.0).alloc.mapped,
            size,
        }
    }

    /// Queues the buffer's destroy like [`Device::destroy_buffer`].
    pub fn destroy_stream_buffer(&self, buffer: StreamBuffer) {
        self.destroy_buffer(buffer.buffer);
    }
}

impl FrameArena {
    pub(super) fn new(dev: Device, slot: usize) -> Self {
        let mut a = Self {
            dev,
            slot,
            chunks: Vec::new(),
            offset: 0,
        };
        a.push_chunk(FIRST_CHUNK);
        a
    }

    /// The device, for creating the [`StreamBuffer`]s of data kept across frames.
    pub fn device(&self) -> Device {
        self.dev
    }

    /// The frame slot (`0..FRAMES`) this arena's frame records in: a [`StreamBuffer`] kept per slot is free to write
    /// while it records.
    pub fn slot(&self) -> usize {
        self.slot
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
            self.grow(size);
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

    /// A chunk of `max(2 x the last chunk, size)` bytes for an allocation that does not fit.
    #[cold]
    fn grow(&mut self, size: u64) {
        let last = self.chunks.last().map_or(FIRST_CHUNK, |c| c.size);
        self.push_chunk((last * 2).max(size));
    }

    pub fn push<T: anvil_base::pod::Pod>(&mut self, v: &T) -> u64 {
        let (bytes, range) = self.alloc(core::mem::size_of::<T>());
        bytes[..core::mem::size_of::<T>()].copy_from_slice(anvil_base::pod::bytes_of(v));
        range.address
    }

    pub fn push_slice<T: anvil_base::pod::Pod>(&mut self, v: &[T]) -> ArenaRange {
        let n = core::mem::size_of_val(v);
        let (bytes, range) = self.alloc(n);
        bytes[..n].copy_from_slice(anvil_base::pod::cast_slice(v));
        range
    }
}
