//! The CPU-side storage-buffer asset: data (or a reserved size) a drawer uploads to its GPU buffer.
//!
//! Data, plus [`ShaderBufferFrame`]: the frame's device addresses of the assets the shaders read (particles,
//! weather ribbons, ripples), each pushed into the frame arena once per frame.

use anvil_platform::collections::AlignedVec;
use anvil_platform::vec::Vec;
use anvil_scene::assets::{AssetId, AssetTable, Assets};

use super::gpu;

#[derive(Clone)]
pub struct ShaderBuffer {
    pub data: ShaderBufferData,
}

/// Optional data used to initialize a [`ShaderBuffer`].
/// The buffer size must be a multiple of 4 as required by the GPU layer.
/// Zero size is allowed but can't be used as binding resource.
#[derive(Clone)]
pub enum ShaderBufferData {
    Uninitialized(u64),
    /// The size of the buffer is equal to `buffer_size`, not the size of `data`.
    Initialized {
        data: AlignedVec,
        buffer_size: u64,
    },
}

impl Default for ShaderBuffer {
    fn default() -> Self {
        Self {
            data: ShaderBufferData::Uninitialized(0),
        }
    }
}

impl Default for ShaderBufferData {
    fn default() -> Self {
        ShaderBufferData::Uninitialized(0)
    }
}

impl ShaderBuffer {
    pub fn new<T: anvil_platform::pod::Pod>(data: Vec<T>) -> Self {
        let data = AlignedVec::from(data);
        let buffer_size = data.len() as u64;
        ShaderBuffer {
            data: ShaderBufferData::Initialized { data, buffer_size },
        }
    }

    pub fn clear(&mut self) {
        if let ShaderBufferData::Initialized { data, .. } = &mut self.data {
            data.clear();
        }
    }

    /// Extends the data with a slice of [`anvil_platform::pod::Pod`], initializing it with alignment `align_of::<T>()` if
    /// uninitialized; `buffer_size` becomes the data length.
    pub fn extend_from_slice<T>(&mut self, values: &[T])
    where
        T: anvil_platform::pod::Pod,
    {
        let data = core::mem::take(&mut self.data);
        let mut data = match data {
            ShaderBufferData::Uninitialized(_) => AlignedVec::new(align_of::<T>()),
            ShaderBufferData::Initialized { data, .. } => data,
        };
        data.extend_from_slice(anvil_platform::pod::cast_slice(values));
        let buffer_size = data.len() as u64;
        self.data = ShaderBufferData::Initialized { data, buffer_size };
    }

    /// Casts and returns a slice of `T` of [`ShaderBufferData::Initialized`],
    /// or returns `None` if it's [`ShaderBufferData::Uninitialized`].
    ///
    /// `T` must be no more aligned than the `AlignedVec` and its size a multiple of `size_of::<T>()` (`debug_assert!`ed).
    pub fn cast_slice<T: anvil_platform::pod::Pod>(&self) -> Option<&[T]> {
        match &self.data {
            ShaderBufferData::Uninitialized(_) => None,
            ShaderBufferData::Initialized { data, .. } => Some(data.cast_slice()),
        }
    }

    /// Resizes the GPU buffer; CPU data is unchanged and re-populates it, any part without CPU data is undefined until
    /// written.
    pub fn resize_buffer(&mut self, new_size: u64) {
        match &mut self.data {
            ShaderBufferData::Initialized { buffer_size, .. } => {
                *buffer_size = new_size;
            }
            ShaderBufferData::Uninitialized(size) => {
                *size = new_size;
            }
        }
    }

    pub fn buffer_size(&self) -> u64 {
        match self.data {
            ShaderBufferData::Initialized { buffer_size, .. } => buffer_size,
            ShaderBufferData::Uninitialized(len) => len,
        }
    }
}

#[derive(Default)]
pub struct ShaderBufferFrame {
    addrs: AssetTable<ShaderBuffer, u64>,
    /// The address of a 16-byte zero header: what a missing or empty asset reads as (no particles).
    empty: u64,
}

impl ShaderBufferFrame {
    /// Forgets last frame's addresses (they pointed into the previous frame's arena).
    pub fn clear(&mut self) {
        self.addrs.clear();
        self.empty = 0;
    }

    /// The device address of asset `id`'s data, pushed into `arena` the first time it is asked for in a frame.
    /// A missing or empty asset reads as a zeroed 16-byte header.
    pub fn address(
        &mut self,
        arena: &mut gpu::FrameArena,
        assets: &Assets<ShaderBuffer>,
        id: AssetId<ShaderBuffer>,
    ) -> u64 {
        if let Some(&a) = self.addrs.get(id) {
            return a;
        }
        let bytes = assets.get(id).and_then(|b| match &b.data {
            ShaderBufferData::Initialized { data, .. } if !data.is_empty() => Some(data.as_slice()),
            _ => None,
        });
        let address = match bytes {
            Some(bytes) => arena.push_slice(bytes).address,
            None => {
                if self.empty == 0 {
                    self.empty = arena.push(&[0u32; 4]);
                }
                self.empty
            }
        };
        self.addrs.insert(id, address);
        address
    }
}
