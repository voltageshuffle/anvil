//! The CPU-side storage-buffer asset: data (or a reserved size) a drawer uploads to its GPU buffer.
//!
//! Data, plus [`ShaderBufferFrame`]: the frame's device addresses of the assets the shaders read (particles,
//! weather ribbons, ripples), each pushed into the frame arena once per frame.

use alloc::vec::Vec;
use anvil_base::collections::AlignedVec;
use anvil_platform::collections::HashMap;
use anvil_scene::assets::{AssetId, Assets};

use super::gpu;

#[derive(Debug, Clone)]
pub struct ShaderBuffer {
    pub data: ShaderBufferData,
}

/// Optional data used to initialize a [`ShaderBuffer`].
/// The buffer size must be a multiple of 4 as required by the GPU layer.
/// Zero size is allowed but can't be used as binding resource.
#[derive(Debug, Clone)]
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
    pub fn new<T: bytemuck::NoUninit>(data: Vec<T>) -> Self {
        let data = AlignedVec::from(data);
        let buffer_size = data.len() as u64;
        ShaderBuffer {
            data: ShaderBufferData::Initialized { data, buffer_size },
        }
    }

    pub fn with_size(size: u64) -> Self {
        ShaderBuffer {
            data: ShaderBufferData::Uninitialized(size),
        }
    }

    pub fn clear(&mut self) {
        if let ShaderBufferData::Initialized { data, .. } = &mut self.data {
            data.clear();
        }
    }

    /// Extends the data with a slice of [`bytemuck::NoUninit`], initializing it with alignment `align_of::<T>()` if
    /// uninitialized; `buffer_size` becomes the data length.
    pub fn extend_from_slice<T>(&mut self, values: &[T])
    where
        T: bytemuck::NoUninit,
    {
        let data = core::mem::take(&mut self.data);
        let mut data = match data {
            ShaderBufferData::Uninitialized(_) => AlignedVec::new(align_of::<T>()),
            ShaderBufferData::Initialized { data, .. } => data,
        };
        data.extend_from_slice(bytemuck::cast_slice(values));
        let buffer_size = data.len() as u64;
        self.data = ShaderBufferData::Initialized { data, buffer_size };
    }

    /// Extends the data with an iterator of [`bytemuck::NoUninit`], initializing it with alignment `align_of::<T>()` if
    /// uninitialized; `buffer_size` becomes the data length.
    pub fn extend<T>(&mut self, values: impl IntoIterator<Item = T>)
    where
        T: bytemuck::NoUninit,
    {
        let values = values.into_iter();
        let data = core::mem::take(&mut self.data);
        let mut data = match data {
            ShaderBufferData::Uninitialized(_) => AlignedVec::new(align_of::<T>()),
            ShaderBufferData::Initialized { data, .. } => data,
        };
        data.reserve(values.size_hint().0 * size_of::<T>());
        for value in values {
            data.extend_from_slice(bytemuck::bytes_of(&value));
        }
        let buffer_size = data.len() as u64;
        self.data = ShaderBufferData::Initialized { data, buffer_size };
    }

    /// Casts and returns a slice of `T` of [`ShaderBufferData::Initialized`],
    /// or returns `None` if it's [`ShaderBufferData::Uninitialized`].
    ///
    /// Panics:
    /// * If `T` has a greater alignment requirement and the `AlignedVec` isn't aligned.
    /// * If the size of `AlignedVec` is not a multiple of `size_of::<T>()`.
    pub fn cast_slice<T: bytemuck::AnyBitPattern>(&self) -> Option<&[T]> {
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

impl<T: bytemuck::NoUninit> From<Vec<T>> for ShaderBuffer {
    fn from(value: Vec<T>) -> Self {
        Self::new(value)
    }
}

#[derive(Default)]
pub struct ShaderBufferFrame {
    addrs: HashMap<AssetId<ShaderBuffer>, u64>,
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
        if let Some(&a) = self.addrs.get(&id) {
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
