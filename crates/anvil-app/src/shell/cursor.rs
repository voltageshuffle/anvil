//! The OS pointer image. The hardware cursor is the kind's stock texture (hotspot (0,0)), decoded to RGBA8
//! once per texture, filed in [`CursorImages`] and named to the window by index in [`WantedCursor`]; the runner
//! turns each image into a window cursor the first time it is shown.
use crate::prelude::*;

/// A decoded cursor texture: straight (not premultiplied) RGBA8.
pub struct CursorImage {
    pub rgba: Vec<u8>,
    pub width: u16,
    pub height: u16,
}

/// Every cursor image the game decoded; a [`WantedCursor`] index points into it. Clearing it (a new session may
/// mount other cursor textures) invalidates the indices handed out before.
#[derive(Default)]
pub struct CursorImages {
    images: Vec<CursorImage>,
    generation: u32,
}
anvil_ecs::resources!(CursorImages);

impl CursorImages {
    /// Files `image` and returns its index.
    pub fn push(&mut self, image: CursorImage) -> u32 {
        self.images.push(image);
        (self.images.len() - 1) as u32
    }

    pub fn clear(&mut self) {
        self.images.clear();
        self.generation = self.generation.wrapping_add(1);
    }

    pub(super) fn image(&self, index: u32) -> &CursorImage {
        &self.images[index as usize]
    }

    pub(super) fn generation(&self) -> u32 {
        self.generation
    }
}

/// The [`CursorImages`] index the OS pointer should show; `None` keeps the system arrow.
#[derive(Default)]
pub struct WantedCursor(pub Option<u32>);
anvil_ecs::resources!(WantedCursor);
