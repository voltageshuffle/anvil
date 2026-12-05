//! The OS pointer image. The hardware cursor is the kind's stock texture (hotspot (0,0)), decoded to RGBA8
//! once per texture and handed to the window as [`WantedCursor`]; the runner turns each image into a window
//! cursor the first time it is shown.
use crate::prelude::*;
use alloc::sync::Arc;

/// A decoded cursor texture: straight (not premultiplied) RGBA8.
pub struct CursorImage {
    pub rgba: Vec<u8>,
    pub width: u16,
    pub height: u16,
}

/// The image the OS pointer should show; `None` keeps the system arrow.
#[derive(Resource, Default)]
pub struct WantedCursor(pub Option<Arc<CursorImage>>);
