//! The engine's device and window surface over the [`gpu`] layer.
//!
//! The surface is created from the window's raw handles ([`RawWindow`]). The swapchain format is UNORM: the whole
//! frame is gamma bytes (the engine's convention). The window's present mode maps with the fallback chain of
//! [`gpu::PresentMode`].

use anvil_window::RawWindow;

use super::gpu;

pub struct GfxDevice {
    pub device: gpu::Device,
}

impl GfxDevice {
    /// Opens Vulkan for `window`: the adapter by name when given (the `device` option), else the
    /// best by type. With `validation`, the Khronos validation layer reports through the log.
    pub fn new(
        adapter_name: Option<&str>,
        window: RawWindow,
        validation: bool,
    ) -> Result<(Self, GfxSurface), gpu::InitError> {
        let (device, surface) = gpu::create(adapter_name, window, validation)?;
        Ok((Self { device }, GfxSurface { surface }))
    }
}

pub struct GfxSurface {
    pub surface: gpu::Surface,
}

impl GfxSurface {
    pub fn format(&self) -> gpu::TextureFormat {
        self.surface.format()
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.surface.resize(width.max(1), height.max(1));
    }

    pub fn set_present_mode(&mut self, mode: gpu::PresentMode) {
        self.surface.set_present_mode(mode);
    }
}
