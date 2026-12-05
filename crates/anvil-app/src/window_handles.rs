//! The OS window's raw handles, from the window shell to the gfx layer.
//!
//! The shell inserts [`WindowHandles`] once the OS window exists; the gfx layer opens its Vulkan surface from
//! them and removes the resource when the renderer is up. The window itself stays owned by the shell, which
//! clears the world (dropping the renderer and its surface) before it drops the window.
use anvil_ecs::prelude::Resource;
use anvil_window::RawWindow;

#[derive(Resource)]
pub struct WindowHandles(pub RawWindow);

// SAFETY: the raw handles are plain pointers whose use is platform-bound (some platforms only allow window
// operations on the main thread). Only the main-thread gfx setup reads them, and it is the surface creation
// that dereferences them.
unsafe impl Send for WindowHandles {}
// SAFETY: as for `Send`.
unsafe impl Sync for WindowHandles {}
