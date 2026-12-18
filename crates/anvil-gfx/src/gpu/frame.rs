//! The window's swapchain and the frame slots ([`FRAMES`] of them).
//!
//! A slot is a command pool with two command buffers (the frame's uploads and its commands), an acquire semaphore, a
//! fence, the frame arena and (`gputime`) a timestamp query pool, created when timestamps are turned on. With the
//! `sync-timeline` feature the slots have no fences: the surface owns one timeline semaphore that every submit
//! signals with the frame's serial (the graveyard's, from 1), and a slot's frame is complete once the counter
//! reaches the serial of its last submit (acquire and present keep binary semaphores). The swapchain is
//! B8G8R8A8_UNORM, else R8G8B8A8_UNORM, in SRGB_NONLINEAR (the frame holds gamma bytes already), with TRANSFER_SRC
//! usage when supported, `FRAMES + 1` images preferred (3 with two slots) and one render-finished semaphore per
//! image.
//!
//! [`Surface::begin_frame`] waits for the slot's fence, or its serial on the timeline (polling up to [`FENCE_SPIN`]
//! before blocking, so a GPU-bound frame keeps the CPU clock up), destroys what the graveyard released, resets the
//! pool and the arena, acquires an image (OUT_OF_DATE: recreate and retry once), begins the frame's command buffer
//! and binds the bindless set once. The frame's commands record straight into it ([`CommandEncoder`]).
//! [`Surface::end_frame`] moves the swapchain image to present, ends it, records the queued uploads and the clears of
//! the render targets created since the last frame into the second command buffer (only on a frame with uploads),
//! submits it ahead of the first with `vkQueueSubmit2` (waiting for the acquire at colour output, signalling the
//! image's semaphore and the slot fence or the timeline) and presents (SUBOPTIMAL / OUT_OF_DATE: recreate next
//! frame). The swapchain is recreated after `vkDeviceWaitIdle`, on resize or a present-mode change.

use anvil_platform::vec::Vec;
use core::ptr::null;

use anvil_vk as vk;

use super::arena::FrameArena;
use super::barriers::{Batch, Range, Use};
use super::conv;
use super::device::{Device, check};
use super::encoder::{CommandEncoder, SecondaryPools, bind_bindless};
use super::loader::{InitError, enumerate};
use super::resources::{Texture, TextureView};
use super::types::{PresentMode, TextureFormat, TextureUsages, TextureViewDescriptor};
use super::upload::Uploads;

#[cfg(feature = "gputime")]
pub(super) const TIMESTAMPS: u32 = 64;
/// Frames in flight: the number of slots. Two; three with the `frames3` feature (one more frame of CPU run-ahead and
/// of latency, less CPU stall when the CPU and GPU frame times differ, and one more arena, staging buffer and
/// command pool).
pub const FRAMES: usize = if cfg!(feature = "frames3") { 3 } else { 2 };
/// How long [`Surface::begin_frame`] polls the slot fence (the timeline counter) before blocking on it.
const FENCE_SPIN: anvil_platform::time::Duration = anvil_platform::time::Duration::from_millis(4);
/// The semaphores a frame's submit signals: the image's, and with `sync-timeline` the timeline.
const SIGNALS: usize = if cfg!(feature = "sync-timeline") {
    2
} else {
    1
};

struct Slot {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    /// The frame's uploads and render-target clears, recorded at `end_frame` and submitted before `cb`.
    upload_cb: vk::CommandBuffer,
    acquire: vk::Semaphore,
    #[cfg(not(feature = "sync-timeline"))]
    fence: vk::Fence,
    #[cfg(feature = "gputime")]
    query_pool: vk::QueryPool,
    #[cfg(feature = "gputime")]
    ts_count: u32,
    #[cfg(feature = "gputime")]
    ts_raw: Vec<u64>,
    #[cfg(feature = "gputime")]
    ts: Vec<u64>,
    serial: u64,
    uploads: Uploads,
    batch: Batch,
    /// The secondary command buffers (moved into the frame's encoder while it records).
    secondaries: SecondaryPools,
    /// The frame's bump arena (moved into the [`Frame`] while it records).
    arena: Option<FrameArena>,
}

impl Slot {
    fn new(device: Device, index: usize) -> Self {
        let d = device.0;
        let mut pool_info = vk::CommandPoolCreateInfo::default();
        pool_info.flags = vk::CommandPoolCreateFlags::TRANSIENT;
        pool_info.queue_family_index = d.queue_family;
        let mut pool = vk::CommandPool::NULL;
        // SAFETY: valid create info and out pointer.
        check(
            unsafe { (d.fns.create_command_pool)(d.handle, &pool_info, null(), &mut pool) },
            "vkCreateCommandPool",
        );
        let mut alloc = vk::CommandBufferAllocateInfo::default();
        alloc.command_pool = pool;
        alloc.level = vk::CommandBufferLevel::PRIMARY;
        alloc.command_buffer_count = 2;
        let mut cbs = [vk::CommandBuffer::NULL; 2];
        // SAFETY: valid allocate info and out pointer (two buffers).
        check(
            unsafe { (d.fns.allocate_command_buffers)(d.handle, &alloc, cbs.as_mut_ptr()) },
            "vkAllocateCommandBuffers",
        );
        let acquire = new_semaphore(d.handle, &d.fns);
        #[cfg(not(feature = "sync-timeline"))]
        let fence = {
            let mut fence_info = vk::FenceCreateInfo::default();
            fence_info.flags = vk::FenceCreateFlags::SIGNALED;
            let mut fence = vk::Fence::NULL;
            // SAFETY: valid create info and out pointer.
            check(
                unsafe { (d.fns.create_fence)(d.handle, &fence_info, null(), &mut fence) },
                "vkCreateFence",
            );
            fence
        };
        Self {
            pool,
            cb: cbs[0],
            upload_cb: cbs[1],
            acquire,
            #[cfg(not(feature = "sync-timeline"))]
            fence,
            #[cfg(feature = "gputime")]
            query_pool: vk::QueryPool::NULL,
            #[cfg(feature = "gputime")]
            ts_count: 0,
            #[cfg(feature = "gputime")]
            ts_raw: Vec::new(),
            #[cfg(feature = "gputime")]
            ts: Vec::new(),
            serial: 0,
            uploads: Uploads::default(),
            batch: Batch::default(),
            secondaries: SecondaryPools::default(),
            arena: Some(FrameArena::new(device, index)),
        }
    }
}

fn new_semaphore(device: vk::Device, fns: &vk::DeviceFns) -> vk::Semaphore {
    let info = vk::SemaphoreCreateInfo::default();
    let mut s = vk::Semaphore::NULL;
    // SAFETY: valid create info and out pointer.
    check(
        unsafe { (fns.create_semaphore)(device, &info, null(), &mut s) },
        "vkCreateSemaphore",
    );
    s
}

/// The device timeline semaphore, at 0: the counter reaches a frame's serial when its submit completes.
#[cfg(feature = "sync-timeline")]
fn new_timeline(device: vk::Device, fns: &vk::DeviceFns) -> vk::Semaphore {
    let mut kind = vk::SemaphoreTypeCreateInfo::default();
    kind.semaphore_type = vk::SemaphoreType::TIMELINE;
    kind.initial_value = 0;
    let mut info = vk::SemaphoreCreateInfo::default();
    info.p_next = (&raw const kind).cast();
    let mut s = vk::Semaphore::NULL;
    // SAFETY: valid create info (`kind` outlives the call) and out pointer.
    check(
        unsafe { (fns.create_semaphore)(device, &info, null(), &mut s) },
        "vkCreateSemaphore",
    );
    s
}

/// Blocks until the timeline counter reaches `value`.
#[cfg(feature = "sync-timeline")]
fn wait_timeline(device: vk::Device, fns: &vk::DeviceFns, timeline: vk::Semaphore, value: u64) {
    let mut info = vk::SemaphoreWaitInfo::default();
    info.semaphore_count = 1;
    info.p_semaphores = &timeline;
    info.p_values = &value;
    // SAFETY: valid wait info (the semaphore and value outlive the call).
    check(
        unsafe { (fns.wait_semaphores)(device, &info, u64::MAX) },
        "vkWaitSemaphores",
    );
}

struct SwapImage {
    texture: Texture,
    view: TextureView,
    done: vk::Semaphore,
}

struct Swapchain {
    handle: vk::SwapchainKHR,
    extent: vk::Extent2D,
    mode: vk::PresentModeKHR,
    images: Vec<SwapImage>,
}

// Retry once per continuous run of suboptimal frames; some drivers always report it.
#[derive(Default)]
struct Suboptimal {
    handled: bool,
    acquired: bool,
}

impl Suboptimal {
    fn acquire(&mut self, suboptimal: bool) -> bool {
        self.acquired = suboptimal;
        suboptimal && self.schedule()
    }

    fn present(&mut self, suboptimal: bool) -> bool {
        if suboptimal {
            self.schedule()
        } else {
            if !self.acquired {
                self.handled = false;
            }
            false
        }
    }

    fn schedule(&mut self) -> bool {
        if self.handled {
            false
        } else {
            self.handled = true;
            true
        }
    }
}

/// The window surface, its swapchain and the frame slots. Only the surface submits. Drop it before the window
/// it was made for.
pub struct Surface {
    device: Device,
    surface: vk::SurfaceKHR,
    format: vk::Format,
    texture_format: TextureFormat,
    swapchain: Option<Swapchain>,
    requested: (u32, u32),
    present_mode: PresentMode,
    /// Settings changed or the surface requested a rebuild before the next frame.
    dirty: bool,
    /// The swapchain must be rebuilt even if the extent and mode are unchanged.
    stale: bool,
    suboptimal: Suboptimal,
    #[cfg(feature = "gputime")]
    timestamps_on: bool,
    /// Time the CPU spent blocked on the GPU or the presentation engine (slot fence, acquire, present) since
    /// [`Self::take_blocked`].
    #[cfg(feature = "gputime")]
    blocked: anvil_platform::time::Duration,
    slots: [Slot; FRAMES],
    /// Signalled by every submit with the frame's serial.
    #[cfg(feature = "sync-timeline")]
    timeline: vk::Semaphore,
    frame: u64,
    acquired: u32,
    last: Option<usize>,
}

impl Surface {
    pub(super) fn new(device: Device, surface: vk::SurfaceKHR) -> Result<Self, InitError> {
        let d = device.0;
        let inst = &d.instance;
        let destroy_surface = || {
            // SAFETY: the surface belongs to this instance and nothing uses it.
            unsafe { (inst.fns.destroy_surface_khr)(inst.handle, surface, null()) };
        };
        let formats = enumerate(|n, p| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe { (inst.fns.get_physical_device_surface_formats_khr)(d.phys, surface, n, p) }
        });
        let format = [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM]
            .into_iter()
            .find(|&f| {
                formats
                    .iter()
                    .any(|sf| sf.format == f && sf.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            });
        let Some(format) = format else {
            destroy_surface();
            return Err(InitError::Surface(vk::VkResult::ERROR_FORMAT_NOT_SUPPORTED));
        };
        let Some(texture_format) = conv::surface_format(format) else {
            destroy_surface();
            return Err(InitError::Surface(vk::VkResult::ERROR_FORMAT_NOT_SUPPORTED));
        };
        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        // SAFETY: valid out pointer.
        let r = unsafe {
            (inst.fns.get_physical_device_surface_capabilities_khr)(d.phys, surface, &mut caps)
        };
        if r != vk::VkResult::SUCCESS {
            destroy_surface();
            return Err(InitError::Surface(r));
        }
        let requested = if caps.current_extent.width == u32::MAX {
            (0, 0)
        } else {
            (caps.current_extent.width, caps.current_extent.height)
        };
        let slots = core::array::from_fn(|i| Slot::new(device, i));
        #[cfg(feature = "sync-timeline")]
        let timeline = new_timeline(d.handle, &d.fns);
        Ok(Self {
            device,
            surface,
            format,
            texture_format,
            swapchain: None,
            requested,
            present_mode: PresentMode::AutoVsync,
            dirty: true,
            stale: false,
            suboptimal: Suboptimal::default(),
            #[cfg(feature = "gputime")]
            timestamps_on: false,
            #[cfg(feature = "gputime")]
            blocked: anvil_platform::time::Duration::ZERO,
            slots,
            #[cfg(feature = "sync-timeline")]
            timeline,
            frame: 0,
            acquired: 0,
            last: None,
        })
    }

    pub fn format(&self) -> TextureFormat {
        self.texture_format
    }

    pub fn size(&self) -> (u32, u32) {
        self.swapchain
            .as_ref()
            .map_or(self.requested, |s| (s.extent.width, s.extent.height))
    }

    /// Records a new window size; the swapchain is recreated by the next [`Self::begin_frame`]. Platforms that
    /// fix the surface's extent (X11, Win32) use it instead; a size of 0 is "minimised".
    pub fn resize(&mut self, width: u32, height: u32) {
        if self.requested != (width, height) {
            self.requested = (width, height);
            self.dirty = true;
        }
    }

    pub fn set_present_mode(&mut self, mode: PresentMode) {
        if self.present_mode != mode {
            self.present_mode = mode;
            self.dirty = true;
        }
    }

    /// Turns the per-frame timestamp queries on or off ([`CommandEncoder::write_timestamp`]); a no-op on a queue
    /// without timestamps.
    #[cfg(feature = "gputime")]
    pub fn set_timestamps(&mut self, on: bool) {
        self.timestamps_on = on && self.device.supports_timestamps();
    }

    /// The time spent blocked in fence waits, acquire and present since the last call (frame pacing: a frame's
    /// CPU work is its wall time minus this).
    #[cfg(feature = "gputime")]
    pub fn take_blocked(&mut self) -> anvil_platform::time::Duration {
        core::mem::take(&mut self.blocked)
    }

    /// (Re)creates the swapchain for the current size and present mode; `false` when there is nothing to draw
    /// into (zero extent, or the surface is gone).
    fn recreate(&mut self) -> bool {
        let device = self.device;
        let d = device.0;
        let inst = &d.instance;
        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        // SAFETY: valid out pointer.
        let r = unsafe {
            (inst.fns.get_physical_device_surface_capabilities_khr)(d.phys, self.surface, &mut caps)
        };
        if r != vk::VkResult::SUCCESS {
            anvil_platform::error!("gpu: surface capabilities: ", r.name());
            return false;
        }
        let extent = if caps.current_extent.width == u32::MAX {
            if self.requested.0 == 0 || self.requested.1 == 0 {
                vk::Extent2D {
                    width: 0,
                    height: 0,
                }
            } else {
                vk::Extent2D {
                    width: self
                        .requested
                        .0
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: self
                        .requested
                        .1
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            }
        } else {
            caps.current_extent
        };
        if extent.width == 0 || extent.height == 0 {
            return false;
        }

        let modes = enumerate(|n, p| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe {
                (inst.fns.get_physical_device_surface_present_modes_khr)(d.phys, self.surface, n, p)
            }
        });
        let mode = pick_present_mode(self.present_mode, &modes);
        if !self.stale
            && let Some(sw) = &self.swapchain
            && sw.extent.width == extent.width
            && sw.extent.height == extent.height
            && sw.mode == mode
        {
            self.dirty = false;
            return true;
        }
        let mut count = caps.min_image_count.max(FRAMES as u32 + 1);
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }
        let transfer_src = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC);
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if transfer_src {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|&a| caps.supported_composite_alpha.contains(a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

        // Every frame that may use the old images must be done before it is replaced.
        device.wait_idle();
        let old = self.swapchain.take();
        let mut info = vk::SwapchainCreateInfoKHR::default();
        info.surface = self.surface;
        info.min_image_count = count;
        info.image_format = self.format;
        info.image_color_space = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        info.image_extent = extent;
        info.image_array_layers = 1;
        info.image_usage = usage;
        info.image_sharing_mode = vk::SharingMode::EXCLUSIVE;
        info.pre_transform = caps.current_transform;
        info.composite_alpha = alpha;
        info.present_mode = mode;
        info.clipped = vk::TRUE;
        info.old_swapchain = old.as_ref().map_or(vk::SwapchainKHR::NULL, |s| s.handle);
        let mut handle = vk::SwapchainKHR::NULL;
        // SAFETY: valid create info and out pointer.
        let r = unsafe { (d.fns.create_swapchain_khr)(d.handle, &info, null(), &mut handle) };
        if let Some(old) = old {
            self.destroy_swapchain(old);
        }
        if r != vk::VkResult::SUCCESS {
            anvil_platform::error!("gpu: swapchain creation: ", r.name());
            return false;
        }
        let images = enumerate(|n, p| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe { (d.fns.get_swapchain_images_khr)(d.handle, handle, n, p) }
        });
        let texture_usage = if transfer_src {
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC
        } else {
            TextureUsages::RENDER_ATTACHMENT
        };
        let images = images
            .into_iter()
            .map(|image| {
                let texture = d.add_swap_image(image, extent, self.texture_format, texture_usage);
                SwapImage {
                    texture,
                    view: device.create_view(texture, &TextureViewDescriptor::default()),
                    done: new_semaphore(d.handle, &d.fns),
                }
            })
            .collect();
        self.swapchain = Some(Swapchain {
            handle,
            extent,
            mode,
            images,
        });
        self.dirty = false;
        self.stale = false;
        true
    }

    fn destroy_swapchain(&self, sw: Swapchain) {
        let d = self.device.0;
        for image in &sw.images {
            // The device is idle: the views and the tracker row go now; the swapchain owns the image.
            d.destroy_texture(image.texture);
            // SAFETY: the semaphore belongs to this swapchain.
            unsafe { (d.fns.destroy_semaphore)(d.handle, image.done, null()) };
        }
        // SAFETY: the device is idle.
        unsafe { (d.fns.destroy_swapchain_khr)(d.handle, sw.handle, null()) };
    }

    /// The next frame, or `None` when there is nothing to draw into (minimised, zero extent, acquire failed).
    /// Every `Some` must go back through [`Self::end_frame`].
    pub fn begin_frame(&mut self) -> Option<Frame> {
        let device = self.device;
        let d = device.0;
        if (self.dirty || self.swapchain.is_none()) && !self.recreate() {
            return None;
        }
        let index = (self.frame % FRAMES as u64) as usize;
        #[cfg(feature = "gputime")]
        let waited = anvil_platform::time::Instant::now();
        let slot = &mut self.slots[index];
        // Spin first: blocking parks the thread, and under a load-following governor (Linux `powersave` with HWP)
        // the clock drops while a GPU-bound frame waits, so the next frames' CPU work runs slower.
        // Past `FENCE_SPIN` the wait blocks.
        let spin = anvil_platform::time::Instant::now();
        #[cfg(not(feature = "sync-timeline"))]
        loop {
            // SAFETY: valid fence; a zero timeout only polls.
            let r = unsafe { (d.fns.wait_for_fences)(d.handle, 1, &slot.fence, vk::TRUE, 0) };
            if r == vk::VkResult::SUCCESS {
                break;
            }
            if spin.elapsed() > FENCE_SPIN {
                // SAFETY: valid fence.
                check(
                    unsafe {
                        (d.fns.wait_for_fences)(d.handle, 1, &slot.fence, vk::TRUE, u64::MAX)
                    },
                    "vkWaitForFences",
                );
                break;
            }
            core::hint::spin_loop();
        }
        // The slot's last submit signals its serial (0 before the first, which the counter starts at).
        #[cfg(feature = "sync-timeline")]
        loop {
            let mut value = 0u64;
            // SAFETY: valid semaphore and out pointer.
            check(
                unsafe { (d.fns.get_semaphore_counter_value)(d.handle, self.timeline, &mut value) },
                "vkGetSemaphoreCounterValue",
            );
            if value >= slot.serial {
                break;
            }
            if spin.elapsed() > FENCE_SPIN {
                wait_timeline(d.handle, &d.fns, self.timeline, slot.serial);
                break;
            }
            core::hint::spin_loop();
        }
        #[cfg(feature = "gputime")]
        {
            self.blocked += waited.elapsed();
        }
        let slot = &mut self.slots[index];
        // The slot's previous frame completed: what it (and the ones before it) may have used can go.
        d.drain(slot.serial);
        slot.uploads.trim(d);
        slot.arena.as_mut().unwrap().reset();
        #[cfg(feature = "gputime")]
        if self.timestamps_on && slot.query_pool == vk::QueryPool::NULL {
            let mut info = vk::QueryPoolCreateInfo::default();
            info.query_type = vk::QueryType::TIMESTAMP;
            info.query_count = TIMESTAMPS;
            // SAFETY: valid create info and out pointer.
            check(
                unsafe { (d.fns.create_query_pool)(d.handle, &info, null(), &mut slot.query_pool) },
                "vkCreateQueryPool",
            );
        }
        #[cfg(feature = "gputime")]
        if slot.ts_count > 0 {
            let n = slot.ts_count as usize;
            slot.ts_raw.clear();
            slot.ts_raw.resize(n * 2, 0);
            // SAFETY: valid pool; the buffer holds `n` (value, availability) pairs of 64 bits.
            // NOT_READY (a query never written) leaves its availability at 0.
            unsafe {
                (d.fns.get_query_pool_results)(
                    d.handle,
                    slot.query_pool,
                    0,
                    n as u32,
                    n * 16,
                    slot.ts_raw.as_mut_ptr().cast(),
                    16,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                );
            }
            let mask = if d.timestamp_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << d.timestamp_bits) - 1
            };
            slot.ts.clear();
            slot.ts.extend(
                slot.ts_raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| if p[1] != 0 { p[0] & mask } else { 0 }),
            );
            slot.ts_count = 0;
        } else {
            slot.ts.clear();
        }
        // SAFETY: the slot's command buffers are done (its fence was waited).
        check(
            unsafe {
                (d.fns.reset_command_pool)(d.handle, slot.pool, vk::CommandPoolResetFlags::empty())
            },
            "vkResetCommandPool",
        );
        slot.secondaries.reset(d);

        let mut image = 0u32;
        let mut retried = false;
        #[cfg(feature = "gputime")]
        let acquiring = anvil_platform::time::Instant::now();
        loop {
            let sw = self.swapchain.as_ref()?;
            let slot = &self.slots[index];
            // SAFETY: valid swapchain, semaphore and out pointer.
            let r = unsafe {
                (d.fns.acquire_next_image_khr)(
                    d.handle,
                    sw.handle,
                    u64::MAX,
                    slot.acquire,
                    vk::Fence::NULL,
                    &mut image,
                )
            };
            if r == vk::VkResult::SUCCESS || r == vk::VkResult::SUBOPTIMAL_KHR {
                if self.suboptimal.acquire(r == vk::VkResult::SUBOPTIMAL_KHR) {
                    self.dirty = true;
                    self.stale = true;
                }
                break;
            }
            if r == vk::VkResult::ERROR_OUT_OF_DATE_KHR && !retried {
                retried = true;
                self.stale = true;
                if self.recreate() {
                    continue;
                }
                return None;
            }
            anvil_platform::error!("gpu: acquire: ", r.name());
            self.dirty = true;
            self.stale = true;
            return None;
        }
        #[cfg(feature = "gputime")]
        {
            self.blocked += acquiring.elapsed();
        }
        let slot = &mut self.slots[index];
        #[cfg(not(feature = "sync-timeline"))]
        // SAFETY: valid fence, signalled (waited above) and about to be signalled by this frame's submit.
        check(
            unsafe { (d.fns.reset_fences)(d.handle, 1, &slot.fence) },
            "vkResetFences",
        );
        self.frame += 1;
        let sw = self.swapchain.as_ref()?;
        self.acquired = image;
        let sw_image = &sw.images[image as usize];
        d.states.lock().reset(sw_image.texture.0, Use::Acquired);
        #[cfg(feature = "gputime")]
        let timestamps_on = self.timestamps_on && slot.query_pool != vk::QueryPool::NULL;
        let cb = slot.cb;
        let mut begin = vk::CommandBufferBeginInfo::default();
        begin.flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        // SAFETY: the pool was reset above.
        check(
            unsafe { (d.fns.begin_command_buffer)(cb, &begin) },
            "vkBeginCommandBuffer",
        );
        #[cfg(feature = "gputime")]
        if timestamps_on {
            // SAFETY: `cb` is recording, outside a pass.
            unsafe { (d.fns.cmd_reset_query_pool)(cb, slot.query_pool, 0, TIMESTAMPS) };
        }
        // The bindless set is bound once, for both bind points (again only after a pass of secondaries, see `encoder`).
        bind_bindless(d, cb, vk::PipelineBindPoint::GRAPHICS);
        bind_bindless(d, cb, vk::PipelineBindPoint::COMPUTE);
        let mut encoder = CommandEncoder::new(device, cb, core::mem::take(&mut slot.batch));
        encoder.secondaries = core::mem::take(&mut slot.secondaries);
        #[cfg(feature = "gputime")]
        let encoder = encoder.with_timestamps(slot.query_pool, timestamps_on);
        Some(Frame {
            texture: sw_image.texture,
            view: sw_image.view,
            encoder,
            slot: index,
            #[cfg(feature = "gputime")]
            ts: core::mem::take(&mut slot.ts),
            arena: slot.arena.take().unwrap(),
        })
    }

    pub fn end_frame(&mut self, frame: Frame) {
        let device = self.device;
        let d = device.0;
        let Frame {
            texture,
            view: _,
            mut encoder,
            slot: index,
            #[cfg(feature = "gputime")]
            ts,
            arena,
        } = frame;
        let slot = &mut self.slots[index];
        slot.secondaries = core::mem::take(&mut encoder.secondaries);
        let cb = encoder.cb();
        {
            let range = Range {
                mip: 0,
                mips: 1,
                layer: 0,
                layers: 1,
            };
            d.states.lock().transition(
                texture.0,
                d.textures.hot(texture.0).raw,
                range,
                Use::Present,
                false,
                &mut encoder.batch,
            );
            encoder.batch.flush(&d.fns, cb);
        }
        #[cfg(feature = "labels")]
        encoder.end_label(false);
        // SAFETY: `cb` is recording, outside a pass.
        check(
            unsafe { (d.fns.end_command_buffer)(cb) },
            "vkEndCommandBuffer",
        );
        #[cfg(feature = "gputime")]
        let (timestamps_on, timestamps, mut batch) = encoder.finish();
        #[cfg(not(feature = "gputime"))]
        let mut batch = encoder.finish();
        let acquire_stage = core::mem::take(&mut batch.acquire_stage);
        // The writes queued since the last frame become this frame's uploads, recorded into their own command
        // buffer that the submit runs first (none on a frame without uploads). The swap hands the device the
        // slot's previous uploads, whose staging the GPU finished with at this slot's fence wait.
        core::mem::swap(&mut *d.pending.lock(), &mut slot.uploads);
        let uploading = !slot.uploads.is_empty();
        let upload_cb = slot.upload_cb;
        if uploading {
            let mut begin = vk::CommandBufferBeginInfo::default();
            begin.flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
            // SAFETY: the pool was reset by `begin_frame`.
            check(
                unsafe { (d.fns.begin_command_buffer)(upload_cb, &begin) },
                "vkBeginCommandBuffer",
            );
            slot.uploads.record(d, upload_cb, &mut batch);
            // SAFETY: `upload_cb` is recording, outside a pass.
            check(
                unsafe { (d.fns.end_command_buffer)(upload_cb) },
                "vkEndCommandBuffer",
            );
        }

        let done = self.swapchain.as_ref().map_or(vk::Semaphore::NULL, |s| {
            s.images[self.acquired as usize].done
        });
        let mut wait = vk::SemaphoreSubmitInfo::default();
        wait.semaphore = slot.acquire;
        wait.stage_mask = acquire_stage;
        // The serial this frame's submit completes, which is also the timeline value it signals.
        let serial = d.submit_serial();
        let mut signals = [vk::SemaphoreSubmitInfo::default(); SIGNALS];
        signals[0].semaphore = done;
        signals[0].stage_mask = vk::PipelineStageFlags2::ALL_COMMANDS;
        #[cfg(feature = "sync-timeline")]
        {
            signals[1].semaphore = self.timeline;
            signals[1].value = serial;
            signals[1].stage_mask = vk::PipelineStageFlags2::ALL_COMMANDS;
        }
        let mut cb_infos = [vk::CommandBufferSubmitInfo::default(); 2];
        cb_infos[0].command_buffer = upload_cb;
        cb_infos[1].command_buffer = cb;
        let mut submit = vk::SubmitInfo2::default();
        submit.wait_semaphore_info_count = 1;
        submit.p_wait_semaphore_infos = &wait;
        if uploading {
            submit.command_buffer_info_count = 2;
            submit.p_command_buffer_infos = cb_infos.as_ptr();
        } else {
            submit.command_buffer_info_count = 1;
            submit.p_command_buffer_infos = &cb_infos[1];
        }
        submit.signal_semaphore_info_count = SIGNALS as u32;
        submit.p_signal_semaphore_infos = signals.as_ptr();
        #[cfg(not(feature = "sync-timeline"))]
        let fence = slot.fence;
        #[cfg(feature = "sync-timeline")]
        let fence = vk::Fence::NULL;
        // SAFETY: valid submit info; the semaphores and fence belong to the slot / swapchain image / surface.
        check(
            unsafe { (d.fns.queue_submit2)(d.queue, 1, &submit, fence) },
            "vkQueueSubmit2",
        );

        slot.serial = serial;
        #[cfg(feature = "gputime")]
        {
            slot.ts_count = if timestamps_on { timestamps } else { 0 };
            slot.ts = ts;
        }
        slot.arena = Some(arena);
        slot.batch = batch;
        slot.uploads.finish_frame();
        self.last = Some(index);

        let Some(sw) = self.swapchain.as_ref() else {
            return;
        };
        let mut present = vk::PresentInfoKHR::default();
        present.wait_semaphore_count = 1;
        present.p_wait_semaphores = &done;
        present.swapchain_count = 1;
        present.p_swapchains = &sw.handle;
        present.p_image_indices = &self.acquired;
        #[cfg(feature = "gputime")]
        let presenting = anvil_platform::time::Instant::now();
        // SAFETY: valid present info; the image was acquired and rendered by this frame.
        let r = unsafe { (d.fns.queue_present_khr)(d.queue, &present) };
        #[cfg(feature = "gputime")]
        {
            self.blocked += presenting.elapsed();
        }
        if r == vk::VkResult::SUCCESS || r == vk::VkResult::SUBOPTIMAL_KHR {
            if self.suboptimal.present(r == vk::VkResult::SUBOPTIMAL_KHR) {
                self.dirty = true;
                self.stale = true;
            }
        } else if r == vk::VkResult::ERROR_OUT_OF_DATE_KHR {
            self.dirty = true;
            self.stale = true;
        } else if r == vk::VkResult::ERROR_SURFACE_LOST_KHR {
            anvil_platform::error!("gpu: surface lost");
            self.dirty = true;
            self.stale = true;
        } else {
            check(r, "vkQueuePresentKHR");
        }
    }

    pub fn wait_last_frame(&mut self) {
        let Some(index) = self.last else { return };
        let d = self.device.0;
        #[cfg(not(feature = "sync-timeline"))]
        // SAFETY: valid fence.
        check(
            unsafe {
                (d.fns.wait_for_fences)(d.handle, 1, &self.slots[index].fence, vk::TRUE, u64::MAX)
            },
            "vkWaitForFences",
        );
        #[cfg(feature = "sync-timeline")]
        wait_timeline(d.handle, &d.fns, self.timeline, self.slots[index].serial);
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        let device = self.device;
        let d = device.0;
        // SAFETY: valid device; after this nothing the surface owns is in use.
        unsafe { (d.fns.device_wait_idle)(d.handle) };
        if let Some(sw) = self.swapchain.take() {
            self.destroy_swapchain(sw);
        }
        for slot in &mut self.slots {
            // SAFETY: the device is idle; each object is destroyed once.
            unsafe {
                (d.fns.destroy_command_pool)(d.handle, slot.pool, null());
                (d.fns.destroy_semaphore)(d.handle, slot.acquire, null());
                #[cfg(not(feature = "sync-timeline"))]
                (d.fns.destroy_fence)(d.handle, slot.fence, null());
                #[cfg(feature = "gputime")]
                if slot.query_pool != vk::QueryPool::NULL {
                    (d.fns.destroy_query_pool)(d.handle, slot.query_pool, null());
                }
            }
            slot.secondaries.destroy(d);
            slot.uploads.release(d);
            if let Some(arena) = &mut slot.arena {
                arena.release();
            }
        }
        #[cfg(feature = "sync-timeline")]
        // SAFETY: the device is idle.
        unsafe {
            (d.fns.destroy_semaphore)(d.handle, self.timeline, null())
        };
        // SAFETY: the swapchain is gone.
        unsafe { (d.instance.fns.destroy_surface_khr)(d.instance.handle, self.surface, null()) };
        // SAFETY: the surface owns the device; every other copy of the handle is dead with it (see `Device`).
        unsafe { device.destroy() };
    }
}

fn pick_present_mode(
    requested: PresentMode,
    supported: &[vk::PresentModeKHR],
) -> vk::PresentModeKHR {
    use vk::PresentModeKHR as M;
    let chain: &[M] = match requested {
        PresentMode::AutoVsync | PresentMode::FifoRelaxed => &[M::FIFO_RELAXED, M::FIFO],
        PresentMode::AutoNoVsync | PresentMode::Immediate => &[M::IMMEDIATE, M::MAILBOX, M::FIFO],
        PresentMode::Fifo => &[M::FIFO],
        PresentMode::Mailbox => &[M::MAILBOX, M::FIFO],
    };
    chain
        .iter()
        .copied()
        .find(|m| supported.contains(m))
        .unwrap_or(M::FIFO)
}

pub struct Frame {
    /// The swapchain image (owned by the swapchain; valid for this frame). Its usage has `COPY_SRC` when the
    /// swapchain supports readback.
    pub texture: Texture,
    pub view: TextureView,
    pub encoder: CommandEncoder,
    pub slot: usize,
    #[cfg(feature = "gputime")]
    ts: Vec<u64>,
    /// The frame's bump arena: shader-visible data for this frame only (see [`FrameArena`]). A public field next to
    /// `encoder`, so a drawer can borrow both at once.
    pub arena: FrameArena,
}

impl Frame {
    /// The timestamp ticks of the last frame that used this slot (index = timestamp index); empty when it wrote
    /// none or timestamps are off. Multiply by [`Device::timestamp_period`] for nanoseconds.
    #[cfg(feature = "gputime")]
    pub fn timestamps(&self) -> &[u64] {
        &self.ts
    }
}
