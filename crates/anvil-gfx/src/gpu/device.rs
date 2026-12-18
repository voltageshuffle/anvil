//! Adapter pick, the logical device, the graveyard and resource creation.
//!
//! Pick: devices with API >= 1.3, the features `dynamicRendering`, `synchronization2`,
//! `shaderDemoteToHelperInvocation`, `samplerAnisotropy`, `textureCompressionBC`,
//! `shaderSampledImageArrayDynamicIndexing`, the indirect-draw features
//! `multiDrawIndirect` and `drawIndirectFirstInstance`, and the Vulkan 1.2 features the
//! bindless set and device-address shaders need (`descriptorIndexing`, `runtimeDescriptorArray`,
//! `descriptorBindingPartiallyBound`, `descriptorBindingSampledImageUpdateAfterBind`,
//! `descriptorBindingUpdateUnusedWhilePending`, `bufferDeviceAddress`, `scalarBlockLayout`) with at least
//! [`super::bindless::SAMPLED_IMAGES`] update-after-bind sampled images, and a GRAPHICS | COMPUTE queue family the
//! surface supports (frames bind the compute bind point). By exact name when one is given
//! ([`InitError::AdapterNotFound`] otherwise), else by [`AdapterKind`] rank, then name. The device enables exactly
//! those features plus `VK_KHR_swapchain`, and uses one queue (only [`Surface`] submits, so it needs no lock).
//! When the adapter offers them it also enables `VK_EXT_memory_priority` and
//! `VK_EXT_pageable_device_local_memory` (with their features); the allocator then gives every memory block a
//! priority. With the `sync-timeline` feature, adapters without the Vulkan 1.2 `timelineSemaphore` feature are not
//! picked, and the device enables it (see [`Surface::begin_frame`]).
//!
//! The graveyard: [`Device::destroy_buffer`] and its siblings push a resource's id with the serial of the frame being
//! recorded (the next one submitted; [`Surface::end_frame`] closes it); [`Surface::begin_frame`] destroys what the
//! slot's previous frame can no longer use.

use anvil_platform::boxed::Box;
use anvil_platform::slice::SliceExt;
use anvil_platform::string::String;
use anvil_platform::sync::atomic::{AtomicBool, AtomicUsize};
use anvil_platform::vec::Vec;
use core::ffi::c_void;
use core::ptr::null;

use anvil_platform::sync::Mutex;
use anvil_vk as vk;
use anvil_window::RawWindow;

use super::barriers::{TextureStates, Use};
use super::bindless::Bindless;
use super::conv;
use super::frame::Surface;
use super::loader::{AdapterKind, InitError, Instance};
use super::memory::{Allocator, Owner, Place, Raw, Request};
use super::pipeline::{CacheKey, ShaderModules, new_cache};
use super::resources::{
    Buffer, BufferCold, BufferHot, NO_VIEW, RenderPipeline, Table, Texture, TextureCold,
    TextureHot, ViewCold, ViewHot,
};
use super::types::{
    BufferDescriptor, BufferUsages, Extent3d, TextureDescriptor, TextureFormat, TextureUsages,
};
use super::upload::Uploads;

/// Ends the process when a command that cannot fail short of device loss or memory exhaustion did (in every build:
/// both happen to correct programs).
pub(super) fn check(r: vk::VkResult, what: &str) {
    if r != vk::VkResult::SUCCESS {
        anvil_platform::error!(what, " failed: ", r.name());
        anvil_platform::process::abort();
    }
}

/// Opens Vulkan for `window`: the instance, its surface, the adapter (`adapter_name` from the device option, or
/// the best by rank) and the device. With `validation`, the Khronos validation layer reports through `anvil_platform::log`. With
/// `cache_file`, the pipeline cache is loaded from and saved to that file (`pipeline` module doc).
pub fn create(
    adapter_name: Option<&str>,
    window: RawWindow,
    validation: bool,
    cache_file: Option<&str>,
) -> Result<(Device, Surface), InitError> {
    let instance = Instance::new(Some(window), validation)?;
    let surface = instance.create_surface(window)?;
    let opened = match open_device(&instance, surface, adapter_name) {
        Ok(o) => o,
        Err(e) => {
            // SAFETY: the surface was created from this instance and nothing uses it.
            unsafe { (instance.fns.destroy_surface_khr)(instance.handle, surface, null()) };
            return Err(e);
        }
    };
    let names = instance.debug_utils;
    let (pipeline_cache, cache_seeded) =
        new_cache(opened.handle, &opened.fns, &opened.cache_key, cache_file);
    // SAFETY: the box is reclaimed by `Device::destroy` (the surface's drop, or the failure below), once.
    let core: &'static DeviceInner = unsafe {
        &*Box::into_raw(Box::new(DeviceInner {
            phys: opened.phys,
            handle: opened.handle,
            fns: opened.fns,
            queue: opened.queue,
            queue_family: opened.family,
            #[cfg(feature = "gputime")]
            timestamp_period: opened.timestamp_period,
            #[cfg(feature = "gputime")]
            timestamp_bits: opened.timestamp_bits,
            bindless: Bindless::new(opened.handle, &opened.fns, opened.max_anisotropy),
            allocator: Mutex::new(Allocator::new(opened.memory, opened.memory_priority)),
            states: Mutex::new(TextureStates::default()),
            graveyard: Mutex::new(Graveyard::new()),
            pending: Mutex::new(Uploads::default()),
            modules: Mutex::new(ShaderModules::new()),
            pipeline_cache,
            cache_key: opened.cache_key,
            cache_path: cache_file.map(String::from),
            cache_saved: AtomicUsize::new(cache_seeded),
            buffers: Table::new(),
            textures: Table::new(),
            views: Table::new(),
            pipelines: Table::new(),
            names,
            instance,
        }))
    };
    let device = Device(core);
    match Surface::new(device, surface) {
        Ok(surface) => Ok((device, surface)),
        Err(e) => {
            // SAFETY: the failed surface kept no copy of the device.
            unsafe { device.destroy() };
            Err(e)
        }
    }
}

struct Opened {
    phys: vk::PhysicalDevice,
    handle: vk::Device,
    fns: vk::DeviceFns,
    queue: vk::Queue,
    family: u32,
    #[cfg(feature = "gputime")]
    timestamp_period: f32,
    #[cfg(feature = "gputime")]
    timestamp_bits: u32,
    max_anisotropy: f32,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// `VK_EXT_memory_priority` is enabled.
    memory_priority: bool,
    cache_key: CacheKey,
}

/// The adapter offers the Vulkan 1.2 `timelineSemaphore` feature.
#[cfg(feature = "sync-timeline")]
fn has_timeline(instance: &Instance, phys: vk::PhysicalDevice) -> bool {
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    f2.p_next = (&raw mut f12).cast();
    // SAFETY: `f12` is chained into `f2`; both outlive the call.
    unsafe { (instance.fns.get_physical_device_features2)(phys, &mut f2) };
    f12.timeline_semaphore != vk::FALSE
}

fn open_device(
    instance: &Instance,
    surface: vk::SurfaceKHR,
    adapter_name: Option<&str>,
) -> Result<Opened, InitError> {
    // (rank, name, physical device, queue family), best first.
    let mut candidates: Vec<(AdapterKind, String, vk::PhysicalDevice, u32)> = Vec::new();
    for phys in instance.physical_devices() {
        let Some((name, kind)) = instance.usable(phys) else {
            continue;
        };
        #[cfg(feature = "sync-timeline")]
        if !has_timeline(instance, phys) {
            continue;
        }
        let families = instance.queue_families(phys);
        let family = families.iter().enumerate().find_map(|(i, f)| {
            if !f
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                || f.queue_count == 0
            {
                return None;
            }
            let mut supported = vk::FALSE;
            // SAFETY: valid physical device, family index, surface and out pointer.
            let r = unsafe {
                (instance.fns.get_physical_device_surface_support_khr)(
                    phys,
                    i as u32,
                    surface,
                    &mut supported,
                )
            };
            (r == vk::VkResult::SUCCESS && supported != vk::FALSE).then_some(i as u32)
        });
        if let Some(family) = family {
            candidates.push((kind, name, phys, family));
        }
    }
    candidates.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    let picked = match adapter_name {
        Some(want) => candidates
            .iter()
            .find(|c| c.1 == want)
            .ok_or_else(|| InitError::AdapterNotFound(String::from(want)))?,
        None => candidates.first().ok_or(InitError::NoAdapter)?,
    };
    let (phys, family) = (picked.2, picked.3);
    anvil_platform::info!("gpu: adapter '", picked.1, "'");

    let mut exts = anvil_platform::vec![vk::KHR_SWAPCHAIN_NAME.as_ptr()];
    // Optional: memory priority (and pageable device-local memory, which builds on it), chained after `f13`.
    let support = instance.priority_support(phys);
    let mut f_pageable = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
    f_pageable.pageable_device_local_memory = vk::TRUE;
    let mut f_priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    f_priority.memory_priority = vk::TRUE;
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    f12.descriptor_indexing = vk::TRUE;
    f12.runtime_descriptor_array = vk::TRUE;
    f12.descriptor_binding_partially_bound = vk::TRUE;
    f12.descriptor_binding_sampled_image_update_after_bind = vk::TRUE;
    f12.descriptor_binding_update_unused_while_pending = vk::TRUE;
    f12.buffer_device_address = vk::TRUE;
    f12.scalar_block_layout = vk::TRUE;
    #[cfg(feature = "sync-timeline")]
    {
        f12.timeline_semaphore = vk::TRUE;
    }
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    f13.dynamic_rendering = vk::TRUE;
    f13.synchronization2 = vk::TRUE;
    f13.shader_demote_to_helper_invocation = vk::TRUE;
    // `pageable` implies `priority`.
    if support.pageable {
        exts.push(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME.as_ptr());
        f_priority.p_next = (&raw mut f_pageable).cast();
    }
    if support.priority {
        exts.push(vk::EXT_MEMORY_PRIORITY_NAME.as_ptr());
        f13.p_next = (&raw mut f_priority).cast();
    }
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    f2.features.multi_draw_indirect = vk::TRUE;
    f2.features.draw_indirect_first_instance = vk::TRUE;
    f2.features.sampler_anisotropy = vk::TRUE;
    f2.features.texture_compression_bc = vk::TRUE;
    f2.features.shader_sampled_image_array_dynamic_indexing = vk::TRUE;
    f12.p_next = (&raw mut f13).cast();
    f2.p_next = (&raw mut f12).cast();
    let priority = 1.0f32;
    let mut queue_info = vk::DeviceQueueCreateInfo::default();
    queue_info.queue_family_index = family;
    queue_info.queue_count = 1;
    queue_info.p_queue_priorities = &priority;
    let mut info = vk::DeviceCreateInfo::default();
    info.p_next = (&raw const f2).cast::<c_void>();
    info.queue_create_info_count = 1;
    info.p_queue_create_infos = &queue_info;
    info.enabled_extension_count = exts.len() as u32;
    info.pp_enabled_extension_names = exts.as_ptr();
    let mut handle = vk::Device::NULL;
    // SAFETY: valid create info (the feature chain outlives the call) and out pointer.
    let r = unsafe { (instance.fns.create_device)(phys, &info, null(), &mut handle) };
    if r != vk::VkResult::SUCCESS {
        return Err(InitError::Device(r));
    }
    // SAFETY: the table loads commands with their real signatures.
    let loaded = unsafe {
        vk::DeviceFns::load(|name| (instance.fns.get_device_proc_addr)(handle, name.as_ptr()))
    };
    let fns = match loaded {
        Ok(f) => f,
        Err(name) => {
            if let Some(f) = instance.proc_addr(c"vkDestroyDevice") {
                // SAFETY: `f` is `vkDestroyDevice` (core 1.0); nothing uses the device.
                unsafe {
                    core::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkDestroyDevice>(f)(
                        handle,
                        null(),
                    );
                }
            }
            return Err(InitError::MissingCommand(name));
        }
    };
    let mut queue = vk::Queue::NULL;
    // SAFETY: family 0..count was requested at creation.
    unsafe { (fns.get_device_queue)(handle, family, 0, &mut queue) };

    let mut props = vk::PhysicalDeviceProperties2::default();
    // SAFETY: valid out pointer.
    unsafe { (instance.fns.get_physical_device_properties2)(phys, &mut props) };
    let l = &props.properties.limits;
    let mut memory = vk::PhysicalDeviceMemoryProperties::default();
    // SAFETY: valid out pointer.
    unsafe { (instance.fns.get_physical_device_memory_properties)(phys, &mut memory) };
    Ok(Opened {
        phys,
        handle,
        fns,
        queue,
        family,
        #[cfg(feature = "gputime")]
        timestamp_period: l.timestamp_period,
        #[cfg(feature = "gputime")]
        timestamp_bits: instance
            .queue_families(phys)
            .get(family as usize)
            .map_or(0, |f| f.timestamp_valid_bits),
        max_anisotropy: l.max_sampler_anisotropy,
        memory,
        memory_priority: support.priority,
        cache_key: CacheKey {
            vendor: props.properties.vendor_id,
            device: props.properties.device_id,
            driver: props.properties.driver_version,
            uuid: props.properties.pipeline_cache_uuid,
        },
    })
}

/// The one logical device of the process. `Copy`: every copy names the same device, which [`Surface`] destroys
/// when it is dropped (with every resource still on it); no copy may be used after that.
#[derive(Clone, Copy)]
pub struct Device(pub(super) &'static DeviceInner);

impl Device {
    /// Destroys the device and everything left on it.
    ///
    /// # Safety
    /// Nothing may use the device, or a handle made by it, afterwards.
    pub(super) unsafe fn destroy(self) {
        // SAFETY: `create` boxed the device; this is its only reclaim.
        drop(unsafe { Box::from_raw(self.0 as *const DeviceInner as *mut DeviceInner) });
    }
}

pub(super) struct DeviceInner {
    pub(super) phys: vk::PhysicalDevice,
    pub(super) handle: vk::Device,
    pub(super) fns: vk::DeviceFns,
    pub(super) queue: vk::Queue,
    pub(super) queue_family: u32,
    #[cfg(feature = "gputime")]
    pub(super) timestamp_period: f32,
    #[cfg(feature = "gputime")]
    pub(super) timestamp_bits: u32,
    pub(super) bindless: Bindless,
    pub(super) allocator: Mutex<Allocator>,
    pub(super) states: Mutex<TextureStates>,
    pub(super) graveyard: Mutex<Graveyard>,
    /// The writes queued since the last frame ([`Surface::end_frame`] swaps them into the frame's slot).
    pub(super) pending: Mutex<Uploads>,
    pub(super) buffers: Table<BufferHot, BufferCold>,
    /// Row ids are the texture-state tracker's ids.
    pub(super) textures: Table<TextureHot, TextureCold>,
    pub(super) views: Table<ViewHot, ViewCold>,
    pub(super) pipelines: Table<vk::Pipeline>,
    /// The shader modules pipelines are built from, shared per shader-table entry.
    pub(super) modules: Mutex<ShaderModules>,
    /// The cache every pipeline is created through.
    pub(super) pipeline_cache: vk::PipelineCache,
    /// Identifies the adapter and driver in the cache file.
    pub(super) cache_key: CacheKey,
    /// The cache file, when the application named one.
    pub(super) cache_path: Option<String>,
    /// The driver data size at the last load or save (`pipeline` module doc).
    pub(super) cache_saved: AtomicUsize,
    /// Labels become `VK_EXT_debug_utils` object names.
    pub(super) names: bool,
    /// Declared last: dropped after the device is destroyed.
    pub(super) instance: Instance,
}

pub(super) enum Dead {
    Buffer(Buffer),
    /// With its views.
    Texture(Texture),
    Pipeline(RenderPipeline),
}

pub(super) struct Graveyard {
    /// The serial of the frame being recorded (the next one submitted), from 1.
    serial: u64,
    /// Oldest first (a push takes the current serial, which never decreases).
    items: Vec<(u64, Dead)>,
    scratch: Vec<Dead>,
}

impl Graveyard {
    const fn new() -> Self {
        Self {
            serial: 1,
            items: Vec::new(),
            scratch: Vec::new(),
        }
    }
}

impl DeviceInner {
    pub(super) fn raw(&self) -> Raw<'_> {
        Raw {
            device: self.handle,
            fns: &self.fns,
        }
    }

    /// Queues `dead` for destruction once the frame being recorded (and every earlier one) completed. A write
    /// queued for the frame that names the resource is covered: that frame is the one being recorded.
    pub(super) fn bury(&self, dead: Dead) {
        let mut g = self.graveyard.lock();
        let serial = g.serial;
        g.items.push((serial, dead));
    }

    /// Closes the frame being recorded: its serial, which the next [`Self::bury`] no longer takes.
    pub(super) fn submit_serial(&self) -> u64 {
        let mut g = self.graveyard.lock();
        let serial = g.serial;
        g.serial += 1;
        serial
    }

    /// The serial of the last submitted frame.
    pub(super) fn submitted(&self) -> u64 {
        self.graveyard.lock().serial - 1
    }

    /// Destroys everything buried with a serial up to `upto` (the frames up to it completed).
    pub(super) fn drain(&self, upto: u64) {
        let mut out = {
            let mut g = self.graveyard.lock();
            let n = g.items.partition_point(|(s, _)| *s <= upto);
            if n == 0 {
                return;
            }
            let mut out = core::mem::take(&mut g.scratch);
            out.extend(g.items.drain(..n).map(|(_, d)| d));
            out
        };
        for dead in out.drain(..) {
            self.destroy(dead);
        }
        let mut g = self.graveyard.lock();
        if g.scratch.capacity() < out.capacity() {
            g.scratch = out;
        }
    }

    fn destroy(&self, dead: Dead) {
        match dead {
            Dead::Buffer(b) => {
                let raw = self.buffers.hot(b.0).raw;
                let alloc = self.buffers.cold(b.0).alloc;
                self.buffers.release(b.0, BufferHot::dead());
                // SAFETY: unused by the GPU (the caller drained its serial) and destroyed once.
                unsafe { (self.fns.destroy_buffer)(self.handle, raw, null()) };
                self.allocator.lock().free(&self.raw(), &alloc);
            }
            Dead::Texture(t) => self.destroy_texture(t),
            Dead::Pipeline(p) => {
                let raw = *self.pipelines.hot(p.0);
                self.pipelines.release(p.0, vk::Pipeline::NULL);
                // SAFETY: as above.
                unsafe { (self.fns.destroy_pipeline)(self.handle, raw, null()) };
            }
        }
    }

    /// Destroys the texture's views (their bindless slots return to the free lists), its tracker row and, unless
    /// the swapchain owns the image, the image. The GPU is done with all of it.
    pub(super) fn destroy_texture(&self, t: Texture) {
        let (dev, fns) = (self.handle, &self.fns);
        let cold = self.textures.cold(t.0);
        let alloc = cold.alloc;
        let mut view = cold.first_view();
        while view != NO_VIEW {
            let hot = self.views.hot(view);
            let (raw, index) = (hot.raw, hot.index);
            let cold = self.views.cold(view);
            let (binding, next) = (cold.binding, cold.next);
            // SAFETY: the GPU is done with the view, which is destroyed once.
            unsafe { (fns.destroy_image_view)(dev, raw, null()) };
            if index != u32::MAX {
                self.bindless.release(binding, index);
            }
            self.views.release(view, ViewHot::dead());
            view = next;
        }
        let raw = self.textures.hot(t.0).raw;
        self.textures.release(t.0, TextureHot::dead());
        self.states.lock().free(t.0);
        if let Some(alloc) = alloc {
            // SAFETY: as above.
            unsafe { (fns.destroy_image)(dev, raw, null()) };
            self.allocator.lock().free(&self.raw(), &alloc);
        }
    }

    pub(super) fn name(&self, ty: vk::ObjectType, handle: u64, label: Option<&str>) {
        let (Some(label), true, Some(set)) =
            (label, self.names, self.fns.set_debug_utils_object_name_ext)
        else {
            return;
        };
        let mut text: Vec<u8> = Vec::with_capacity(label.len() + 1);
        text.extend(label.bytes().filter(|&b| b != 0));
        text.push(0);
        let mut info = vk::DebugUtilsObjectNameInfoEXT::default();
        info.object_type = ty;
        info.object_handle = handle;
        info.p_object_name = text.as_ptr().cast();
        // SAFETY: valid name info; `text` outlives the call.
        unsafe { set(self.handle, &info) };
    }

    fn address_of(&self, buffer: vk::Buffer) -> u64 {
        let mut info = vk::BufferDeviceAddressInfo::default();
        info.buffer = buffer;
        // SAFETY: valid info; the buffer has device-address memory.
        unsafe { (self.fns.get_buffer_device_address)(self.handle, &info) }
    }

    /// A buffer of `size` bytes. `flags` is what [`Device::buffer_mapped`] reports of it (`MAP_READ`).
    pub(super) fn new_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: BufferUsages,
        place: Place,
        force_dedicated: bool,
        label: Option<&str>,
    ) -> Buffer {
        match self.try_new_buffer(size, usage, flags, place, force_dedicated, label) {
            Ok(buffer) => buffer,
            Err(e) => {
                anvil_platform::error!(
                    "out of GPU memory for a ",
                    size,
                    "-byte buffer: ",
                    e.name()
                );
                anvil_platform::process::abort()
            }
        }
    }

    /// [`Self::new_buffer`], or the allocator's error when `place` has no memory for it.
    pub(super) fn try_new_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: BufferUsages,
        place: Place,
        force_dedicated: bool,
        label: Option<&str>,
    ) -> Result<Buffer, vk::VkResult> {
        let mut info = vk::BufferCreateInfo::default();
        info.size = size.max(4);
        info.usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        info.sharing_mode = vk::SharingMode::EXCLUSIVE;
        let mut raw = vk::Buffer::NULL;
        // SAFETY: valid create info and out pointer.
        check(
            unsafe { (self.fns.create_buffer)(self.handle, &info, null(), &mut raw) },
            "vkCreateBuffer",
        );
        let mut ded = vk::MemoryDedicatedRequirements::default();
        let mut reqs = vk::MemoryRequirements2::default();
        reqs.p_next = (&raw mut ded).cast();
        let mut query = vk::BufferMemoryRequirementsInfo2::default();
        query.buffer = raw;
        // SAFETY: valid query; `ded` is chained into `reqs`.
        unsafe { (self.fns.get_buffer_memory_requirements2)(self.handle, &query, &mut reqs) };
        let request = Request {
            reqs: reqs.memory_requirements,
            place,
            linear: true,
            render_target: false,
            dedicated: force_dedicated
                || ded.prefers_dedicated_allocation != 0
                || ded.requires_dedicated_allocation != 0,
            owner: Owner::Buffer(raw),
        };
        let allocated = self.allocator.lock().allocate(&self.raw(), &request);
        let alloc = match allocated {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: the buffer is unused.
                unsafe { (self.fns.destroy_buffer)(self.handle, raw, null()) };
                return Err(e);
            }
        };
        // SAFETY: the memory fits the requirements; the buffer is unbound.
        check(
            unsafe { (self.fns.bind_buffer_memory)(self.handle, raw, alloc.memory, alloc.offset) },
            "vkBindBufferMemory",
        );
        self.name(vk::ObjectType::BUFFER, raw.0, label);
        let address = self.address_of(raw);
        Ok(Buffer(self.buffers.insert(
            BufferHot { raw, address },
            BufferCold {
                size,
                usage: flags,
                alloc,
            },
        )))
    }

    /// A swapchain image as a tracked texture (the swapchain owns the image; destroying the texture destroys only
    /// its views).
    pub(super) fn add_swap_image(
        &self,
        image: vk::Image,
        extent: vk::Extent2D,
        format: TextureFormat,
        usage: TextureUsages,
    ) -> Texture {
        let id = self.textures.insert(
            TextureHot {
                raw: image,
                size: Extent3d {
                    width: extent.width,
                    height: extent.height,
                    depth_or_array_layers: 1,
                },
                mips: 1,
                format,
                uploaded: false,
                written: AtomicBool::new(false),
            },
            TextureCold::new(None, usage),
        );
        self.states.lock().init(id, 1, 1, false, Use::Undefined);
        Texture(id)
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        // SAFETY: the surface (the owner) is gone; nothing runs on the device any more.
        unsafe { (self.fns.device_wait_idle)(self.handle) };
        // Writes that never reached a frame are discarded; their staging goes through the graveyard.
        let mut pending = core::mem::take(self.pending.get_mut());
        pending.clear();
        pending.release(self);
        drop(pending);
        self.drain(u64::MAX);
        // What the game never destroyed.
        for id in 0..self.pipelines.len() {
            if *self.pipelines.hot(id) != vk::Pipeline::NULL {
                self.destroy(Dead::Pipeline(RenderPipeline(id)));
            }
        }
        for id in 0..self.textures.len() {
            if self.textures.hot(id).raw != vk::Image::NULL {
                self.destroy(Dead::Texture(Texture(id)));
            }
        }
        for id in 0..self.buffers.len() {
            if self.buffers.hot(id).raw != vk::Buffer::NULL {
                self.destroy(Dead::Buffer(Buffer(id)));
            }
        }
        let (dev, fns) = (self.handle, self.fns);
        let raw = Raw {
            device: dev,
            fns: &fns,
        };
        self.modules.get_mut().destroy(dev, &fns);
        self.save_pipeline_cache();
        // SAFETY: every pipeline is destroyed.
        unsafe { (fns.destroy_pipeline_cache)(dev, self.pipeline_cache, null()) };
        self.bindless.destroy(dev, &fns);
        self.allocator.get_mut().destroy(&raw);
        // SAFETY: every child object is destroyed.
        unsafe { (fns.destroy_device)(dev, null()) };
    }
}

/// How a new texture's contents start.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Init {
    /// Zeros (colour 0, depth 0.0), cleared by the next frame's uploads; tracked, starting as a copy destination.
    Zeroed,
    /// Written only by the upload path; rests in the shader layout, untracked.
    Uploaded,
    /// Undefined until fully overwritten; tracked, starting `UNDEFINED`.
    Undefined,
}

impl Device {
    #[cfg(feature = "gputime")]
    pub fn timestamp_period(&self) -> f32 {
        self.0.timestamp_period
    }

    #[cfg(feature = "gputime")]
    pub fn supports_timestamps(&self) -> bool {
        self.0.timestamp_bits != 0
    }

    /// Waits until the GPU is idle and destroys everything in the graveyard that the submitted frames used.
    /// Call it between frames (not between [`Surface::begin_frame`] and [`Surface::end_frame`]).
    pub fn wait_idle(&self) {
        // SAFETY: valid device.
        check(
            unsafe { (self.0.fns.device_wait_idle)(self.0.handle) },
            "vkDeviceWaitIdle",
        );
        self.0.drain(self.0.submitted());
    }

    /// A device-local buffer (`MAP_READ`: host-visible and persistently mapped, see [`Self::buffer_mapped`]).
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        let readback = desc.usage.contains(BufferUsages::MAP_READ);
        let mut usage = conv::buffer_usage(desc.usage);
        if readback {
            usage |= vk::BufferUsageFlags::TRANSFER_DST;
        }
        let place = if readback {
            Place::Readback
        } else {
            Place::Device
        };
        self.0
            .new_buffer(desc.size, usage, desc.usage, place, false, desc.label)
    }

    /// A 2D texture (array; cube-compatible when it has 6+ square layers). Its contents start as zeros (colour 0,
    /// depth 0.0): the next frame's uploads clear it. `TRANSFER_DST` usage is implied (the clear).
    pub fn create_texture(&self, desc: &TextureDescriptor<'_>) -> Texture {
        self.create_texture_impl(desc, Init::Zeroed)
    }

    /// Like [`Self::create_texture`], but the contents are undefined until the texture is fully overwritten (a
    /// pass that clears or covers it, or a copy over every subresource): nothing is cleared, and `TRANSFER_DST`
    /// usage is only set when `desc.usage` has `COPY_DST`. Reading it before it is overwritten yields garbage.
    pub fn create_texture_undefined(&self, desc: &TextureDescriptor<'_>) -> Texture {
        self.create_texture_impl(desc, Init::Undefined)
    }

    /// `init`: how the contents start (see [`Init`]).
    pub(super) fn create_texture_impl(&self, desc: &TextureDescriptor<'_>, init: Init) -> Texture {
        let uploaded = init == Init::Uploaded;
        let d = self.0;
        let (w, h, layers) = (
            desc.size.width,
            desc.size.height,
            desc.size.depth_or_array_layers,
        );
        assert!(w > 0 && h > 0 && layers > 0 && desc.mip_level_count > 0);
        let mut info = vk::ImageCreateInfo::default();
        if w == h && layers >= 6 {
            info.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        info.image_type = vk::ImageType::TYPE_2D;
        info.format = conv::format(desc.format);
        info.extent = vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        };
        info.mip_levels = desc.mip_level_count;
        info.array_layers = layers;
        info.samples = vk::SampleCountFlags::TYPE_1;
        info.tiling = vk::ImageTiling::OPTIMAL;
        // Zeroed targets are cleared and uploaded textures are copied into: both need `TRANSFER_DST`.
        let usage = if init == Init::Undefined {
            desc.usage
        } else {
            desc.usage | TextureUsages::COPY_DST
        };
        info.usage = conv::image_usage(usage, desc.format);
        info.sharing_mode = vk::SharingMode::EXCLUSIVE;
        info.initial_layout = vk::ImageLayout::UNDEFINED;
        let mut raw = vk::Image::NULL;
        // SAFETY: valid create info and out pointer.
        check(
            unsafe { (d.fns.create_image)(d.handle, &info, null(), &mut raw) },
            "vkCreateImage",
        );
        let mut ded = vk::MemoryDedicatedRequirements::default();
        let mut reqs = vk::MemoryRequirements2::default();
        reqs.p_next = (&raw mut ded).cast();
        let mut query = vk::ImageMemoryRequirementsInfo2::default();
        query.image = raw;
        // SAFETY: valid query; `ded` is chained into `reqs`.
        unsafe { (d.fns.get_image_memory_requirements2)(d.handle, &query, &mut reqs) };
        let request = Request {
            reqs: reqs.memory_requirements,
            place: Place::Device,
            linear: false,
            render_target: desc.usage.contains(TextureUsages::RENDER_ATTACHMENT),
            dedicated: ded.prefers_dedicated_allocation != 0
                || ded.requires_dedicated_allocation != 0,
            owner: Owner::Image(raw),
        };
        let allocated = d.allocator.lock().allocate(&d.raw(), &request);
        let alloc = match allocated {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: the image is unused.
                unsafe { (d.fns.destroy_image)(d.handle, raw, null()) };
                anvil_platform::error!(
                    "out of GPU memory for a ",
                    w,
                    "x",
                    h,
                    "x",
                    layers,
                    " texture: ",
                    e.name()
                );
                anvil_platform::process::abort();
            }
        };
        // SAFETY: the memory fits the requirements; the image is unbound.
        check(
            unsafe { (d.fns.bind_image_memory)(d.handle, raw, alloc.memory, alloc.offset) },
            "vkBindImageMemory",
        );
        d.name(vk::ObjectType::IMAGE, raw.0, desc.label);
        let initial = match init {
            Init::Zeroed => Use::CopyDst,
            Init::Uploaded => Use::Sampled,
            Init::Undefined => Use::Undefined,
        };
        let id = d.textures.insert(
            TextureHot {
                raw,
                size: desc.size,
                mips: desc.mip_level_count,
                format: desc.format,
                uploaded,
                written: AtomicBool::new(false),
            },
            TextureCold::new(Some(alloc), desc.usage),
        );
        d.states.lock().init(
            id,
            layers,
            desc.mip_level_count,
            desc.format.is_depth(),
            initial,
        );
        let texture = Texture(id);
        // A zeroed render target: the upload path clears it before the frame's commands and the tracker holds it as
        // a copy destination. An uploaded texture is written by the upload path instead; an undefined one is not
        // touched until its first use.
        if init == Init::Zeroed {
            d.pending.lock().push_clear(d, texture);
        }
        texture
    }
}
