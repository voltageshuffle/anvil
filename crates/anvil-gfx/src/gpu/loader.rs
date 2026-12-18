//! The Vulkan loader and instance: `libvulkan.so.1` (fallback `libvulkan.so`) / `vulkan-1.dll` through
//! `anvil_platform::dylib`, `vkGetInstanceProcAddr`, the instance at API 1.3 with `VK_KHR_surface` plus the surface
//! extension of the window's [`anvil_window::RawWindow`] variant, and with `validation` the Khronos validation layer
//! and a `VK_EXT_debug_utils` messenger logging through `anvil_platform::log` (when both are present). It also tells which of
//! `VK_EXT_memory_priority` and `VK_EXT_pageable_device_local_memory` an adapter offers ([`PrioritySupport`]).

use anvil_platform::string::CStrExt;
use anvil_platform::string::String;
use anvil_platform::vec::Vec;
use core::ffi::{CStr, c_char, c_void};
use core::ptr::{null, null_mut};

use anvil_platform::dylib::Library;
use anvil_platform::fmt;
use anvil_vk as vk;
use anvil_window::RawWindow;

#[derive(Clone)]
pub struct AdapterInfo {
    pub name: String,
    pub kind: AdapterKind,
}

/// `VkPhysicalDeviceType`, in the order [`super::create`] prefers them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AdapterKind {
    Discrete,
    Integrated,
    Virtual,
    Other,
    Cpu,
}

pub fn enumerate_adapters() -> Vec<AdapterInfo> {
    let instance = match Instance::new(None, false) {
        Ok(i) => i,
        Err(e) => {
            anvil_platform::warn!("gpu: adapter enumeration: ", e);
            return Vec::new();
        }
    };
    instance
        .physical_devices()
        .into_iter()
        .filter_map(|phys| {
            let (name, kind) = instance.usable(phys)?;
            Some(AdapterInfo { name, kind })
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct PrioritySupport {
    pub(super) priority: bool,
    pub(super) pageable: bool,
}

/// Why [`super::create`] failed.
pub enum InitError {
    Loader,
    Instance(vk::VkResult),
    NoAdapter,
    AdapterNotFound(String),
    MissingCommand(&'static CStr),
    Device(vk::VkResult),
    Surface(vk::VkResult),
}

impl anvil_platform::fmt::Fmt for InitError {
    fn fmt<S: anvil_platform::fmt::Sink + ?Sized>(&self, out: &mut S) {
        match self {
            Self::Loader => out.put("no Vulkan loader"),
            Self::Instance(r) => fmt!(out, "Vulkan instance creation failed: ", r.name()),
            Self::NoAdapter => out.put("no Vulkan 1.3 adapter"),
            Self::AdapterNotFound(name) => fmt!(out, "render adapter '", name, "' not found"),
            Self::MissingCommand(name) => {
                fmt!(out, "Vulkan command ", name.to_string_lossy(), " missing")
            }
            Self::Device(r) => fmt!(out, "Vulkan device creation failed: ", r.name()),
            Self::Surface(r) => fmt!(out, "window surface creation failed: ", r.name()),
        }
    }
}

pub(super) fn enumerate<T: Default + Clone>(
    mut f: impl FnMut(*mut u32, *mut T) -> vk::VkResult,
) -> Vec<T> {
    let mut n = 0u32;
    f(&mut n, null_mut());
    let mut v = anvil_platform::vec![T::default(); n as usize];
    // INCOMPLETE (the list grew between the calls) just returns the first `n`.
    f(&mut n, v.as_mut_ptr());
    v.truncate(n as usize);
    v
}

fn c_name(raw: &[c_char]) -> &CStr {
    // SAFETY: Vulkan name arrays are NUL-terminated.
    unsafe { CStr::from_ptr(raw.as_ptr()) }
}

pub(super) struct Instance {
    pub(super) handle: vk::Instance,
    pub(super) fns: vk::InstanceFns,
    gipa: vk::PFN_vkGetInstanceProcAddr,
    messenger: vk::DebugUtilsMessengerEXT,
    pub(super) debug_utils: bool,
    _lib: Library,
}

impl Instance {
    #[cfg_attr(
        not(any(windows, feature = "wayland", feature = "x11")),
        allow(
            unreachable_code,
            unused,
            reason = "without a window backend `RawWindow` is uninhabited"
        )
    )]
    pub(super) fn new(window: Option<RawWindow>, validation: bool) -> Result<Self, InitError> {
        #[cfg(windows)]
        let names: &[&CStr] = &[c"vulkan-1.dll"];
        #[cfg(not(windows))]
        let names: &[&CStr] = &[c"libvulkan.so.1", c"libvulkan.so"];
        let lib = Library::open(names).ok_or(InitError::Loader)?;
        let gipa = lib
            .symbol(c"vkGetInstanceProcAddr")
            .ok_or(InitError::Loader)?;
        // SAFETY: `vkGetInstanceProcAddr` has this signature.
        let gipa = unsafe {
            core::mem::transmute::<*mut c_void, vk::PFN_vkGetInstanceProcAddr>(gipa.as_ptr())
        };
        // SAFETY: the table loads commands with their real signatures.
        let entry = unsafe { vk::EntryFns::load(|name| gipa(vk::Instance::NULL, name.as_ptr())) }
            .map_err(InitError::MissingCommand)?;

        let exts = enumerate(|n, p| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe { (entry.enumerate_instance_extension_properties)(null(), n, p) }
        });
        let has_ext = |name: &CStr| exts.iter().any(|e| c_name(&e.extension_name) == name);
        let mut ext_names: Vec<*const c_char> = Vec::new();
        // `VK_KHR_surface` is always on: the instance command table needs its commands even without a window.
        let mut wanted = anvil_platform::vec![vk::KHR_SURFACE_NAME];
        if let Some(w) = window {
            wanted.push(match w {
                #[cfg(all(unix, feature = "wayland"))]
                RawWindow::Wayland { .. } => vk::KHR_WAYLAND_SURFACE_NAME,
                #[cfg(all(unix, feature = "x11"))]
                RawWindow::Xcb { .. } => vk::KHR_XCB_SURFACE_NAME,
                #[cfg(windows)]
                RawWindow::Win32 { .. } => vk::KHR_WIN32_SURFACE_NAME,
            });
        }
        for name in wanted {
            if !has_ext(name) {
                return Err(InitError::Instance(
                    vk::VkResult::ERROR_EXTENSION_NOT_PRESENT,
                ));
            }
            ext_names.push(name.as_ptr());
        }
        let layers = enumerate(|n, p| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe { (entry.enumerate_instance_layer_properties)(n, p) }
        });
        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let mut layer_names: Vec<*const c_char> = Vec::new();
        let mut debug_utils = false;
        if validation {
            if has_ext(vk::EXT_DEBUG_UTILS_NAME)
                && layers
                    .iter()
                    .any(|l| c_name(&l.layer_name) == validation_layer)
            {
                layer_names.push(validation_layer.as_ptr());
                ext_names.push(vk::EXT_DEBUG_UTILS_NAME.as_ptr());
                debug_utils = true;
            } else {
                anvil_platform::warn!(
                    "gpu: validation requested but VK_LAYER_KHRONOS_validation is not installed"
                );
            }
        }
        // Section labels need only the extension, not the layer.
        #[cfg(feature = "labels")]
        if !debug_utils && has_ext(vk::EXT_DEBUG_UTILS_NAME) {
            ext_names.push(vk::EXT_DEBUG_UTILS_NAME.as_ptr());
            debug_utils = true;
        }

        let mut app = vk::ApplicationInfo::default();
        app.p_application_name = c"anvil".as_ptr();
        app.p_engine_name = c"anvil-gfx".as_ptr();
        app.api_version = vk::API_VERSION_1_3;
        let mut info = vk::InstanceCreateInfo::default();
        info.p_application_info = &app;
        info.enabled_layer_count = layer_names.len() as u32;
        info.pp_enabled_layer_names = layer_names.as_ptr();
        info.enabled_extension_count = ext_names.len() as u32;
        info.pp_enabled_extension_names = ext_names.as_ptr();
        let mut handle = vk::Instance::NULL;
        // SAFETY: valid create info and out pointer.
        let r = unsafe { (entry.create_instance)(&info, null(), &mut handle) };
        if r != vk::VkResult::SUCCESS {
            return Err(InitError::Instance(r));
        }
        // SAFETY: the table loads commands with their real signatures.
        let fns = match unsafe { vk::InstanceFns::load(|name| gipa(handle, name.as_ptr())) } {
            Ok(f) => f,
            Err(name) => {
                // The instance exists but cannot be driven: destroy it through the loader directly.
                // SAFETY: `vkDestroyInstance` is core; nothing else uses the instance.
                if let Some(f) = unsafe { gipa(handle, c"vkDestroyInstance".as_ptr()) } {
                    // SAFETY: `f` is `vkDestroyInstance`.
                    unsafe {
                        core::mem::transmute::<
                            unsafe extern "system" fn(),
                            vk::PFN_vkDestroyInstance,
                        >(f)(handle, null());
                    }
                }
                return Err(InitError::MissingCommand(name));
            }
        };
        let mut instance = Self {
            handle,
            fns,
            gipa,
            messenger: vk::DebugUtilsMessengerEXT::NULL,
            debug_utils,
            _lib: lib,
        };
        if !layer_names.is_empty()
            && let Some(create) = instance.fns.create_debug_utils_messenger_ext
        {
            let mut m = vk::DebugUtilsMessengerCreateInfoEXT::default();
            m.message_severity = vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR;
            m.message_type = vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE;
            m.pfn_user_callback = Some(debug_callback);
            let mut messenger = vk::DebugUtilsMessengerEXT::NULL;
            // SAFETY: valid create info and out pointer; the callback is `extern "system"`.
            if unsafe { create(instance.handle, &m, null(), &mut messenger) }
                == vk::VkResult::SUCCESS
            {
                instance.messenger = messenger;
            }
        }
        Ok(instance)
    }

    pub(super) fn proc_addr(&self, name: &CStr) -> vk::PFN_vkVoidFunction {
        // SAFETY: `name` is NUL-terminated.
        unsafe { (self.gipa)(self.handle, name.as_ptr()) }
    }

    pub(super) fn physical_devices(&self) -> Vec<vk::PhysicalDevice> {
        enumerate(|n, p| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe { (self.fns.enumerate_physical_devices)(self.handle, n, p) }
        })
    }

    pub(super) fn queue_families(
        &self,
        phys: vk::PhysicalDevice,
    ) -> Vec<vk::QueueFamilyProperties> {
        enumerate(|n, p| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe { (self.fns.get_physical_device_queue_family_properties)(phys, n, p) };
            vk::VkResult::SUCCESS
        })
    }

    fn device_extensions(&self, phys: vk::PhysicalDevice) -> Vec<vk::ExtensionProperties> {
        enumerate(|n, e| {
            // SAFETY: valid count and (possibly null) array pointers.
            unsafe { (self.fns.enumerate_device_extension_properties)(phys, null(), n, e) }
        })
    }

    /// Which memory priority extensions the adapter offers: the extension is listed and its feature is set.
    /// Pageable device-local memory needs memory priority too.
    pub(super) fn priority_support(&self, phys: vk::PhysicalDevice) -> PrioritySupport {
        let exts = self.device_extensions(phys);
        let has = |name: &CStr| exts.iter().any(|e| c_name(&e.extension_name) == name);
        let mut priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
        let mut pageable = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default();
        let has_priority = has(vk::EXT_MEMORY_PRIORITY_NAME);
        let has_pageable = has_priority && has(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME);
        // Only the structs of listed extensions may be chained.
        if has_priority {
            f2.p_next = (&raw mut priority).cast();
            if has_pageable {
                priority.p_next = (&raw mut pageable).cast();
            }
            // SAFETY: the structs are chained into `f2`; all outlive the call.
            unsafe { (self.fns.get_physical_device_features2)(phys, &mut f2) };
        }
        let priority = has_priority && priority.memory_priority != 0;
        PrioritySupport {
            priority,
            pageable: priority && has_pageable && pageable.pageable_device_local_memory != 0,
        }
    }

    /// The device's name and kind when it has API 1.3, the layer's features and `VK_KHR_swapchain`.
    pub(super) fn usable(&self, phys: vk::PhysicalDevice) -> Option<(String, AdapterKind)> {
        let mut props = vk::PhysicalDeviceProperties2::default();
        // SAFETY: valid out pointer.
        unsafe { (self.fns.get_physical_device_properties2)(phys, &mut props) };
        let p = &props.properties;
        if p.api_version < vk::API_VERSION_1_3 {
            return None;
        }
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        f12.p_next = (&raw mut f13).cast();
        let mut f2 = vk::PhysicalDeviceFeatures2::default();
        f2.p_next = (&raw mut f12).cast();
        // SAFETY: `f12` and `f13` are chained into `f2`; all outlive the call.
        unsafe { (self.fns.get_physical_device_features2)(phys, &mut f2) };
        let f = &f2.features;
        if f13.dynamic_rendering == 0
            || f13.synchronization2 == 0
            || f13.shader_demote_to_helper_invocation == 0
            || f.sampler_anisotropy == 0
            || f.texture_compression_bc == 0
            || f.shader_sampled_image_array_dynamic_indexing == 0
            || f.multi_draw_indirect == 0
            || f.draw_indirect_first_instance == 0
        {
            return None;
        }
        if f12.descriptor_indexing == 0
            || f12.runtime_descriptor_array == 0
            || f12.descriptor_binding_partially_bound == 0
            || f12.descriptor_binding_sampled_image_update_after_bind == 0
            || f12.descriptor_binding_update_unused_while_pending == 0
            || f12.buffer_device_address == 0
            || f12.scalar_block_layout == 0
        {
            return None;
        }
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default();
        p2.p_next = (&raw mut p12).cast();
        // SAFETY: `p12` is chained into `p2`; both outlive the call.
        unsafe { (self.fns.get_physical_device_properties2)(phys, &mut p2) };
        if p12.max_descriptor_set_update_after_bind_sampled_images < super::bindless::SAMPLED_IMAGES
            || p12.max_per_stage_descriptor_update_after_bind_sampled_images
                < super::bindless::SAMPLED_IMAGES
        {
            return None;
        }
        if !self
            .device_extensions(phys)
            .iter()
            .any(|e| c_name(&e.extension_name) == vk::KHR_SWAPCHAIN_NAME)
        {
            return None;
        }
        let kind = match p.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => AdapterKind::Discrete,
            vk::PhysicalDeviceType::INTEGRATED_GPU => AdapterKind::Integrated,
            vk::PhysicalDeviceType::VIRTUAL_GPU => AdapterKind::Virtual,
            vk::PhysicalDeviceType::CPU => AdapterKind::Cpu,
            _ => AdapterKind::Other,
        };
        Some((String::from(c_name(&p.device_name).to_string_lossy()), kind))
    }

    #[cfg_attr(
        not(any(windows, feature = "wayland", feature = "x11")),
        allow(
            unreachable_code,
            unused,
            reason = "without a window backend `RawWindow` is uninhabited"
        )
    )]
    pub(super) fn create_surface(&self, window: RawWindow) -> Result<vk::SurfaceKHR, InitError> {
        let mut surface = vk::SurfaceKHR::NULL;
        let missing = |name| InitError::MissingCommand(name);
        let r = match window {
            #[cfg(all(unix, feature = "wayland"))]
            RawWindow::Wayland {
                display,
                surface: wl,
            } => {
                let create = self
                    .fns
                    .create_wayland_surface_khr
                    .ok_or(missing(c"vkCreateWaylandSurfaceKHR"))?;
                let mut info = vk::WaylandSurfaceCreateInfoKHR::default();
                info.display = display.as_ptr();
                info.surface = wl.as_ptr();
                // SAFETY: valid create info and out pointer; the window outlives the surface.
                unsafe { create(self.handle, &info, null(), &mut surface) }
            }
            #[cfg(all(unix, feature = "x11"))]
            RawWindow::Xcb { connection, window } => {
                let create = self
                    .fns
                    .create_xcb_surface_khr
                    .ok_or(missing(c"vkCreateXcbSurfaceKHR"))?;
                let mut info = vk::XcbSurfaceCreateInfoKHR::default();
                info.connection = connection.as_ptr();
                info.window = window;
                // SAFETY: as above.
                unsafe { create(self.handle, &info, null(), &mut surface) }
            }
            #[cfg(windows)]
            RawWindow::Win32 { hinstance, hwnd } => {
                let create = self
                    .fns
                    .create_win32_surface_khr
                    .ok_or(missing(c"vkCreateWin32SurfaceKHR"))?;
                let mut info = vk::Win32SurfaceCreateInfoKHR::default();
                info.hinstance = hinstance.as_ptr();
                info.hwnd = hwnd.as_ptr();
                // SAFETY: as above.
                unsafe { create(self.handle, &info, null(), &mut surface) }
            }
        };
        if r == vk::VkResult::SUCCESS {
            Ok(surface)
        } else {
            Err(InitError::Surface(r))
        }
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        if self.messenger != vk::DebugUtilsMessengerEXT::NULL
            && let Some(destroy) = self.fns.destroy_debug_utils_messenger_ext
        {
            // SAFETY: the messenger belongs to this instance and is destroyed once.
            unsafe { destroy(self.handle, self.messenger, null()) };
        }
        // SAFETY: every object created from the instance is gone.
        unsafe { (self.fns.destroy_instance)(self.handle, null()) };
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes a valid callback data struct with NUL-terminated strings.
    let (id, message) = unsafe {
        let d = &*data;
        let text = |p: *const c_char| {
            if p.is_null() {
                anvil_platform::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(p).to_string_lossy()
            }
        };
        (text(d.p_message_id_name), text(d.p_message))
    };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        anvil_platform::error!("vulkan: ", id, ": ", message);
    } else {
        anvil_platform::warn!("vulkan: ", id, ": ", message);
    }
    vk::FALSE
}
