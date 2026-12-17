use anvil_platform::vec::Vec;
use core::any::Any;
use core::{any::TypeId, ops::Deref};

use crate::component::{RequiredComponentsRegistrator, enforce_no_required_components_recursion};
use crate::lifecycle::ComponentHooks;
use crate::{
    component::{
        Component, ComponentDescriptor, ComponentId, Components, RequiredComponents, StorageType,
    },
    query::DebugCheckedUnwrap as _,
};

/// Generates [`ComponentId`]s.
#[derive(Default)]
pub struct ComponentIds {
    next: usize,
}

impl ComponentIds {
    pub fn next_mut(&mut self) -> ComponentId {
        let result = ComponentId::new(self.next);
        self.next += 1;
        result
    }
}

/// A [`Components`] wrapper that enables additional features, like registration.
pub struct ComponentsRegistrator<'w> {
    pub(super) components: &'w mut Components,
    pub(super) ids: &'w mut ComponentIds,
    pub(super) recursion_check_stack: Vec<ComponentId>,
}

impl Deref for ComponentsRegistrator<'_> {
    type Target = Components;

    fn deref(&self) -> &Self::Target {
        self.components
    }
}

impl<'w> ComponentsRegistrator<'w> {
    /// Constructs a new [`ComponentsRegistrator`].
    /// # Safety
    ///
    /// The [`Components`] and [`ComponentIds`] must match.
    /// For example, they must be from the same world.
    pub unsafe fn new(components: &'w mut Components, ids: &'w mut ComponentIds) -> Self {
        Self {
            components,
            ids,
            recursion_check_stack: Vec::new(),
        }
    }

    #[inline]
    pub fn register_component<T: Component>(&mut self) -> ComponentId {
        self.register_component_checked(
            TypeId::of::<T>(),
            ComponentDescriptor::new::<T>,
            T::register_required_components,
            ComponentHooks::update_from_component::<T>,
        )
    }

    #[inline(never)]
    fn register_component_checked(
        &mut self,
        type_id: TypeId,
        descriptor: fn() -> ComponentDescriptor,
        register_required_components: fn(ComponentId, &mut RequiredComponentsRegistrator),
        update_from_component: fn(&mut ComponentHooks) -> &mut ComponentHooks,
    ) -> ComponentId {
        if let Some(&id) = self.indices.get(&type_id) {
            enforce_no_required_components_recursion(&self.recursion_check_stack, id);
            return id;
        }

        let id = self.ids.next_mut();
        // SAFETY: The component is not currently registered, and the id is fresh.
        unsafe {
            self.register_component_unchecked(
                type_id,
                id,
                descriptor(),
                register_required_components,
                update_from_component,
            );
        }
        id
    }

    /// # Safety
    ///
    /// Neither this component, nor its id may be registered. This must be a new registration.
    unsafe fn register_component_unchecked(
        &mut self,
        type_id: TypeId,
        id: ComponentId,
        descriptor: ComponentDescriptor,
        register_required_components: fn(ComponentId, &mut RequiredComponentsRegistrator),
        update_from_component: fn(&mut ComponentHooks) -> &mut ComponentHooks,
    ) {
        // SAFETY: ensured by caller.
        unsafe {
            self.components.register_component_inner(id, descriptor);
        }
        let prev = self.components.indices.insert(type_id, id);
        debug_assert!(prev.is_none());

        self.recursion_check_stack.push(id);
        let mut required_components = RequiredComponents::default();
        // SAFETY: `required_components` is empty
        let mut required_components_registrator =
            unsafe { RequiredComponentsRegistrator::new(self, &mut required_components) };
        register_required_components(id, &mut required_components_registrator);
        // SAFETY: `id` was just registered in `self`.
        unsafe {
            self.components
                .register_required_by(id, &required_components);
        }
        self.recursion_check_stack.pop();

        // SAFETY: we just inserted it in `register_component_inner`
        let info = unsafe {
            &mut self
                .components
                .components
                .get_mut(id.index())
                .debug_checked_unwrap()
                .as_mut()
                .debug_checked_unwrap()
        };

        update_from_component(&mut info.hooks);

        info.required_components = required_components;
    }

    #[inline]
    pub fn register_non_send<T: Any>(&mut self) -> ComponentId {
        // SAFETY: The [`ComponentDescriptor`] matches the [`TypeId`]
        unsafe {
            self.register_non_send_with(TypeId::of::<T>(), || {
                ComponentDescriptor::new_non_send::<T>(StorageType::default())
            })
        }
    }

    /// Same as [`Components::register_non_send_unchecked`] but handles safety.
    /// # Safety
    ///
    /// The [`ComponentDescriptor`] must match the [`TypeId`].
    #[inline]
    unsafe fn register_non_send_with(
        &mut self,
        type_id: TypeId,
        descriptor: fn() -> ComponentDescriptor,
    ) -> ComponentId {
        if let Some(id) = self.indices.get(&type_id) {
            return *id;
        }

        let id = self.ids.next_mut();
        // SAFETY: The resource is not currently registered, the id is fresh, and the [`ComponentDescriptor`] matches the [`TypeId`]
        unsafe {
            self.components
                .register_non_send_unchecked(type_id, id, descriptor());
        }
        id
    }
}
