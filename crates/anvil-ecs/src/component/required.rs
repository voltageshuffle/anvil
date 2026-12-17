use anvil_platform::error::Cause;
use anvil_platform::fmt::{Fmt, Sink};
use anvil_platform::slice::SliceExt;
use anvil_platform::{fmt, vec::Vec};
use anvil_ptr::OwningPtr;

use crate::{
    bundle::BundleInfo,
    change_detection::Tick,
    component::{Component, ComponentId, Components, ComponentsRegistrator},
    dense::IdMap,
    entity::Entity,
    query::DebugCheckedUnwrap as _,
    storage::{SparseSets, Table, TableRow},
};

/// A required component's constructor. See [`Component`].
#[derive(Clone, Copy)]
pub struct RequiredComponent {
    pub constructor: RequiredComponentConstructor,
}

/// Type-erased `fn() -> C` plus the initializer that restores `C`.
#[derive(Clone, Copy)]
pub struct RequiredComponentConstructor {
    init: unsafe fn(&Self, &mut Table, &mut SparseSets, Tick, TableRow, Entity),
    make: fn(),
    component_id: ComponentId,
}

/// Writes `make()` as the required component `C` of the entity.
/// # Safety
/// `this.make` must be a `fn() -> C` and `this.component_id` the ID of `C`; the rest as [`RequiredComponentConstructor::initialize`].
unsafe fn init_plain<C: Component>(
    this: &RequiredComponentConstructor,
    table: &mut Table,
    sparse_sets: &mut SparseSets,
    change_tick: Tick,
    table_row: TableRow,
    entity: Entity,
) {
    // SAFETY: `make` was erased from a `fn() -> C` in `RequiredComponentConstructor::new::<C>`.
    let make = unsafe { core::mem::transmute::<fn(), fn() -> C>(this.make) };
    OwningPtr::make(make(), |ptr| {
        // SAFETY: only called from `BundleInfo::write_components`, which upholds the contract.
        unsafe {
            BundleInfo::initialize_required_component(
                table,
                sparse_sets,
                change_tick,
                table_row,
                entity,
                this.component_id,
                C::STORAGE_TYPE,
                ptr,
            );
        }
    });
}

impl RequiredComponentConstructor {
    /// # Safety
    /// `component_id` is the id of `C`.
    pub unsafe fn new<C: Component>(component_id: ComponentId, constructor: fn() -> C) -> Self {
        Self {
            init: init_plain::<C>,
            // SAFETY: `fn() -> C` and `fn()` are both plain function pointers; `init_plain::<C>` restores the type.
            make: unsafe { core::mem::transmute::<fn() -> C, fn()>(constructor) },
            component_id,
        }
    }

    /// # Safety
    /// Only for [`BundleInfo::write_components`]: `table_row` / `entity` name a valid entity that still needs this
    /// component, in the world that owns `table` and `sparse_sets`.
    #[inline]
    pub(crate) unsafe fn initialize(
        &self,
        table: &mut Table,
        sparse_sets: &mut SparseSets,
        change_tick: Tick,
        table_row: TableRow,
        entity: Entity,
    ) {
        // SAFETY: `init` was built together with `make`; the caller upholds the rest.
        unsafe { (self.init)(self, table, sparse_sets, change_tick, table_row, entity) };
    }
}

/// The collection of metadata for components that are required for a given component.
#[derive(Default, Clone)]
pub struct RequiredComponents {
    /// The components that are directly required (i.e. excluding inherited ones), in the order of their precedence.
    /// # Safety
    /// The [`RequiredComponent`] instance associated to each ID must be valid for its component.
    pub(crate) direct: IdMap<RequiredComponent>,
    /// All the components that are required (including inherited ones), in depth-first order.
    /// # Safety
    /// The [`RequiredComponent`] instance associated to each ID must be valid for its component.
    pub(crate) all: IdMap<RequiredComponent>,
}

impl RequiredComponents {
    /// Registers the [`Component`] `C` as an explicitly required component.
    /// # Safety
    ///
    /// - all other components in this [`RequiredComponents`] instance must have been registered in `components`;
    /// - `constructor` must return a constructor valid for `C` given the ID of `C` in `components`.
    unsafe fn register<C: Component>(
        &mut self,
        components: &mut ComponentsRegistrator<'_>,
        constructor: impl FnOnce(ComponentId) -> RequiredComponentConstructor,
    ) {
        let id = components.register_component::<C>();
        // SAFETY: `id` was just registered in `components`; the caller guarantees all other components were registered in `components`.
        unsafe { self.register_constructed(id, components, constructor(id)) };
    }

    /// Registers the [`Component`] with the given `component_id` ID as an explicitly required component.
    /// # Safety
    ///
    /// - `component_id` must be a valid component in `components`;
    /// - all other components in `self` must have been registered in `components`;
    /// - `constructor` must construct a valid instance for the component with ID `component_id`.
    unsafe fn register_constructed(
        &mut self,
        component_id: ComponentId,
        components: &Components,
        constructor: RequiredComponentConstructor,
    ) {
        assert!(!self.direct.contains_key(component_id));

        let required_component = RequiredComponent { constructor };
        self.direct.insert(component_id, required_component);

        // Register inherited required components.
        // SAFETY: the caller guarantees all components that were in `self` have been registered in `components`.
        unsafe {
            Self::register_inherited_required_components_unchecked(
                &mut self.all,
                component_id,
                required_component,
                components,
            );
        }
    }

    /// Rebuild the `all` list
    /// # Safety
    ///
    /// - all components in `self` must have been registered in `components`.
    unsafe fn rebuild_inherited_required_components(&mut self, components: &Components) {
        self.all.clear();

        for (required_id, required_component) in self.direct.iter() {
            // SAFETY: the caller guarantees that all components in this instance have been registered in `components`, meaning both `all` and `required_id` have been registered in `components`.
            unsafe {
                Self::register_inherited_required_components_unchecked(
                    &mut self.all,
                    required_id,
                    *required_component,
                    components,
                );
            }
        }
    }

    /// Registers all the inherited required components from `required_id`.
    /// # Safety
    ///
    /// - all components in `all` must have been registered in `components`;
    /// - `required_id` must have been registered in `components`;
    /// - `required_component` must hold a valid constructor for the component with id `required_id`.
    unsafe fn register_inherited_required_components_unchecked(
        all: &mut IdMap<RequiredComponent>,
        required_id: ComponentId,
        required_component: RequiredComponent,
        components: &Components,
    ) {
        // SAFETY: the caller guarantees that `required_id` is valid in `components`.
        let info = unsafe { components.get_info(required_id).debug_checked_unwrap() };

        if !all.contains_key(required_id) {
            for (inherited_id, inherited_required) in info.required_components().all.iter() {
                // This is an inherited required component: insert it only if not already present.
                // By the invariants of `RequiredComponents`, `info.required_components().all` holds the required
                // components in a depth-first order, and this makes us store the components in `self.all` also
                // in depth-first order, as long as we don't overwrite existing ones.
                //
                // SAFETY: `inherited_required` was associated to `inherited_id`, so it must have been valid for its component.
                all.insert_if_absent(inherited_id, *inherited_required);
            }
        }

        // For direct required components:
        // - insert them after inherited components to follow the depth-first order;
        // - insert them unconditionally in order to make their constructor the one that's used.
        // Note that `insert` does not change the order of components, meaning `component_id` will still appear
        // before any other component that requires it.
        //
        // SAFETY: the caller guarantees that `required_component` is valid for the component with ID `required_id`.
        all.insert(required_id, required_component);
    }
}

impl Components {
    /// Registers the components in `required_components` as required by `requiree`.
    /// # Safety
    ///
    /// - `requiree` must have been registered in `self`
    /// - all components in `required_components` must have been registered in `self`;
    /// - this is called with `requiree` before being called on any component requiring `requiree`.
    pub(crate) unsafe fn register_required_by(
        &mut self,
        requiree: ComponentId,
        required_components: &RequiredComponents,
    ) {
        for &required in required_components.all.keys() {
            // SAFETY: the caller guarantees that all components in `required_components` have been registered in `self`.
            let required_by = unsafe { self.get_required_by_mut(required).debug_checked_unwrap() };
            if !required_by.contains(&requiree) {
                required_by.push(requiree);
            }
        }
    }

    /// Registers the given component `R` and [required components] inherited from it as required by `T`.
    /// # Safety
    ///
    /// - the given component IDs `required` and `requiree` must be valid in `self`;
    /// - the given component ID `required` must be valid for the component type `R`.
    pub(crate) unsafe fn register_required_components<R: Component>(
        &mut self,
        requiree: ComponentId,
        required: ComponentId,
        constructor: fn() -> R,
    ) -> Result<(), RequiredComponentsError> {
        // SAFETY: The caller ensures that the `required` is valid.
        let required_required_components = unsafe {
            self.get_required_components(required)
                .debug_checked_unwrap()
        };

        if required_required_components.all.contains_key(requiree) {
            return Err(RequiredComponentsError::CyclicRequirement(
                requiree, required,
            ));
        }

        // SAFETY: The caller ensures that the `requiree` is valid.
        let required_components = unsafe {
            self.get_required_components_mut(requiree)
                .debug_checked_unwrap()
        };

        if required_components.direct.contains_key(required) {
            return Err(RequiredComponentsError::DuplicateRegistration(
                requiree, required,
            ));
        }

        let old_required_count = required_components.all.len();

        // SAFETY: the caller guarantees that `requiree` is valid in `self`.
        unsafe {
            self.required_components_scope(requiree, |this, required_components| {
                // SAFETY: the caller guarantees that `required` is valid for type `R` in `self`.
                required_components.register_constructed(
                    required,
                    this,
                    RequiredComponentConstructor::new::<R>(required, constructor),
                );
            });
        }

        // Borrow again otherwise it conflicts with the `self.required_components_scope` call.
        // SAFETY: The caller ensures that the `requiree` is valid.
        let required_components = unsafe {
            self.get_required_components_mut(requiree)
                .debug_checked_unwrap()
        };

        let new_required_components = required_components.all.keys()[old_required_count..].to_vec();

        // Get all the new requiree components, i.e. `requiree` and all the components that `requiree` is required by.
        // SAFETY: The caller ensures that the `requiree` is valid.
        let requiree_required_by = unsafe { self.get_required_by(requiree).debug_checked_unwrap() };
        // `requiree` is never in its own `required_by` (that would be a cycle), so the ids are distinct.
        let mut new_requiree_components = Vec::with_capacity(1 + requiree_required_by.len());
        new_requiree_components.push(requiree);
        new_requiree_components.extend_from_slice(requiree_required_by);

        for &indirect_requiree in &new_requiree_components[1..] {
            // SAFETY: `indirect_requiree` comes from `self` so it must be valid.
            unsafe {
                self.required_components_scope(indirect_requiree, |this, required_components| {
                    // Rebuild the inherited required components.
                    // SAFETY: `required_components` comes from `self`, so all its components must have be valid in `self`.
                    required_components.rebuild_inherited_required_components(this);
                });
            }
        }

        for &indirect_required in &new_required_components {
            // SAFETY: `indirect_required` comes from `self`, so it must be valid.
            let required_by = unsafe {
                self.get_required_by_mut(indirect_required)
                    .debug_checked_unwrap()
            };

            // Move the new requirees to the end, in order. After the retain none of them is present.
            required_by.retain(|id| !new_requiree_components.contains(id));
            required_by.extend_from_slice(&new_requiree_components);
        }

        Ok(())
    }

    /// Temporarily take out the [`RequiredComponents`] of the component with id `component_id`
    /// and runs the given closure with mutable access to `self` and the given [`RequiredComponents`].
    ///
    /// SAFETY:
    ///
    /// `component_id` is valid in `self.components`
    unsafe fn required_components_scope<R>(
        &mut self,
        component_id: ComponentId,
        f: impl FnOnce(&mut Self, &mut RequiredComponents) -> R,
    ) -> R {
        struct DropGuard<'a> {
            components: &'a mut Components,
            component_id: ComponentId,
            required_components: RequiredComponents,
        }

        impl Drop for DropGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: The caller ensures that the `component_id` is valid.
                let required_components = unsafe {
                    self.components
                        .get_required_components_mut(self.component_id)
                        .debug_checked_unwrap()
                };

                debug_assert!(required_components.direct.is_empty());
                debug_assert!(required_components.all.is_empty());

                *required_components = core::mem::take(&mut self.required_components);
            }
        }

        let mut guard = DropGuard {
            component_id,
            // SAFETY: The caller ensures that the `component_id` is valid.
            required_components: core::mem::take(unsafe {
                self.get_required_components_mut(component_id)
                    .debug_checked_unwrap()
            }),
            components: self,
        };

        f(guard.components, &mut guard.required_components)
    }
}

/// An error returned when the registration of a required component fails.
#[non_exhaustive]
pub enum RequiredComponentsError {
    DuplicateRegistration(ComponentId, ComponentId),
    CyclicRequirement(ComponentId, ComponentId),
    ArchetypeExists(ComponentId),
}

impl Fmt for RequiredComponentsError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        match self {
            Self::DuplicateRegistration(a, b) => {
                fmt!(
                    f,
                    "Component ",
                    a.index(),
                    " already directly requires component ",
                    b.index()
                )
            }
            Self::CyclicRequirement(a, b) => fmt!(
                f,
                "Cyclic requirement found: the requiree component ",
                a.index(),
                " is required by the required component ",
                b.index()
            ),
            Self::ArchetypeExists(a) => fmt!(
                f,
                "An archetype with the component ",
                a.index(),
                " that requires other components already exists"
            ),
        }
    }
}

impl Cause for RequiredComponentsError {}

pub(super) fn enforce_no_required_components_recursion(
    recursion_check_stack: &[ComponentId],
    required: ComponentId,
) {
    if recursion_check_stack.contains(&required) {
        panic!();
    }
}

/// This is a safe handle around `ComponentsRegistrator` and `RequiredComponents` to register required components.
pub struct RequiredComponentsRegistrator<'a, 'w> {
    components: &'a mut ComponentsRegistrator<'w>,
    required_components: &'a mut RequiredComponents,
}

impl<'a, 'w> RequiredComponentsRegistrator<'a, 'w> {
    /// # Safety
    ///
    /// All components in `required_components` must have been registered in `components`
    pub(super) unsafe fn new(
        components: &'a mut ComponentsRegistrator<'w>,
        required_components: &'a mut RequiredComponents,
    ) -> Self {
        Self {
            components,
            required_components,
        }
    }

    pub fn components_registrator(&mut self) -> &mut ComponentsRegistrator<'w> {
        self.components
    }

    pub fn register_required<C: Component>(&mut self, constructor: fn() -> C) {
        // SAFETY: we internally guarantee that all components in `required_components`
        // are registered in `components`
        unsafe {
            self.required_components
                .register::<C>(self.components, |id| {
                    // SAFETY: `id` is the ID of `C` in `components`.
                    RequiredComponentConstructor::new(id, constructor)
                });
        }
    }
}
