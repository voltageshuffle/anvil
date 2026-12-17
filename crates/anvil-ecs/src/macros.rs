//! Declarative type declarations: [`components!`], [`resources!`], [`messages!`], [`system_sets!`],
//! [`schedule_labels!`], [`relationship!`] and [`system_param!`].
//!
//! Plain types are declared by listing them after their definitions (`components!(Health, Mana);`). A component that
//! needs a hook, required components or the summary tick writes `impl Component` by hand: every item of
//! [`Component`](crate::component::Component) has a default, so the impl names only what differs.
//!
//! Labels list their variants: the generated `match` is exhaustive, so a missing or unknown variant fails to compile.
//! A variant's id is its position (the enums carry no explicit discriminants); its name, for diagnostics, is
//! `Type::Variant`.
//!
//! [`system_param!`] wraps the struct definition (fields are not repeated). Field types name the struct's own
//! lifetimes, which must be `'w` (world borrows) and, when used, `'s` (state borrows). The state is a struct with
//! one field per parameter, instantiated at `'static` (a parameter's state never depends on the borrow lifetimes),
//! so any number of fields works. Type parameters take one bound each.
//!
//! [`SystemParam`]: crate::system::SystemParam

/// `impl Component` with every default (table storage, mutable, no hooks) for each listed type.
#[macro_export]
macro_rules! components {
    ($($ty:ty),+ $(,)?) => {
        $(impl $crate::component::Component for $ty {})+
    };
}

/// `impl Component` (defaults) and `impl Resource` for each listed type.
#[macro_export]
macro_rules! resources {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl $crate::component::Component for $ty {}
            impl $crate::resource::Resource for $ty {}
        )+
    };
}

/// `impl Message` for each listed type.
#[macro_export]
macro_rules! messages {
    ($($ty:ty),+ $(,)?) => {
        $(impl $crate::message::Message for $ty {})+
    };
}

/// `impl SystemSet` for unit structs (`Name`) and unit-variant enums (`Name { A, B }`).
#[macro_export]
macro_rules! system_sets {
    ($($name:ident $({ $($variant:ident),* $(,)? })?),+ $(,)?) => {
        $($crate::__label!(SystemSet, set_id, register_set, $name $({ $($variant),* })?);)+
    };
}

/// `impl ScheduleLabel` for unit structs (`Name`) and unit-variant enums (`Name { A, B }`).
#[macro_export]
macro_rules! schedule_labels {
    ($($name:ident $({ $($variant:ident),* $(,)? })?),+ $(,)?) => {
        $($crate::__label!(ScheduleLabel, schedule_id, register_schedule, $name $({ $($variant),* })?);)+
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __label {
    ($trait:ident, $method:ident, $register:ident, $name:ident) => {
        impl $crate::schedule::$trait for $name {
            #[inline]
            fn $method(&self) -> u32 {
                $crate::label::$register(::core::any::TypeId::of::<Self>(), 0, ::core::stringify!($name))
            }
        }
    };
    ($trait:ident, $method:ident, $register:ident, $name:ident { $($variant:ident),* }) => {
        impl $crate::schedule::$trait for $name {
            #[inline]
            fn $method(&self) -> u32 {
                let (variant, name): (u32, &'static str) = match self {
                    $(Self::$variant => (
                        Self::$variant as u32,
                        ::core::concat!(::core::stringify!($name), "::", ::core::stringify!($variant)),
                    ),)*
                };
                $crate::label::$register(::core::any::TypeId::of::<Self>(), variant, name)
            }
        }
    };
}

/// A relationship pair: `Of.field => Target.field`, with `linked_spawn` when despawning the target despawns its
/// relationship sources. The source holds one `Entity`, the target the `Vec<Entity>`. `Of` is immutable; both get
/// their relationship hooks. Extra per-type component items (e.g. the summary tick) go after `;` in braces.
#[macro_export]
macro_rules! relationship {
    (
        $of:ident . $of_field:tt => $target:ident . $target_field:tt $(, $linked:ident)?
        $(; $of_extra:tt)?
    ) => {
        impl $crate::component::Component for $of {
            type Mutability = $crate::component::Immutable;
            $($crate::__relationship_extra!($of_extra);)?
            fn on_insert() -> ::core::option::Option<$crate::lifecycle::ComponentHook> {
                ::core::option::Option::Some(<Self as $crate::relationship::Relationship>::on_insert)
            }
            fn on_discard() -> ::core::option::Option<$crate::lifecycle::ComponentHook> {
                ::core::option::Option::Some(<Self as $crate::relationship::Relationship>::on_discard)
            }
        }
        impl $crate::relationship::Relationship for $of {
            type RelationshipTarget = $target;
            #[inline(always)]
            fn get(&self) -> $crate::entity::Entity {
                self.$of_field
            }
        }
        impl $crate::component::Component for $target {
            fn on_discard() -> ::core::option::Option<$crate::lifecycle::ComponentHook> {
                ::core::option::Option::Some(<Self as $crate::relationship::RelationshipTarget>::on_discard)
            }
            $crate::__relationship_despawn!($($linked)?);
        }
        impl $crate::relationship::RelationshipTarget for $target {
            const LINKED_SPAWN: bool = $crate::__relationship_linked!($($linked)?);
            type Relationship = $of;
            #[inline]
            fn collection(&self) -> &$crate::__macro_exports::Vec<$crate::entity::Entity> {
                &self.$target_field
            }
            #[inline]
            fn collection_mut_risky(&mut self) -> &mut $crate::__macro_exports::Vec<$crate::entity::Entity> {
                &mut self.$target_field
            }
            #[inline]
            fn from_collection_risky(collection: $crate::__macro_exports::Vec<$crate::entity::Entity>) -> Self {
                Self { $target_field: collection }
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __relationship_extra {
    (summary_tick) => {
        const HAS_SUMMARY_TICK: bool = true;
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __relationship_linked {
    () => {
        false
    };
    (linked_spawn) => {
        true
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __relationship_despawn {
    () => {};
    (linked_spawn) => {
        fn on_despawn() -> ::core::option::Option<$crate::lifecycle::ComponentHook> {
            ::core::option::Option::Some(
                <Self as $crate::relationship::RelationshipTarget>::on_despawn,
            )
        }
    };
}

/// Defines a struct of system params and implements [`SystemParam`](crate::system::SystemParam) (and
/// [`ReadOnlySystemParam`](crate::system::ReadOnlySystemParam) when every field is read-only) for it. Type
/// parameters after the lifetimes take one bound each (`MessageReader<'w, 's, M: Message>`).
#[macro_export]
macro_rules! system_param {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident<$w:lifetime, $s:lifetime $(, $g:ident : $b:path)* $(,)?> {
            $($(#[$fmeta:meta])* $fvis:vis $field:ident : $ty:ty),* $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis struct $name<$w, $s $(, $g: $b)*> {
            $($(#[$fmeta])* $fvis $field: $ty,)*
        }
        $crate::__system_param!(
            $vis $name [$w, $s] [$w, $s] ['_, '_] [$($g: $b),*] { $($field: $ty),* }
        );
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident<$w:lifetime $(, $g:ident : $b:path)* $(,)?> {
            $($(#[$fmeta:meta])* $fvis:vis $field:ident : $ty:ty),* $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis struct $name<$w $(, $g: $b)*> {
            $($(#[$fmeta])* $fvis $field: $ty,)*
        }
        $crate::__system_param!(
            $vis $name [$w, '__s] [$w] ['_] [$($g: $b),*] { $($field: $ty),* }
        );
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __system_param {
    (
        $vis:vis $name:ident [$w:lifetime, $s:lifetime] [$($own:lifetime),+] [$($anon:lifetime),+]
        [$($g:ident : $b:path),*] { $($field:ident : $ty:ty),* }
    ) => {
        const _: () = {
            use $crate::system::SystemParam as __P;

            #[doc(hidden)]
            $vis struct __State<$w, $s $(, $g: $b)*> {
                $($field: <$ty as __P>::State,)*
                __marker: ::core::marker::PhantomData<fn(&$w (), &$s ()) -> ($($g,)*)>,
            }

            impl<$w, $s $(, $g: $b)*> __State<$w, $s $(, $g)*> {
                #[inline]
                fn __init(world: &mut $crate::world::World) -> Self {
                    Self {
                        $($field: <$ty as __P>::init_state(world),)*
                        __marker: ::core::marker::PhantomData,
                    }
                }

                #[inline]
                fn __init_access(
                    &self,
                    meta: &mut $crate::system::SystemMeta,
                    access: &mut $crate::system::SystemAccess,
                    world: &mut $crate::world::World,
                ) {
                    $(<$ty as __P>::init_access(&self.$field, meta, access, world);)*
                }

                #[inline]
                fn __apply(&mut self, meta: &$crate::system::SystemMeta, world: &mut $crate::world::World) {
                    $(<$ty as __P>::apply(&mut self.$field, meta, world);)*
                }

                #[inline]
                fn __queue(&mut self, meta: &$crate::system::SystemMeta, mut world: $crate::world::DeferredWorld) {
                    $(<$ty as __P>::queue(&mut self.$field, meta, world.reborrow());)*
                    let _ = &mut world;
                }
            }

            // SAFETY: every method forwards to the fields' params, which uphold the contract; the struct is a plain
            // aggregate of them.
            unsafe impl<$($g: $b),*> $crate::system::SystemParam for $name<$($anon,)+ $($g),*> {
                type State = __State<'static, 'static $(, $g)*>;
                type Item<$w, $s> = $name<$($own,)+ $($g),*>;

                #[inline]
                fn init_state(world: &mut $crate::world::World) -> Self::State {
                    __State::__init(world)
                }

                #[inline]
                fn init_access(
                    state: &Self::State,
                    meta: &mut $crate::system::SystemMeta,
                    access: &mut $crate::system::SystemAccess,
                    world: &mut $crate::world::World,
                ) {
                    state.__init_access(meta, access, world);
                }

                #[inline]
                fn apply(state: &mut Self::State, meta: &$crate::system::SystemMeta, world: &mut $crate::world::World) {
                    state.__apply(meta, world);
                }

                #[inline]
                fn queue(
                    state: &mut Self::State,
                    meta: &$crate::system::SystemMeta,
                    world: $crate::world::DeferredWorld,
                ) {
                    state.__queue(meta, world);
                }

                #[inline]
                unsafe fn get_param<$w, $s>(
                    state: &$s mut Self::State,
                    meta: &$crate::system::SystemMeta,
                    world: $crate::world::unsafe_world_cell::UnsafeWorldCell<$w>,
                    change_tick: $crate::change_detection::Tick,
                ) -> Self::Item<$w, $s> {
                    $name {
                        // SAFETY: forwarded from the caller; `init_access` registered every field's access.
                        $($field: unsafe {
                            <$ty as __P>::get_param(&mut state.$field, meta, world, change_tick)
                        },)*
                    }
                }
            }

            // SAFETY: only implemented when every field is read-only.
            unsafe impl<$w, $s $(, $g: $b)*> $crate::system::ReadOnlySystemParam for $name<$($own,)+ $($g),*>
            where
                $($ty: $crate::system::ReadOnlySystemParam,)*
            {
            }
        };
    };
}
