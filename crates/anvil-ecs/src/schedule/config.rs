use alloc::{boxed::Box, vec, vec::Vec};
use variadics_please::all_tuples;

use crate::{
    schedule::{
        condition::{BoxedCondition, SystemCondition},
        graph::{Dependency, DependencyKind, GraphInfo},
        set::{InternedSystemSet, IntoSystemSet, SystemSet},
    },
    system::{BoxedSystem, IntoSystem, System},
};

fn new_condition<M>(condition: impl SystemCondition<M>) -> BoxedCondition {
    let condition_system = IntoSystem::into_system(condition);
    assert!(
        condition_system.is_send(),
        "SystemCondition `{}` accesses `NonSend` resources. This is not currently supported.",
        condition_system.name()
    );

    Box::new(condition_system)
}

/// A node a schedule can configure: a system or a system set.
pub trait Schedulable: Sized {
    /// Initializes a configuration from this node.
    fn into_config(self) -> ScheduleConfig<Self>;
}

impl Schedulable for BoxedSystem {
    fn into_config(self) -> ScheduleConfig<Self> {
        let sets = self.default_system_sets();
        ScheduleConfig {
            node: self,
            metadata: GraphInfo {
                hierarchy: sets,
                ..Default::default()
            },
            conditions: Vec::new(),
        }
    }
}

impl Schedulable for InternedSystemSet {
    fn into_config(self) -> ScheduleConfig<Self> {
        assert!(
            self.system_type().is_none(),
            "configuring system type sets is not allowed"
        );

        ScheduleConfig {
            node: self,
            metadata: GraphInfo::default(),
            conditions: Vec::new(),
        }
    }
}

/// Configuration of a single node: the node, where it sits in the schedule graph, and its run
/// conditions.
pub struct ScheduleConfig<T: Schedulable> {
    pub(crate) node: T,
    pub(crate) metadata: GraphInfo,
    pub(crate) conditions: Vec<BoxedCondition>,
}

/// Single or nested configurations for [`Schedulable`]s.
#[must_use]
pub enum ScheduleConfigs<T: Schedulable> {
    /// Configuration for a single [`Schedulable`].
    ScheduleConfig(ScheduleConfig<T>),
    /// Configuration for a tuple of nested `Configs` instances.
    Configs {
        /// Configuration for each element of the tuple.
        configs: Vec<ScheduleConfigs<T>>,
        /// Run conditions applied to everything in the tuple.
        collective_conditions: Vec<BoxedCondition>,
        /// Whether successive elements are ordered `before -> after`.
        chained: bool,
    },
}

impl<T: Schedulable> ScheduleConfigs<T> {
    pub(crate) fn in_set_inner(&mut self, set: InternedSystemSet) {
        match self {
            Self::ScheduleConfig(config) => {
                config.metadata.hierarchy.push(set);
            }
            Self::Configs { configs, .. } => {
                for config in configs {
                    config.in_set_inner(set);
                }
            }
        }
    }

    fn depend_inner(&mut self, kind: DependencyKind, set: InternedSystemSet) {
        match self {
            Self::ScheduleConfig(config) => {
                config.metadata.dependencies.push(Dependency { kind, set });
            }
            Self::Configs { configs, .. } => {
                for config in configs {
                    config.depend_inner(kind, set);
                }
            }
        }
    }

    pub(crate) fn run_if_dyn(&mut self, condition: BoxedCondition) {
        match self {
            Self::ScheduleConfig(config) => {
                config.conditions.push(condition);
            }
            Self::Configs {
                collective_conditions,
                ..
            } => {
                collective_conditions.push(condition);
            }
        }
    }
}

/// Types that convert into a [`ScheduleConfigs`]: systems (functions whose arguments all implement
/// [`SystemParam`](crate::system::SystemParam)), system sets, and tuples of them. Use as an
/// argument bound only.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not describe a valid system configuration",
    label = "invalid system configuration"
)]
pub trait IntoScheduleConfigs<T: Schedulable, Marker>: Sized {
    /// Convert into a [`ScheduleConfigs`].
    fn into_configs(self) -> ScheduleConfigs<T>;

    /// Add these systems to the provided `set`.
    #[track_caller]
    fn in_set(self, set: impl SystemSet) -> ScheduleConfigs<T> {
        self.into_configs().in_set(set)
    }

    /// Runs before all systems in `set`. If `self` has systems with deferred buffers
    /// ([`Commands`](crate::system::Commands)), an [`ApplyDeferred`](crate::schedule::ApplyDeferred)
    /// is inserted so the systems in `set` see their effect.
    ///
    /// Ordering against a set that is never scheduled has no effect, and so has ordering against a
    /// set in a different schedule; [`.chain`](Self::chain) is usually more convenient.
    fn before<M>(self, set: impl IntoSystemSet<M>) -> ScheduleConfigs<T> {
        self.into_configs().before(set)
    }

    /// Runs after all systems in `set`; the mirror of [`before`](Self::before).
    fn after<M>(self, set: impl IntoSystemSet<M>) -> ScheduleConfigs<T> {
        self.into_configs().after(set)
    }

    /// Run the systems only if the [`SystemCondition`] is `true`.
    ///
    /// The condition is evaluated at most once per schedule run, when the first system it guards
    /// is about to run, so it may no longer hold for later systems in a multi-system group.
    fn run_if<M>(self, condition: impl SystemCondition<M>) -> ScheduleConfigs<T> {
        self.into_configs().run_if(condition)
    }

    /// Treat this collection as a sequence: each element is ordered after the previous one, with an
    /// [`ApplyDeferred`](crate::schedule::ApplyDeferred) inserted after elements that have
    /// deferred buffers.
    fn chain(self) -> ScheduleConfigs<T> {
        self.into_configs().chain()
    }
}

impl<T: Schedulable> IntoScheduleConfigs<T, ()> for ScheduleConfigs<T> {
    fn into_configs(self) -> Self {
        self
    }

    #[track_caller]
    fn in_set(mut self, set: impl SystemSet) -> Self {
        assert!(
            set.system_type().is_none(),
            "adding arbitrary systems to a system type set is not allowed"
        );

        self.in_set_inner(set.intern());

        self
    }

    fn before<M>(mut self, set: impl IntoSystemSet<M>) -> Self {
        self.depend_inner(DependencyKind::Before, set.into_system_set().intern());
        self
    }

    fn after<M>(mut self, set: impl IntoSystemSet<M>) -> Self {
        self.depend_inner(DependencyKind::After, set.into_system_set().intern());
        self
    }

    fn run_if<M>(mut self, condition: impl SystemCondition<M>) -> ScheduleConfigs<T> {
        self.run_if_dyn(new_condition(condition));
        self
    }

    fn chain(mut self) -> Self {
        // a single config has nothing to chain
        if let Self::Configs { chained, .. } = &mut self {
            *chained = true;
        }
        self
    }
}

impl<F, Marker> IntoScheduleConfigs<BoxedSystem, Marker> for F
where
    F: IntoSystem<(), (), Marker>,
{
    fn into_configs(self) -> ScheduleConfigs<BoxedSystem> {
        let boxed_system = Box::new(IntoSystem::into_system(self));
        ScheduleConfigs::ScheduleConfig(BoxedSystem::into_config(boxed_system))
    }
}

impl IntoScheduleConfigs<BoxedSystem, ()> for BoxedSystem<(), ()> {
    fn into_configs(self) -> ScheduleConfigs<BoxedSystem> {
        ScheduleConfigs::ScheduleConfig(BoxedSystem::into_config(self))
    }
}

impl<S: SystemSet> IntoScheduleConfigs<InternedSystemSet, ()> for S {
    fn into_configs(self) -> ScheduleConfigs<InternedSystemSet> {
        ScheduleConfigs::ScheduleConfig(InternedSystemSet::into_config(self.intern()))
    }
}

#[doc(hidden)]
pub struct ScheduleConfigTupleMarker;

macro_rules! impl_node_type_collection {
    ($(#[$meta:meta])* $(($param: ident, $sys: ident)),*) => {
        $(#[$meta])*
        impl<$($param, $sys),*, T: Schedulable> IntoScheduleConfigs<T, (ScheduleConfigTupleMarker, $($param,)*)> for ($($sys,)*)
        where
            $($sys: IntoScheduleConfigs<T, $param>),*
        {
            #[allow(
                non_snake_case,
                reason = "Variable names are provided by the macro caller, not by us."
            )]
            fn into_configs(self) -> ScheduleConfigs<T> {
                let ($($sys,)*) = self;
                ScheduleConfigs::Configs {
                    chained: false,
                    configs: vec![$($sys.into_configs(),)*],
                    collective_conditions: Vec::new(),
                }
            }
        }
    }
}

all_tuples!(impl_node_type_collection, 1, 20, P, S);
