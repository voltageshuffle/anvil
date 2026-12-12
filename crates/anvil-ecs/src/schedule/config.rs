use alloc::{vec, vec::Vec};
use variadics_please::all_tuples;

use crate::{
    schedule::{
        condition::SystemCondition,
        graph::{Dependency, DependencyKind, GraphInfo},
        set::{IntoSystemSet, SystemSet, is_system_type_set},
    },
    system::{ErasedSystem, IntoSystem},
};

/// A node a schedule can configure: a system, or a system set by its `u32` id.
pub trait Schedulable: Sized {
    fn into_config(self) -> ScheduleConfig<Self>;
}

impl Schedulable for ErasedSystem {
    fn into_config(self) -> ScheduleConfig<Self> {
        let set = self.set;
        ScheduleConfig {
            metadata: GraphInfo {
                hierarchy: vec![set],
                ..Default::default()
            },
            node: self,
            conditions: Vec::new(),
        }
    }
}

impl Schedulable for u32 {
    fn into_config(self) -> ScheduleConfig<Self> {
        assert!(
            !is_system_type_set(self),
            "configuring system type sets is not allowed"
        );

        ScheduleConfig {
            node: self,
            metadata: GraphInfo::default(),
            conditions: Vec::new(),
        }
    }
}

pub struct ScheduleConfig<T: Schedulable> {
    pub(crate) node: T,
    pub(crate) metadata: GraphInfo,
    pub(crate) conditions: Vec<ErasedSystem>,
}

/// Single or nested configurations for [`Schedulable`]s.
#[must_use]
pub enum ScheduleConfigs<T: Schedulable> {
    ScheduleConfig(ScheduleConfig<T>),
    Configs {
        configs: Vec<ScheduleConfigs<T>>,
        collective_conditions: Vec<ErasedSystem>,
        chained: bool,
    },
}

impl<T: Schedulable> ScheduleConfigs<T> {
    pub(crate) fn in_set_inner(&mut self, set: u32) {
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

    fn depend_inner(&mut self, kind: DependencyKind, set: u32) {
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

    pub(crate) fn push_condition(&mut self, condition: ErasedSystem) {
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

#[diagnostic::on_unimplemented(
    message = "`{Self}` does not describe a valid system configuration",
    label = "invalid system configuration"
)]
pub trait IntoScheduleConfigs<T: Schedulable, Marker>: Sized {
    fn into_configs(self) -> ScheduleConfigs<T>;

    #[track_caller]
    fn in_set(self, set: impl SystemSet) -> ScheduleConfigs<T> {
        self.into_configs().in_set(set)
    }

    fn before<M>(self, set: impl IntoSystemSet<M>) -> ScheduleConfigs<T> {
        self.into_configs().before(set)
    }

    fn after<M>(self, set: impl IntoSystemSet<M>) -> ScheduleConfigs<T> {
        self.into_configs().after(set)
    }

    fn run_if<M>(self, condition: impl SystemCondition<M>) -> ScheduleConfigs<T> {
        self.into_configs().run_if(condition)
    }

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
        let set = set.set_id();
        assert!(
            !is_system_type_set(set),
            "adding arbitrary systems to a system type set is not allowed"
        );

        self.in_set_inner(set);

        self
    }

    fn before<M>(mut self, set: impl IntoSystemSet<M>) -> Self {
        self.depend_inner(DependencyKind::Before, set.into_system_set().set_id());
        self
    }

    fn after<M>(mut self, set: impl IntoSystemSet<M>) -> Self {
        self.depend_inner(DependencyKind::After, set.into_system_set().set_id());
        self
    }

    fn run_if<M>(mut self, condition: impl SystemCondition<M>) -> ScheduleConfigs<T> {
        self.push_condition(ErasedSystem::condition(IntoSystem::into_system(condition)));
        self
    }

    fn chain(mut self) -> Self {
        if let Self::Configs { chained, .. } = &mut self {
            *chained = true;
        }
        self
    }
}

impl<F, Marker> IntoScheduleConfigs<ErasedSystem, Marker> for F
where
    F: IntoSystem<(), (), Marker>,
{
    fn into_configs(self) -> ScheduleConfigs<ErasedSystem> {
        ScheduleConfigs::ScheduleConfig(
            ErasedSystem::system(IntoSystem::into_system(self)).into_config(),
        )
    }
}

impl<S: SystemSet> IntoScheduleConfigs<u32, ()> for S {
    fn into_configs(self) -> ScheduleConfigs<u32> {
        ScheduleConfigs::ScheduleConfig(self.set_id().into_config())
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
