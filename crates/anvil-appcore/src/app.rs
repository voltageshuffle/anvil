use crate::{Main, MainSchedulePlugin, Plugins};
use anvil_ecs::{
    message::{MessageCursor, MessageRegistry},
    observer::IntoObserver,
    prelude::*,
    schedule::ScheduleLabel,
    system::ErasedSystem,
};
use core::{fmt::Debug, num::NonZero};

/// [`App`] owns the [`World`] and the runner. It automates the setup of a
/// [standard lifecycle](Main) and provides interface glue for [plugins](`crate::Plugin`).
#[must_use]
pub struct App {
    world: World,
    runner: fn(App) -> AppExit,
}

impl Debug for App {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "App")
    }
}

impl Default for App {
    fn default() -> Self {
        let mut app = App::empty();
        app.add_plugins(MainSchedulePlugin);
        app.add_message::<AppExit>();

        app
    }
}

impl App {
    /// Creates an app with the main schedule and exit message installed.
    pub fn new() -> App {
        App::default()
    }

    /// Creates an app with no schedules, plugins or messages.
    pub fn empty() -> App {
        let mut world = World::new();
        world.init_resource::<Schedules>();
        world.resource_mut::<Schedules>().add_systems(
            crate::First,
            anvil_ecs::message::message_update_system
                .in_set(anvil_ecs::message::MessageUpdateSystems),
        );
        Self {
            world,
            runner: run_once,
        }
    }

    /// Runs [`Main`] once, then clears change trackers.
    pub fn update(&mut self) {
        self.world.run_schedule(Main);
        self.world.clear_trackers();
    }

    /// Runs the app through its runner, consuming its contents.
    pub fn run(&mut self) -> AppExit {
        let runner = self.runner;
        runner(core::mem::replace(self, App::empty()))
    }

    /// Sets the function that runs the app.
    pub fn set_runner(&mut self, f: fn(App) -> AppExit) -> &mut Self {
        self.runner = f;
        self
    }

    /// Adds systems to a schedule, creating it if needed.
    pub fn add_systems<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        systems: impl IntoScheduleConfigs<ErasedSystem, M>,
    ) -> &mut Self {
        self.world
            .resource_mut::<Schedules>()
            .add_systems(schedule, systems);
        self
    }

    /// Configures system sets in a schedule.
    #[track_caller]
    pub fn configure_sets<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        sets: impl IntoScheduleConfigs<u32, M>,
    ) -> &mut Self {
        self.world
            .resource_mut::<Schedules>()
            .configure_sets(schedule, sets);
        self
    }

    /// Registers a [`Message`] type, aged with the simulation (see [`MessageRegistry`]).
    pub fn add_message<M: Message>(&mut self) -> &mut Self {
        MessageRegistry::register_message::<M>(&mut self.world, false);
        self
    }

    /// Registers a [`Message`] type aged once per app frame whatever `Time` says, for messages the native window
    /// layer writes.
    pub fn add_frame_message<M: Message>(&mut self) -> &mut Self {
        MessageRegistry::register_message::<M>(&mut self.world, true);
        self
    }

    pub fn insert_resource<R: Resource>(&mut self, resource: R) -> &mut Self {
        self.world.insert_resource(resource);
        self
    }

    /// Initializes a [`Resource`] from its [`FromWorld`] impl.
    pub fn init_resource<R: Resource + FromWorld>(&mut self) -> &mut Self {
        self.world.init_resource::<R>();
        self
    }

    /// Inserts a non-send resource.
    pub fn insert_non_send<R: 'static>(&mut self, resource: R) -> &mut Self {
        self.world.insert_non_send(resource);
        self
    }

    /// Initializes a non-send resource from its [`FromWorld`] impl.
    pub fn init_non_send<R: 'static + FromWorld>(&mut self) -> &mut Self {
        self.world.init_non_send::<R>();
        self
    }

    /// Adds a [`Plugin`], or a tuple of plugins.
    #[track_caller]
    pub fn add_plugins<M>(&mut self, plugins: impl Plugins<M>) -> &mut Self {
        plugins.add_to_app(self);
        self
    }

    /// Registers `R` as a required component of `T`, constructed with [`Default`].
    pub fn register_required_components<T: Component, R: Component + Default>(
        &mut self,
    ) -> &mut Self {
        self.world.register_required_components::<T, R>();
        self
    }

    /// Returns the [`World`].
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Returns the [`World`] mutably.
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Inserts a schedule, replacing any with the same label.
    pub fn add_schedule(&mut self, schedule: Schedule) -> &mut Self {
        self.world.resource_mut::<Schedules>().insert(schedule);
        self
    }

    /// Returns the exit requested through [`AppExit`] messages, if any.
    pub fn should_exit(&self) -> Option<AppExit> {
        let mut reader = MessageCursor::default();

        let messages = self.world().get_resource::<Messages<AppExit>>()?;
        let mut messages = reader.read(messages);

        if messages.len() != 0 {
            return Some(
                messages
                    .find(|exit| exit.is_error())
                    .cloned()
                    .unwrap_or(AppExit::Success),
            );
        }

        None
    }

    /// Adds an observer to the world.
    pub fn add_observer<M>(&mut self, observer: impl IntoObserver<M>) -> &mut Self {
        self.world.add_observer(observer);
        self
    }
}

fn run_once(mut app: App) -> AppExit {
    app.update();
    app.should_exit().unwrap_or(AppExit::Success)
}

/// A [`Message`] that makes the app exit. Write it from any system.
#[derive(Message, Debug, Clone, Default, PartialEq, Eq)]
pub enum AppExit {
    /// The app exited without error.
    #[default]
    Success,
    /// The app exited with an error code.
    Error(NonZero<u8>),
}

impl AppExit {
    /// Creates an [`AppExit::Error`] with code 1.
    #[must_use]
    pub const fn error() -> Self {
        Self::Error(NonZero::<u8>::MIN)
    }

    /// Returns `true` for [`AppExit::Error`].
    #[must_use]
    pub const fn is_error(&self) -> bool {
        matches!(self, AppExit::Error(_))
    }
}
