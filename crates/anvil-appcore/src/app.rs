use crate::{Main, MainSchedulePlugin, PlaceholderPlugin, Plugin, Plugins, PluginsState};
use alloc::{
    boxed::Box,
    string::{String, ToString},
    vec::Vec,
};
use anvil_base::collections::HashSet;
use anvil_ecs::{
    message::MessageCursor,
    observer::IntoObserver,
    prelude::*,
    schedule::{InternedSystemSet, ScheduleLabel},
    system::ScheduleSystem,
};
use core::{fmt::Debug, num::NonZero};
use log::debug;

#[derive(Debug, thiserror::Error)]
pub(crate) enum AppError {
    #[error("duplicate plugin {plugin_name:?}")]
    DuplicatePlugin { plugin_name: String },
}

/// [`App`] owns the [`World`], the plugin registry and the runner. It automates the setup of a
/// [standard lifecycle](Main) and provides interface glue for [plugins](`Plugin`).
#[must_use]
pub struct App {
    world: World,
    plugin_registry: Vec<Box<dyn Plugin>>,
    plugin_names: HashSet<String>,
    plugin_build_depth: usize,
    plugins_state: PluginsState,
    runner: RunnerFn,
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
                .in_set(anvil_ecs::message::MessageUpdateSystems)
                .run_if(anvil_ecs::message::message_update_condition),
        );
        Self {
            world,
            plugin_registry: Vec::new(),
            plugin_names: HashSet::default(),
            plugin_build_depth: 0,
            plugins_state: PluginsState::Adding,
            runner: Box::new(run_once),
        }
    }

    /// Runs [`Main`] once, then clears change trackers.
    pub fn update(&mut self) {
        if self.is_building_plugins() {
            panic!("App::update() was called while a plugin was building.");
        }

        self.world.run_schedule(Main);
        self.world.clear_trackers();
    }

    /// Runs the app through its runner, consuming its contents.
    pub fn run(&mut self) -> AppExit {
        if self.is_building_plugins() {
            panic!("App::run() was called while a plugin was building.");
        }

        let runner = core::mem::replace(&mut self.runner, Box::new(run_once));
        let app = core::mem::replace(self, App::empty());
        (runner)(app)
    }

    /// Sets the function that runs the app.
    pub fn set_runner(&mut self, f: impl FnOnce(App) -> AppExit + 'static) -> &mut Self {
        self.runner = Box::new(f);
        self
    }

    /// Returns the aggregate readiness of all added plugins.
    #[inline]
    pub fn plugins_state(&mut self) -> PluginsState {
        match self.plugins_state {
            PluginsState::Adding => {
                let mut state = PluginsState::Ready;
                let plugins = core::mem::take(&mut self.plugin_registry);
                for plugin in &plugins {
                    if !plugin.ready(self) {
                        state = PluginsState::Adding;
                        break;
                    }
                }
                self.plugin_registry = plugins;
                state
            }
            state => state,
        }
    }

    /// Runs [`Plugin::finish`] for every added plugin.
    pub fn finish(&mut self) {
        // do hokey pokey with a boxed zst plugin (doesn't allocate)
        let mut hokeypokey: Box<dyn Plugin> = Box::new(HokeyPokey);
        for i in 0..self.plugin_registry.len() {
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
            hokeypokey.finish(self);
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
        }
        self.plugins_state = PluginsState::Finished;
    }

    /// Runs [`Plugin::cleanup`] for every added plugin.
    pub fn cleanup(&mut self) {
        let mut hokeypokey: Box<dyn Plugin> = Box::new(HokeyPokey);
        for i in 0..self.plugin_registry.len() {
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
            hokeypokey.cleanup(self);
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
        }
        self.plugins_state = PluginsState::Cleaned;
    }

    fn is_building_plugins(&self) -> bool {
        self.plugin_build_depth > 0
    }

    /// Adds systems to a schedule, creating it if needed.
    pub fn add_systems<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        systems: impl IntoScheduleConfigs<ScheduleSystem, M>,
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
        sets: impl IntoScheduleConfigs<InternedSystemSet, M>,
    ) -> &mut Self {
        self.world
            .resource_mut::<Schedules>()
            .configure_sets(schedule, sets);
        self
    }

    /// Registers a [`Message`] type and its update system.
    pub fn add_message<M: Message>(&mut self) -> &mut Self {
        if !self.world.contains_resource::<Messages<M>>() {
            anvil_ecs::message::MessageRegistry::register_message::<M>(&mut self.world);
        }
        self
    }

    /// Inserts a [`Resource`].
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

    pub(crate) fn add_boxed_plugin(
        &mut self,
        plugin: Box<dyn Plugin>,
    ) -> Result<&mut Self, AppError> {
        debug!("added plugin: {}", plugin.name());
        if plugin.is_unique() && self.plugin_names.contains(plugin.name()) {
            Err(AppError::DuplicatePlugin {
                plugin_name: plugin.name().to_string(),
            })?;
        }

        // Reserve position in the plugin registry. If the plugin adds more plugins,
        // they'll all end up in insertion order.
        let index = self.plugin_registry.len();
        self.plugin_registry.push(Box::new(PlaceholderPlugin));

        self.plugin_build_depth += 1;
        plugin.build(self);
        self.plugin_names.insert(plugin.name().to_string());
        self.plugin_build_depth -= 1;

        self.plugin_registry[index] = plugin;
        Ok(self)
    }

    /// Adds a [`Plugin`], or a tuple of plugins.
    #[track_caller]
    pub fn add_plugins<M>(&mut self, plugins: impl Plugins<M>) -> &mut Self {
        if matches!(
            self.plugins_state(),
            PluginsState::Cleaned | PluginsState::Finished
        ) {
            panic!(
                "Plugins cannot be added after App::cleanup() or App::finish() has been called."
            );
        }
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

    /// Edits a schedule, creating it first if it does not exist.
    pub fn edit_schedule(
        &mut self,
        label: impl ScheduleLabel,
        mut f: impl FnMut(&mut Schedule),
    ) -> &mut Self {
        let label = label.intern();
        let mut schedules = self.world.resource_mut::<Schedules>();
        if !schedules.contains(label) {
            schedules.insert(Schedule::new(label));
        }
        f(schedules.get_mut(label).unwrap());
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

// Used for doing hokey pokey in finish and cleanup
struct HokeyPokey;
impl Plugin for HokeyPokey {
    fn build(&self, _: &mut App) {}
}

type RunnerFn = Box<dyn FnOnce(App) -> AppExit>;

fn run_once(mut app: App) -> AppExit {
    while app.plugins_state() == PluginsState::Adding {
        core::hint::spin_loop();
    }
    app.finish();
    app.cleanup();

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

    /// Returns `true` for [`AppExit::Success`].
    #[must_use]
    pub const fn is_success(&self) -> bool {
        matches!(self, AppExit::Success)
    }

    /// Returns `true` for [`AppExit::Error`].
    #[must_use]
    pub const fn is_error(&self) -> bool {
        matches!(self, AppExit::Error(_))
    }

    /// Maps 0 to success and anything else to an error code.
    #[must_use]
    pub const fn from_code(code: u8) -> Self {
        match NonZero::<u8>::new(code) {
            Some(code) => Self::Error(code),
            None => Self::Success,
        }
    }
}

impl From<u8> for AppExit {
    fn from(value: u8) -> Self {
        Self::from_code(value)
    }
}
