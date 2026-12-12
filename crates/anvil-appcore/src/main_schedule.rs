use crate::{App, Plugin};
use alloc::{vec, vec::Vec};
use anvil_ecs::{
    label::schedule_name,
    resource::Resource,
    schedule::{Schedule, ScheduleLabel},
    system::Local,
    world::World,
};

/// The schedule the app runs each update; it runs the [`MainScheduleOrder`] labels.
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Main;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct PreStartup;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Startup;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct PostStartup;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct First;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct PreUpdate;

/// Once per frame, after [`PreUpdate`] and before [`Update`].
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct BeforeUpdate;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Update;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct PostUpdate;

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Last;

/// The schedules [`Main`] runs, in order, as label ids. `startup_labels` run once, before the first `labels` pass.
#[derive(Resource, Debug)]
pub struct MainScheduleOrder {
    /// The labels run each update.
    pub labels: Vec<u32>,
    /// The labels run once, on the first update.
    pub startup_labels: Vec<u32>,
}

impl Default for MainScheduleOrder {
    fn default() -> Self {
        Self {
            labels: vec![
                First.schedule_id(),
                PreUpdate.schedule_id(),
                BeforeUpdate.schedule_id(),
                Update.schedule_id(),
                PostUpdate.schedule_id(),
                Last.schedule_id(),
            ],
            startup_labels: vec![
                PreStartup.schedule_id(),
                Startup.schedule_id(),
                PostStartup.schedule_id(),
            ],
        }
    }
}

impl MainScheduleOrder {
    /// Adds `schedule` after `after` in the per-update order.
    pub fn insert_after(&mut self, after: impl ScheduleLabel, schedule: impl ScheduleLabel) {
        let after = after.schedule_id();
        let index = self
            .labels
            .iter()
            .position(|&current| current == after)
            .unwrap_or_else(|| panic!("Expected {} to exist", schedule_name(after)));
        self.labels.insert(index + 1, schedule.schedule_id());
    }

    /// Adds `schedule` before `before` in the startup order.
    pub fn insert_startup_before(
        &mut self,
        before: impl ScheduleLabel,
        schedule: impl ScheduleLabel,
    ) {
        let before = before.schedule_id();
        let index = self
            .startup_labels
            .iter()
            .position(|&current| current == before)
            .unwrap_or_else(|| panic!("Expected {} to exist", schedule_name(before)));
        self.startup_labels.insert(index, schedule.schedule_id());
    }
}

impl Main {
    /// Runs the startup labels once, then the per-update labels. The order is read per step, not held: a system
    /// may extend it while it runs.
    pub fn run_main(world: &mut World, mut run_at_least_once: Local<bool>) {
        if !*run_at_least_once {
            let mut i = 0;
            while let Some(&label) = world.resource::<MainScheduleOrder>().startup_labels.get(i) {
                let _ = world.try_run_schedule_id(label);
                i += 1;
            }
            *run_at_least_once = true;
        }

        let mut i = 0;
        while let Some(&label) = world.resource::<MainScheduleOrder>().labels.get(i) {
            let _ = world.try_run_schedule_id(label);
            i += 1;
        }
    }
}

/// Initializes the [`Main`] schedule, sub schedules, and resources for a given [`App`].
pub struct MainSchedulePlugin;

impl Plugin for MainSchedulePlugin {
    fn build(&self, app: &mut App) {
        let main_schedule = Schedule::new(Main);
        // ANVIL-PATCH: Keep the frame boundary without installing a fixed-timestep runner.
        let before_update = Schedule::new(BeforeUpdate);

        app.add_schedule(main_schedule)
            .add_schedule(before_update)
            .init_resource::<MainScheduleOrder>()
            .add_systems(Main, Main::run_main);
    }
}
