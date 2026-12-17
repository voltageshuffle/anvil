use crate::{App, Plugin};
use anvil_ecs::{
    schedule::{Schedule, ScheduleLabel},
    system::Local,
    world::World,
};
use anvil_platform::{vec, vec::Vec};

/// The schedule the app runs each update; it runs the [`MainScheduleOrder`] labels.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Main;
anvil_ecs::schedule_labels!(Main);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct PreStartup;
anvil_ecs::schedule_labels!(PreStartup);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Startup;
anvil_ecs::schedule_labels!(Startup);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct PostStartup;
anvil_ecs::schedule_labels!(PostStartup);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct First;
anvil_ecs::schedule_labels!(First);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct PreUpdate;
anvil_ecs::schedule_labels!(PreUpdate);

/// Once per frame, after [`PreUpdate`] and before [`Update`].
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct BeforeUpdate;
anvil_ecs::schedule_labels!(BeforeUpdate);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Update;
anvil_ecs::schedule_labels!(Update);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct PostUpdate;
anvil_ecs::schedule_labels!(PostUpdate);

#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Last;
anvil_ecs::schedule_labels!(Last);

/// The schedules [`Main`] runs, in order, as label ids. `startup_labels` run once, before the first `labels` pass.
pub struct MainScheduleOrder {
    /// The labels run each update.
    pub labels: Vec<u32>,
    /// The labels run once, on the first update.
    pub startup_labels: Vec<u32>,
}
anvil_ecs::resources!(MainScheduleOrder);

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
            .unwrap_or_else(|| panic!());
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
            .unwrap_or_else(|| panic!());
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
