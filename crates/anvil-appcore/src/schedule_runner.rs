use crate::{
    PluginsState,
    app::{App, AppExit},
    plugin::Plugin,
};
use anvil_base::time::Instant;
use core::time::Duration;

/// How [`ScheduleRunnerPlugin`] runs an [`App`]'s schedule.
#[derive(Copy, Clone, Debug)]
pub enum RunMode {
    /// Run repeatedly, waiting at least `wait` between updates.
    Loop {
        /// The minimum [`Duration`] between updates; [`None`] does not wait.
        wait: Option<Duration>,
    },
    /// Run once.
    Once,
}

impl Default for RunMode {
    fn default() -> Self {
        RunMode::Loop { wait: None }
    }
}

/// Runs the [`App`]'s schedule once or in a loop, without a window.
#[derive(Default)]
pub struct ScheduleRunnerPlugin {
    /// How the schedule is run.
    pub run_mode: RunMode,
}

impl Plugin for ScheduleRunnerPlugin {
    fn build(&self, app: &mut App) {
        let run_mode = self.run_mode;
        app.set_runner(move |mut app: App| {
            if app.plugins_state() != PluginsState::Cleaned {
                while app.plugins_state() == PluginsState::Adding {
                    core::hint::spin_loop();
                }
                app.finish();
                app.cleanup();
            }

            match run_mode {
                RunMode::Once => {
                    app.update();
                    app.should_exit().unwrap_or(AppExit::Success)
                }
                RunMode::Loop { wait } => loop {
                    let start_time = Instant::now();

                    app.update();

                    if let Some(exit) = app.should_exit() {
                        return exit;
                    }

                    if let Some(wait) = wait {
                        let exe_time = Instant::now() - start_time;
                        if exe_time < wait {
                            anvil_base::thread::sleep(wait - exe_time);
                        }
                    }
                },
            }
        });
    }
}
