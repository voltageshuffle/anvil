use fixedbitset::FixedBitSet;

use crate::{schedule::SystemSchedule, system::Entry, world::World};

/// Runs a schedule's systems in order on the calling thread. Systems parallelise their own work (parallel queries,
/// task-pool scopes): scheduling many small systems onto the pool costs more main-thread time than it saves.
/// ANVIL-PATCH: the only executor.
pub struct Executor {
    evaluated_sets: FixedBitSet,
    completed_systems: FixedBitSet,
    unapplied_systems: FixedBitSet,
    #[cfg(feature = "systime")]
    pub(crate) times: crate::schedule::systime::SysTimes,
}

impl Default for Executor {
    fn default() -> Self {
        Self::new()
    }
}

impl Executor {
    pub const fn new() -> Self {
        Self {
            evaluated_sets: FixedBitSet::new(),
            completed_systems: FixedBitSet::new(),
            unapplied_systems: FixedBitSet::new(),
            #[cfg(feature = "systime")]
            times: crate::schedule::systime::SysTimes::new(),
        }
    }

    pub(crate) fn init(&mut self, schedule: &SystemSchedule) {
        let sys_count = schedule.system_ids.len();
        let set_count = schedule.set_ids.len();
        self.evaluated_sets = FixedBitSet::with_capacity(set_count);
        self.completed_systems = FixedBitSet::with_capacity(sys_count);
        self.unapplied_systems = FixedBitSet::with_capacity(sys_count);
        #[cfg(feature = "systime")]
        self.times.init(sys_count);
    }

    /// `arena` is the start of the state arena the schedule's entries address.
    pub(crate) fn run(&mut self, schedule: &SystemSchedule, arena: *mut u8, world: &mut World) {
        #[cfg(feature = "systime")]
        // One clock read per system: each end stamp starts the next system's time, so a system's time covers its
        // set and own run conditions too (skipped or not).
        let mut stamp =
            crate::schedule::systime::enabled().then(anvil_platform::time::Instant::now);
        for system_index in 0..schedule.systems.len() {
            let mut should_run = !self.completed_systems.contains(system_index);
            let sets = schedule.system_set_offsets[system_index] as usize
                ..schedule.system_set_offsets[system_index + 1] as usize;
            for &set_idx in &schedule.system_set_ids[sets] {
                let set_idx = set_idx as usize;
                if self.evaluated_sets.contains(set_idx) {
                    continue;
                }

                let set_conditions_met = evaluate_and_fold_conditions(
                    &schedule.condition_entries[schedule.set_conditions[set_idx].clone()],
                    arena,
                    world,
                );

                if !set_conditions_met {
                    let words = schedule.systems_in_sets_words;
                    let members =
                        &schedule.systems_in_sets_with_conditions[set_idx * words..][..words];
                    for (done, &member) in self
                        .completed_systems
                        .as_mut_slice()
                        .iter_mut()
                        .zip(members)
                    {
                        *done |= member;
                    }
                }

                should_run &= set_conditions_met;
                self.evaluated_sets.insert(set_idx);
            }

            let system_conditions_met = evaluate_and_fold_conditions(
                &schedule.condition_entries[schedule.system_conditions[system_index].clone()],
                arena,
                world,
            );

            should_run &= system_conditions_met;

            self.completed_systems.insert(system_index);

            let sync = should_run && schedule.sync_points.contains(system_index);
            if sync {
                self.apply_deferred(schedule, arena, world);
            } else if should_run {
                let system = schedule.systems[system_index];
                // SAFETY: the entry's state lives at `system.state` in `arena`, and nothing else touches it.
                unsafe { (system.run)(arena.add(system.state as usize), world) };
                if schedule.deferred.contains(system_index) {
                    self.unapplied_systems.insert(system_index);
                }
            }

            #[cfg(feature = "systime")]
            if let Some(stamp) = &mut stamp {
                let now = anvil_platform::time::Instant::now();
                let ns = now.as_nanos() - stamp.as_nanos();
                *stamp = now;
                if sync {
                    self.times.deferred_ns += ns;
                } else {
                    self.times.ns[system_index] += ns;
                }
            }
        }

        self.apply_deferred(schedule, arena, world);
        #[cfg(feature = "systime")]
        if let Some(stamp) = stamp {
            self.times.deferred_ns +=
                anvil_platform::time::Instant::now().as_nanos() - stamp.as_nanos();
            self.times.finish(schedule, arena);
        }
        self.evaluated_sets.clear();
        self.completed_systems.clear();
    }

    fn apply_deferred(&mut self, schedule: &SystemSchedule, arena: *mut u8, world: &mut World) {
        for system_index in self.unapplied_systems.ones() {
            let system = schedule.systems[system_index];
            // SAFETY: as in `run`.
            unsafe { (system.cold.apply)(arena.add(system.state as usize), world) };
        }

        self.unapplied_systems.clear();
    }
}

fn evaluate_and_fold_conditions(conditions: &[Entry], arena: *mut u8, world: &mut World) -> bool {
    #[expect(
        clippy::unnecessary_fold,
        reason = "Short-circuiting here would prevent conditions from mutating their own state as needed."
    )]
    conditions
        .iter()
        // SAFETY: the entry's state lives at `state` in `arena`, and nothing else touches it.
        .map(|condition| unsafe { (condition.run)(arena.add(condition.state as usize), world) })
        .fold(true, |acc, res| acc && res)
}
