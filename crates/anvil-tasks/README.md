# anvil-tasks

The engine's threads: a fork-join pool of unit jobs (`ComputeTaskPool`) and background jobs (`Job`: a closure on a
worker thread, its result polled from a system). No futures. Forked from `bevy_tasks` 0.20.1 (MIT OR Apache-2.0).
