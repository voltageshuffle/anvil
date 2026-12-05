# anvil-tasks

A scoped fork-join task pool for the engine (`ComputeTaskPool`), built on a
no-std port of `async-executor`, and background jobs (`Job`: a closure on a worker thread, its result
polled from a system; no futures). Forked from `bevy_tasks` 0.20.1 (MIT OR Apache-2.0).
