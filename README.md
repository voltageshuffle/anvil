# Anvil

A `no_std`, data-oriented Rust engine core for Linux and Windows (x86-64-v3): a platform layer, a window (Wayland / X11 / Win32), Vulkan 1.3 bindings and generic render infrastructure, an ECS and app stack, and a sound core. It is a set of libraries, not a framework: speed first, one game shape, no generalisation beyond what a cut needs. Contributor rules are in [AGENTS.md](AGENTS.md).

## Crates
| Crate | What |
|---|---|
| `anvil-platform` | OS primitives, hash collections, libm maths |
| `anvil-window` | Window and raw input on Wayland / X11 / Win32 |
| `anvil-vk` | Generated Vulkan 1.3 bindings |
| `anvil-vkgen` | Tool generating `anvil-vk` from `vk.xml` |
| `anvil-scene` | Assets, transforms, meshes, cameras, lights, visibility, maths, colour |
| `anvil-sound` | Output devices, decoding (WAV, Ogg Vorbis), mixer |
| `anvil-app` | App helpers, time, state, input, window shell |
| `anvil-gfx` | Vulkan device, buffers, textures, pipelines, shaders, quad UI |
| `anvil-shader-build` | Build-script library compiling Slang to a SPIR-V table |
| `anvil-ecs`, `anvil-ecs-macros`, `anvil-ecs-macro-logic`, `anvil-macro-utils`, `anvil-ptr`, `anvil-tasks`, `anvil-base`, `anvil-utils`, `anvil-appcore` | Forked ECS stack |

## Features
None is on by default.
- `anvil-window`: `wayland`, `x11` (Unix needs at least one)
- `anvil-gfx`: `ui`, `gputime`, `wayland`, `x11`
- `anvil-app`: `shell`, `logger`, `wayland`, `x11`
- `anvil-sound`: `wav`, `vorbis`, `pipewire`, `alsa`, `wasapi`
- `anvil-base`: `bytemuck`; `anvil-ecs`, `anvil-utils`: `debug`

## Build
```sh
cargo check --workspace --all-targets --all-features
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all-features
```
Plain `--workspace` without features fails because `anvil-window` needs `wayland` or `x11` on Unix. Shader builds need `slangc` 2026.18 or newer on `PATH` (or `$SLANGC`).

## Licence
Anvil is MIT licensed (see [LICENSE](LICENSE)).

The ECS stack (`anvil-ecs`, `anvil-ecs-macros`, `anvil-ecs-macro-logic`, `anvil-macro-utils`, `anvil-ptr`, `anvil-tasks`, `anvil-base`, `anvil-utils`, `anvil-appcore`) is a trimmed fork of [Bevy](https://bevyengine.org) 0.20.1, MIT OR Apache-2.0; each of those crates carries `LICENSE-MIT` and `LICENSE-APACHE` in its own directory (`crates/<name>/`). `vendor/lewton` is a patched copy of [lewton](https://github.com/RustAudio/lewton), MIT OR Apache-2.0; its licence is `vendor/lewton/LICENSE`.
