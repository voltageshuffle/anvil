# Anvil

A `no_std`, data-oriented Rust engine core for Linux and Windows (x86-64-v3): a platform layer, a window (Wayland / X11 / Win32), Vulkan 1.3 bindings and generic render infrastructure, an ECS and app stack, and a sound core. It is a set of libraries, not a framework: speed first, one game shape, no generalisation beyond what a cut needs. Contributor rules are in [AGENTS.md](AGENTS.md).

## Crates
| Crate | What |
|---|---|
| `anvil-core` | Our own `core`: language items and the library the engine uses |
| `anvil-builtins` | Our own `compiler_builtins`: the library calls LLVM emits |
| `anvil-platform` | OS primitives, allocator, containers and hash collections, text formatting, fast float maths |
| `anvil-window` | Window and raw input on Wayland / X11 / Win32 |
| `anvil-vk` | Generated Vulkan 1.3 bindings |
| `anvil-vkgen` | Tool generating `anvil-vk` from `vk.xml` |
| `anvil-scene` | Assets, transforms, meshes, cameras, lights, visibility, maths, colour |
| `anvil-codec` | LZ4, Ogg and Vorbis decoders |
| `anvil-sound` | Output devices, decoding (WAV, Ogg Vorbis), mixer |
| `anvil-app` | App helpers, time, state, input, window shell |
| `anvil-gfx` | Vulkan device, buffers, textures, graphics and compute pipelines, indirect draws, shaders, quad UI |
| `anvil-shader-build` | Build-script library compiling Slang to a SPIR-V table |
| `anvil-ecs`, `anvil-ptr`, `anvil-tasks`, `anvil-utils`, `anvil-appcore` | Forked ECS stack |

## Features
None is on by default.
- `anvil-platform`: `error-text`, `log`
- `anvil-window`: `wayland`, `x11` (Unix needs at least one)
- `anvil-gfx`: `ui`, `gputime`, `labels`, `wayland`, `x11`; alternatives to the default algorithm: `frames3` (three frames in flight), `upload-rebar` (static buffers written straight into host-visible device-local memory), `packed-vertex` (56-byte mesh vertex: 10-bit normal and tangent, 8-bit skin weights), `sync-timeline` (frame completion through one timeline semaphore instead of a fence per frame slot), `skin-affine` (bone palettes as 3x4 affine matrices, 48 bytes per bone)
- `anvil-app`: `shell`, `wayland`, `x11`
- `anvil-sound`: `wav`, `vorbis`, `pipewire`, `alsa`, `wasapi`
- `anvil-ecs`: `debug`, `systime`; `anvil-utils`: `debug`

## Maths
Cross-platform determinism is not a goal (single-player use): `anvil_platform::math::Float` takes the fastest path on the x86-64-v3 baseline (`sqrtss`, `roundss`, FMA, branch-free `f32` kernels with a documented domain and error). Correctly rounded kernels are opt-in by name (`Precise`). Results differ from std's in the last digits, and a build without `-Ctarget-cpu=x86-64-v3` is slower, not different. The vectors, matrices and quaternions are the engine's own (`anvil_scene::math`); view-frustum culling is an AVX2 plane test. Error bounds are in the module docs.

## Build
```sh
cargo check --workspace --all-targets --all-features
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all-features
```
Plain `--workspace` without features fails because `anvil-window` needs `wayland` or `x11` on Unix. Shader builds need `slangc` 2026.18 or newer on `PATH` (or `$SLANGC`).

## Licence
Anvil is MIT licensed (see [LICENSE](LICENSE)).

The ECS stack (`anvil-ecs`, `anvil-ptr`, `anvil-tasks`, `anvil-utils`, `anvil-appcore`, and `anvil-platform`'s `cell`, `pod`, `tuples` and `hash::NoOpHash`) is a trimmed fork of [Bevy](https://bevyengine.org) 0.20.1, MIT OR Apache-2.0; each of those crates carries `LICENSE-MIT` and `LICENSE-APACHE` in its own directory (`crates/<name>/`).
