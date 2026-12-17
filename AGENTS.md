# Anvil

A `no_std`, data-oriented Rust engine core: platform layer, window, Vulkan 1.3 bindings and render infrastructure, ECS and app stack, sound core. It is a library workspace for games; it names no particular game.

## Priorities
1. **Speed.** Between two designs that behave the same, take the faster; if equally fast, the simpler.
2. **Not generalised.** One game shape; seams only where a cut needs one. No traits, `dyn`, builders or config knobs "for later".

## Performance and data-oriented design
Speed is the tiebreaker for every design choice, ahead of safety, idiom, generality and API polish.
- **Data first.** Start from the data: what it is, how many, what reads it, in what order. Then write the loop. Flat `Vec` / arrays / slices, struct-of-arrays where passes touch a few fields, `u32` indices and handles instead of pointers, `Box`, `Rc`, `Arc`, `RefCell` or string-keyed maps. Split hot and cold fields; keep components small; a system walks dense storage linearly and does one job.
- **Specialise.** Dispatch on enums with tables or `match`, not vtables. A few small purpose-built loops beat one flexible slow one; duplicating a short hot loop is fine. Simplicity comes from small modules and the crate layering, not indirection.
- **Work once, early.** Resolve names and ids to indices, parse, sort and bake tables at load or on change, never per frame or per entity. No string keys, compares or formatting on a runtime path. Skip what can be skipped: change detection, dirty flags, `run_if`, early-outs, culling.
- **No allocation on hot paths.** Per-frame, per-entity, per-vertex and per-asset-load code does not allocate, clone, `collect` or `format!`. Borrow and slice; reuse buffers (`Local<Vec>` + `clear()`, scratch arenas, frame bump pools); `with_capacity` when the size is known.
- **Safety is not a goal.** `unsafe`, `get_unchecked`, `MaybeUninit`, raw pointers, POD byte casts and `*_unchecked` are fine wherever they remove a check, copy, init or branch. Do not add checks or defensive clamps for states that cannot occur: state the invariant in one line and `debug_assert!` it. Validate only where untrusted bytes enter (file parsing, once at load).
- **Layout and codegen.** Assume x86-64-v3: loops the compiler can vectorise (SoA, branchless selects), explicit SIMD (`anvil_scene::math`'s `Vec3A` / `Vec4` / `Mat4`) where a profile says it pays. Mind cache lines: `#[repr(C)]` and field order for hot structs, alignment for GPU-visible data. `#[inline]` on tiny hot functions, `#[cold]` on slow paths. Use `anvil_platform::collections`, never the default SipHash. Split work over disjoint data with parallel queries (`par_iter`), `TaskPool::par_chunks_mut` / `run_unit` or `anvil_platform::thread::scope`; systems run in order on one thread.
- **Measure, but do not pessimise.** Take the obvious win without a profile; justify anything non-obvious with a throwaway micro-benchmark on a scaled-down input.
- **Maths: determinism is not a goal.** Cross-platform determinism is not a goal (single-player use), so results need not match across platforms or std. `anvil_platform::math::Float` uses hardware instructions (`sqrtss`, `roundss`, FMA). Its default `f32` transcendentals (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `exp2`, `ln`, `log2`, `powf`, `hypot`) are the fastest kernels: native-`f32`, branch-free (a slice loop runs 8 AVX2 lanes), with a documented domain and measured error (about 1e-7 to 5e-7), unspecified outside the domain. Accuracy is opt-in by name, never by a run-time switch: `Precise`'s `*_precise` are the 0.5-ulp kernels that handle NaN/inf/huge/negative arguments like std. The `f64` transcendentals are in-house FMA kernels (at most 0.54 ulp, `math/double.rs`). The vectors, matrices and quaternions are the engine's own (`anvil_scene::math`: SSE / FMA `Vec3A`, `Vec4`, `Quat`, `Mat4`, `Affine3A`; no maths crate); their rotation constructors and the camera use the fast `sin_cos` / `tan`. Frustum culling is an AVX2 structure-of-arrays plane test (`ViewFrustum::intersects_obb` / `intersects_sphere`). Opaque `core::arch` intrinsics that LLVM cannot fold (`_mm*_min_ps` / `max_ps`) go through `anvil_platform::simd`'s transparent forms. A new fast path states its domain and accuracy in its doc comment.
- **Clippy and style yield to speed.** `#[allow(...)]` a lint that pushes a hot path onto slower code, with a one-line reason.

## Rules
- **Layering:** `anvil-platform` -> {`anvil-window`, `anvil-vk`, `anvil-sound`, `anvil-codec`}; `anvil-sound` also uses `anvil-codec`. The ECS stack (`anvil-ptr`, `anvil-utils`, `anvil-base`, `anvil-tasks`, `anvil-ecs`, `anvil-appcore`) sits on `anvil-platform`; `anvil-scene` uses the ECS stack and `anvil-platform`. `anvil-app` uses the ECS stack, `anvil-platform`, `anvil-window` and `anvil-scene`. `anvil-gfx` uses `anvil-platform`, `anvil-window`, `anvil-vk`, `anvil-scene`, `anvil-app` and `anvil-codec` (LZ4). `anvil-shader-build` (build-dependency) and `anvil-vkgen` (generator) use only `anvil-platform`. No cycles; a lower crate never names a higher one.
- **No std, no alloc, no proc macros.** Every crate, generator, build script and test is `#![no_std]` without `alloc` (containers come from `anvil-platform`), and no feature may link std. Binaries and build scripts are `no_main` on `anvil_platform::entry!`; tests run on `anvil_platform::test` (`#[test_case]`, boilerplate in its module doc), never `extern crate std` (it breaks the link); libraries set `[lib] doctest = false`. Code generation is `macro_rules!` only: a proc macro must link the compiler's std. OS access (files, paths, env, processes, time, threads, allocator, printing) goes through `anvil-platform`, scalar float maths through `anvil_platform::math::Float`.
- **Baseline CPU and panics.** Baseline is x86-64-v3 (AVX2, FMA, BMI1/2). The *game* decides the panic strategy; games typically build with `panic = immediate-abort` (no message, no unwinding), so the engine must not rely on panic messages or `catch_unwind`.
- **The ECS stack is ours.** `anvil-ecs`, `anvil-ptr`, `anvil-tasks`, `anvil-base`, `anvil-utils` and `anvil-appcore` are a trimmed fork of upstream Bevy 0.20.1 (Bevy is not a dependency; attribution is in each crate's LICENSE files). They keep only what the engine uses, are `no_std` without alloc, no reflection or serialization, and change freely. Deliberate divergences carry an `ANVIL-PATCH:` comment. `ParamSet<'w, 's, T: SystemParam + 'static>` has that bound on purpose: rustc has a compatibility hack for a crate named `bevy_ecs` that made the bound implied; under another crate name it must be written. Never add Bevy or another third-party ECS crate.
- **ECS macros** (`anvil_ecs::{components, resources, messages, system_sets, schedule_labels, relationship, system_param}`, module doc in `anvil-ecs/src/macros.rs`) replace derives. Every `Component` item has a default, so a component with hooks, required components or the summary tick writes `impl Component` naming only those.
- **Labels are `u32` ids.** `system_sets!` / `schedule_labels!` take unit structs and fieldless enums (type and variant index give the id, assigned on first use); a label carrying data implements `schedule_id` / `set_id` by hand through `anvil_ecs::label::register_schedule` / `register_set` (see `OnEnter<S>`). `Schedules` is a `Vec` indexed by label id; systems, run conditions and observers are fn-pointer records over a byte arena (`anvil_ecs::system`, `erased`); resources are dense slots (`anvil_ecs::storage::Resources`), not entities.
- **Engine features:** formats, backends and subsystems are cargo features, none on by default, so a game pays only for what it lists: `anvil-platform` (`error-text`, `log`), `anvil-sound` (`wav`, `vorbis`, `pipewire`, `alsa`, `wasapi`), `anvil-gfx` (`ui`, `gputime`, `wayland`, `x11`, `frames3`, `upload-rebar`, `sync-timeline`, `packed-vertex`, `skin-affine`), `anvil-app` (`shell`, `wayland`, `x11`), `anvil-window` (`wayland`, `x11`), `anvil-ecs` (`debug`, `systime`), `anvil-utils` (`debug`). A new optional capability gets a feature and compiles out without it.
- **Text.** No `core::fmt` anywhere (no `Display`, `Debug`, `{:?}`, `format_args!`, `write!`, `assert_eq!`; `clippy.toml` bans them): text goes through `anvil_platform::fmt` (`Fmt` into a `Sink`; `format!`/`fmt!`/log/`err!` macros take pieces; text that is only read is `&text!(..)`, a stack `StrBuf`). Enums print through `name()`. Panic and assert messages are never printed (immediate-abort): write none.
- **No machine-specific paths in tracked files.**
- **No new tests by default.** Verify with a throwaway check; add a test only when asked.

## Layout
| Crate | What |
|---|---|
| `anvil-platform` | OS primitives (time, threads, sync, dylib, fs, env, heap, fast float maths) and hash collections; the base of everything |
| `anvil-window` | One window on Wayland / X11 / Win32 and its raw input events; libraries opened at run time |
| `anvil-vk` | Vulkan 1.3 bindings (generated, dependency-free, function-pointer tables) |
| `anvil-vkgen` | Tool generating `anvil-vk`'s `generated.rs` from `vk.xml` |
| `anvil-scene` | Scene data: assets, transforms, meshes, images, cameras, lights, skins, visibility; maths and colour |
| `anvil-codec` | Codecs: LZ4 block format, Ogg demuxer, Vorbis I decoder |
| `anvil-sound` | Sound core without ECS: output devices, voice ring, WAV / Vorbis decoding (via `anvil-codec`), mixer |
| `anvil-app` | App helpers (`EntityPut`, `InitDefault`), time, state, frame count, input, window handles, window shell |
| `anvil-gfx` | Generic Vulkan render infrastructure: device, buffers, textures, meshes, graphics and compute pipelines, indirect draws, views, shaders, quad UI |
| `anvil-shader-build` | Build-script library: Slang -> LZ4 SPIR-V table with layout checks |
| `anvil-ecs`, `anvil-ptr`, `anvil-tasks`, `anvil-base`, `anvil-utils`, `anvil-appcore` | Forked ECS stack (entities, systems, schedules, macros, pointers, task pools, platform shims, utilities, `App` and plugins) |

## Regenerating `anvil-vk`
`cargo run -p anvil-vkgen -- <vk.xml> crates/anvil-vk/subset.txt > crates/anvil-vk/src/generated.rs`, then `rustfmt --edition 2024 crates/anvil-vk/src/generated.rs`. `vk.xml` is Khronos' registry (any 1.4.x tag of Vulkan-Docs), never tracked; `subset.txt` targets Vulkan `version 1.3` and lists the commands and extensions generated. To use another command, add it to `subset.txt` and regenerate.

## Shaders
Shaders are Slang compiled at build time by `anvil-shader-build` (see its crate docs: `slangc` 2026.18+ via `$SLANGC` or `PATH`); an entry module may hold vertex, fragment and compute entry points. `anvil-gfx` compiles its own `ui` shader and publishes its library directory.

## Using it from a game
- Check the repository out inside the game workspace (a git submodule is the intended way) and declare the crates once as path workspace dependencies with `default-features = false`, listing the features needed: `anvil-gfx = { path = "engine/crates/anvil-gfx", default-features = false, features = ["ui", "wayland"] }`. Exclude the checkout from the game workspace (`exclude = ["engine"]`): it is its own workspace. Cargo cannot fetch git dependencies from a sha256 repository, so a plain git dependency does not work for this repository.
- The ECS macros (`anvil_ecs::{components, resources, messages, ...}`) emit `::anvil_ecs` paths, so a crate using them depends on `anvil-ecs` directly (`anvil-appcore` for `App` and plugins).
- `anvil-shader-build` is a `[build-dependencies]` entry. `anvil-gfx` declares cargo `links` and publishes its Slang library directory as `DEP_ANVIL_GFX_SHADERS` to its direct dependents' build scripts.
- The engine is edited in place in the game checkout (`engine/` is a normal git repository): commit and push the engine first, then commit the game with the new submodule pointer.

## Checks
- `cargo check --workspace --all-targets --all-features`
- `cargo clippy --workspace --all-targets --all-features` stays clean.
- `cargo test --workspace --all-features`
- `anvil-window` needs `wayland` or `x11` on Unix by design, so plain `--workspace` without features fails.
