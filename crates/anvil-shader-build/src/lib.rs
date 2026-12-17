//! Build-script code that compiles Slang shaders to SPIR-V at build time: `no_std` on `anvil-platform`, a
//! build-dependency only, never linked into the game.
//!
//! A crate's `build.rs` calls [`build`] with its shader directory and its [`Entry`] list. Shaders are Slang
//! (`*.slang`), compiled by `slangc` (`$SLANGC`, else `slangc` on `PATH`; version 2026.18 or newer) once per entry
//! module and flag combination the renderer can ask for, into one SPIR-V 1.6 module per variant that holds all of
//! the module's entry points: vertex, fragment and compute (`[shader("compute")]` with `[numthreads]`; the
//! workgroup size is part of the module) alike. Flags are `-D<FLAG>=0|1`; library modules are only imported.
//! Build-wide `defines` (`-D<NAME>=1` on every variant) carry the crate's compile-time algorithm choices, usually
//! from its Cargo features, so a choice costs no variant and no run-time branch. The code carries no bounds clamps:
//! the host guarantees its indices, and shaders clamp only indices that come from file data. slangc runs on as many
//! threads as Cargo's job count (`NUM_JOBS`).
//!
//! Identical modules are stored once, LZ4-compressed on all worker threads (`lz4`: an optimal-parse block encoder,
//! decoded at run time by `anvil_codec::lz4`); release-profile builds drop the SPIR-V debug names first.
//! `$OUT_DIR/shaders.lz4` holds the compressed modules and `$OUT_DIR/shaders.rs` the `(module, flags)` table of
//! entry points (a static `BLOB` plus one `Shader` row per variant) that the including crate's shader module looks
//! up at run time. A shader error therefore fails the build, and the game ships no shader compiler.
//!
//! slangc also writes each module's reflection (`-reflection-json`). `$OUT_DIR/shader_layouts.rs` asserts at compile
//! time that every struct listed in `layouts` has the same size and field offsets on both sides, and that no push
//! struct exceeds the 128-byte push-constant range.

#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

use anvil_platform::collections::SortedMap;
use anvil_platform::process::Command;
use anvil_platform::slice::SliceExt;
use anvil_platform::string::{String, ToString as _};
use anvil_platform::sync::Mutex;
use anvil_platform::vec::Vec;
use anvil_platform::{env, fs, path, println, thread};
use anvil_platform::{fmt, fmtln, format, vec};
use core::sync::atomic::{AtomicUsize, Ordering};

/// Reports a build failure (the pieces go to stderr, where cargo shows them) and aborts.
macro_rules! die {
    ($($piece:expr),+ $(,)?) => {{
        anvil_platform::eprintln!($($piece),+);
        panic!()
    }};
}

mod json;
mod lz4;

use json::Value;

/// A shader module the renderer builds pipelines from: its name, the boolean flags its `#if`s read,
/// and combinations of them that can never be requested (skipped to keep the binary small).
pub struct Entry {
    pub name: &'static str,
    pub flags: &'static [&'static str],
    pub impossible: fn(&[bool]) -> bool,
}

pub const fn entry(name: &'static str, flags: &'static [&'static str]) -> Entry {
    Entry {
        name,
        flags,
        impossible: |_| false,
    }
}

const MIN_SLANG: (u32, u32) = (2026, 18);

const PUSH_BYTES: u64 = 128;

fn find_slangc() -> String {
    println!("cargo:rerun-if-env-changed=SLANGC");
    let slangc = env::var(c"SLANGC").unwrap_or_else(|| "slangc".to_string());
    let found = Command::new(&slangc)
        .arg("-v")
        .output()
        .ok()
        .and_then(|out| {
            // `v2026.18.2` (2026.23 prints `2026.23.1`) goes to stderr or stdout depending on the build.
            let text = String::from_utf8_lossy(&out.stdout).into_owned()
                + &String::from_utf8_lossy(&out.stderr);
            let v = text
                .split_whitespace()
                .map(|w| w.strip_prefix('v').unwrap_or(w))
                .find(|w| w.starts_with(|c: char| c.is_ascii_digit()))?
                .to_string();
            let mut parts = v.split('.').map(|p| p.parse::<u32>().ok());
            let (major, minor) = (parts.next()??, parts.next()??);
            Some((v, (major, minor)))
        });
    match found {
        Some((_, version)) if version >= MIN_SLANG => slangc,
        found => die!(
            "slangc >= 2026.18 is required to build the shaders (found: ",
            found.as_ref().map_or("none", |(v, _)| v.as_str()),
            "). Install Slang (https://github.com/shader-slang/slang/releases) and put slangc on PATH or set SLANGC."
        ),
    }
}

struct Job<'a> {
    entry: &'a Entry,
    on: Vec<bool>,
    key: String,
}

struct Built {
    words: Vec<u32>,
    entries: Vec<String>,
    reflection: json::Doc,
}

fn run_job(
    slangc: &str,
    dir: &str,
    include_dirs: &[String],
    defines: &[&str],
    spv_dir: &str,
    job: &Job,
) -> Built {
    let stem = format!(job.entry.name, "__", job.key);
    let spv = format!(spv_dir, "/", stem, ".spv");
    let json = format!(spv_dir, "/", stem, ".json");
    let mut args: Vec<String> = vec![
        format!(dir, "/", job.entry.name, ".slang"),
        "-I".into(),
        dir.into(),
    ];
    for d in include_dirs {
        args.push("-I".into());
        args.push(d.clone());
    }
    args.extend(
        [
            "-target",
            "spirv",
            "-profile",
            "spirv_1_6",
            "-fvk-use-entrypoint-name",
            "-fvk-use-scalar-layout",
            "-matrix-layout-column-major",
            "-O3",
            "-g0",
            "-warnings-disable",
            "41012",
            "-warnings-as-errors",
            "all",
        ]
        .map(String::from),
    );
    for (flag, on) in job.entry.flags.iter().zip(&job.on) {
        args.push(format!("-D", flag, "=", u8::from(*on)));
    }
    for name in defines {
        args.push(format!("-D", name, "=1"));
    }
    args.extend([
        "-o".into(),
        spv.clone(),
        "-reflection-json".into(),
        json.clone(),
    ]);
    let out = Command::new(slangc)
        .args(&args)
        .output()
        .unwrap_or_else(|e| die!("cannot run slangc: ", e));
    if !out.status.success() {
        die!(
            "shader `",
            job.entry.name,
            "` (flags [",
            job.key,
            "]) failed to compile:\n",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let bytes = fs::read(&spv).unwrap_or_else(|e| die!(spv, ": ", e));
    assert!(bytes.len() % 4 == 0);
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    // Release builds drop the debug names (`OpName` / `OpMemberName` / `OpSource`); dev builds keep them for validation messages.
    let words = if env::var(c"PROFILE").as_deref() == Some("release") {
        strip_debug(&words)
    } else {
        words
    };
    let text = fs::read_to_string(&json).unwrap_or_else(|e| die!(json, ": ", e));
    let reflection = json::parse(text);
    let entries = reflection
        .root()
        .get("entryPoints")
        .items()
        .filter_map(|e| e.get("name").as_str().map(str::to_string))
        .collect();
    Built {
        words,
        entries,
        reflection,
    }
}

#[derive(PartialEq, Clone)]
struct Layout {
    size: u64,
    fields: Vec<(String, u64)>,
}

/// The uniform size of a struct or constant buffer type, from its `sizes`.
fn uniform_size(ty: Value<'_>) -> Option<u64> {
    ty.get("sizes")
        .items()
        .find(|e| e.get("kind").as_str() == Some("uniform"))
        .and_then(|e| e.get("value").as_u64())
}

fn collect_structs(v: Value<'_>, out: &mut Vec<(String, Layout)>) {
    if v.is_object()
        && v.get("kind").as_str() == Some("struct")
        && let Some(name) = v.get("name").as_str()
        && let Some(size) = uniform_size(v)
    {
        let fields = v
            .get("fields")
            .items()
            .filter_map(|f| {
                Some((
                    f.get("name").as_str()?.to_string(),
                    f.get("binding").get("offset").as_u64()?,
                ))
            })
            .collect();
        out.push((name.to_string(), Layout { size, fields }));
    }
    for child in v.children() {
        collect_structs(child, out);
    }
}

fn push_sizes(reflection: Value<'_>) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    for p in reflection.get("parameters").items() {
        if p.get("binding").get("kind").as_str() != Some("pushConstantBuffer") {
            continue;
        }
        let ty = p.get("type").get("elementType");
        if let (Some(name), Some(size)) = (ty.get("name").as_str(), uniform_size(ty)) {
            out.push((name.to_string(), size));
        }
    }
    out
}

/// Writes `shader_layouts.rs`: the size and offset assertions of `layouts`, after checking the push structs
/// fit and that no struct differs between modules.
fn write_layouts(built: &[(String, &Built)], layouts: &[(&str, &str)], out: &str) {
    let mut found: SortedMap<String, (String, Layout)> = SortedMap::new();
    for (module, b) in built {
        for (name, size) in push_sizes(b.reflection.root()) {
            if size > PUSH_BYTES {
                die!(
                    "push struct `",
                    name,
                    "` is ",
                    size,
                    " bytes, over the ",
                    PUSH_BYTES,
                    " byte limit"
                );
            }
        }
        let mut structs = Vec::new();
        collect_structs(b.reflection.root(), &mut structs);
        for (name, layout) in structs {
            if !layouts.iter().any(|(n, _)| *n == name) {
                continue;
            }
            match found.get(&name) {
                Some((first, l)) if *l != layout => {
                    die!(
                        "struct `",
                        name,
                        "` differs between the shader modules `",
                        first,
                        "` and `",
                        module,
                        "`"
                    )
                }
                Some(_) => {}
                None => {
                    found.insert(name, (module.clone(), layout));
                }
            }
        }
    }
    let mut text = String::new();
    for (name, path) in layouts {
        let Some((_, layout)) = found.get(*name) else {
            die!(
                "struct `",
                name,
                "` in LAYOUTS appears in no shader reflection"
            );
        };
        fmtln!(
            text,
            "const _: () = assert!(core::mem::size_of::<",
            path,
            ">() == ",
            layout.size,
            ");"
        );
        for (field, offset) in &layout.fields {
            if field.starts_with('_') {
                continue;
            }
            fmtln!(
                text,
                "const _: () = assert!(core::mem::offset_of!(",
                path,
                ", ",
                field,
                ") == ",
                offset,
                ");"
            );
        }
    }
    fs::write(&format!(out, "/shader_layouts.rs"), text.as_bytes())
        .ok()
        .expect("write shader layouts");
}

/// Compiles every variant of `entries` from the Slang modules in `shader_dir` (plus the `include_dirs` the modules
/// import from) and writes `shaders.lz4`, `shaders.rs` and `shader_layouts.rs` into `$OUT_DIR`. `layouts` maps the
/// shader-visible structs to their Rust mirrors, `(Slang struct name, Rust path)`: each must appear in some
/// module's reflection, and its size and field offsets must match (the assertions live where `shader_layouts.rs`
/// is included, so the Rust fields need that module's visibility at least). `defines` are set to 1 in every variant.
pub fn build(
    shader_dir: &str,
    include_dirs: &[String],
    entries: &[Entry],
    layouts: &[(&str, &str)],
    defines: &[&str],
) {
    println!("cargo:rerun-if-changed=", shader_dir);
    for dir in include_dirs {
        println!("cargo:rerun-if-changed=", dir);
    }
    let out = env::var(c"OUT_DIR").expect("out dir");

    let mut jobs: Vec<Job> = Vec::new();
    for entry in entries {
        for bits in 0..(1u32 << entry.flags.len()) {
            let on: Vec<bool> = (0..entry.flags.len()).map(|i| bits >> i & 1 == 1).collect();
            if (entry.impossible)(&on) {
                continue;
            }
            // The key is the sorted names of the flags that are on, joined by `+`.
            let mut names: Vec<&str> = entry
                .flags
                .iter()
                .zip(&on)
                .filter_map(|(flag, on)| on.then_some(*flag))
                .collect();
            names.sort_unstable();
            jobs.push(Job {
                entry,
                on,
                key: names.join("+"),
            });
        }
    }

    let slangc = find_slangc();
    let spv_dir = path::join(&out, "spv");
    fs::create_dir_all(&spv_dir).ok().expect("create spv dir");
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Built>>> = Mutex::new((0..jobs.len()).map(|_| None).collect());
    // Cargo's `-j` reaches build scripts as `NUM_JOBS`.
    let workers = env::var(c"NUM_JOBS")
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or_else(thread::available_parallelism)
        .clamp(1, jobs.len().max(1));
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn("shader", || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let built = run_job(&slangc, shader_dir, include_dirs, defines, &spv_dir, job);
                    results.lock()[i] = Some(built);
                }
            });
        }
    });
    let built: Vec<Built> = results
        .into_inner()
        .into_iter()
        .map(|b| b.expect("every job ran"))
        .collect();
    let reflections: Vec<(String, &Built)> = jobs
        .iter()
        .zip(&built)
        .map(|(job, b)| (job.entry.name.to_string(), b))
        .collect();
    write_layouts(&reflections, layouts, &out);

    // The table. Every distinct module is stored once, LZ4-compressed, as `(start, end)` byte offsets into `blob`.
    let mut modules: Vec<&[u32]> = Vec::new();
    let mut module_of: SortedMap<&[u32], usize> = SortedMap::new();
    let used: Vec<usize> = built
        .iter()
        .map(|b| {
            *module_of.entry(&b.words).or_insert_with(|| {
                modules.push(&b.words);
                modules.len() - 1
            })
        })
        .collect();
    let mut blob: Vec<u8> = Vec::new();
    let ranges: Vec<(usize, usize)> = compress_all(&modules, workers)
        .iter()
        .map(|packed| {
            let start = blob.len();
            blob.extend_from_slice(packed);
            (start, blob.len())
        })
        .collect();
    let mut table = String::new();
    for ((job, b), module) in jobs.iter().zip(&built).zip(used) {
        let (start, end) = ranges[module];
        // Module, flag and entry names are Slang identifiers (flags joined by `+`): nothing to escape in a literal.
        fmt!(
            table,
            "    Shader ",
            '{',
            " module: \"",
            job.entry.name,
            "\", flags: \"",
            job.key,
            "\", words: ",
            b.words.len(),
            ", bytes: ",
            start,
            "..",
            end,
            ", entries: &["
        );
        for entry in &b.entries {
            fmt!(table, "\"", entry, "\", ");
        }
        table.push_str("], blob: &BLOB },\n");
    }
    table.push_str("];\n");
    let head = format!(
        "#[allow(dead_code)] // unused when the table is empty\nstatic BLOB: [u8; ",
        blob.len(),
        "] = *include_bytes!(concat!(env!(\"OUT_DIR\"), \"/shaders.lz4\"));\npub static SHADERS: &[Shader] = &[\n"
    );
    fs::write(&format!(out, "/shaders.lz4"), &blob)
        .ok()
        .expect("write shader words");
    fs::write(&format!(out, "/shaders.rs"), (head + &table).as_bytes())
        .ok()
        .expect("write shader table");
}

/// LZ4-compresses every module on `workers` threads (the largest first); the result is in module order.
fn compress_all(modules: &[&[u32]], workers: usize) -> Vec<Vec<u8>> {
    let mut order: Vec<usize> = (0..modules.len()).collect();
    order.sort_by_key(|&i| core::cmp::Reverse(modules[i].len()));
    let next = AtomicUsize::new(0);
    let mut packed = vec![Vec::new(); modules.len()];
    let done: Mutex<&mut [Vec<u8>]> = Mutex::new(&mut packed);
    thread::scope(|scope| {
        for _ in 0..workers.clamp(1, modules.len().max(1)) {
            scope.spawn("lz4", || {
                let mut encoder = lz4::Encoder::default();
                while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let le: Vec<u8> = modules[i]
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect();
                    let mut bytes = Vec::with_capacity(le.len() / 2 + 16);
                    encoder.compress(&le, &mut bytes);
                    done.lock()[i] = bytes;
                }
            });
        }
    });
    packed
}

/// Drops the debug-only instructions: `OpSource` (3), `OpName` (5), `OpMemberName` (6). slangc `-g0` emits no
/// `OpString` / `OpLine` / NonSemantic debug info, so nothing references them.
fn strip_debug(words: &[u32]) -> Vec<u32> {
    let mut out = words[..5].to_vec();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        assert!(n > 0 && i + n <= words.len());
        if !matches!(words[i] & 0xffff, 3 | 5 | 6) {
            out.extend_from_slice(&words[i..i + n]);
        }
        i += n;
    }
    out
}

#[cfg(test)]
anvil_platform::test_entry!();
