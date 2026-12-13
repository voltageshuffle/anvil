//! Build-script code that compiles Slang shaders to SPIR-V at build time: std, a build-dependency only, never linked
//! into the game.
//!
//! A crate's `build.rs` calls [`build`] with its shader directory and its [`Entry`] list. Shaders are Slang
//! (`*.slang`), compiled by `slangc` (`$SLANGC`, else `slangc` on `PATH`; version 2026.18 or newer) once per entry
//! module and flag combination the renderer can ask for, into one SPIR-V 1.6 module per variant that holds all of
//! the module's entry points: vertex, fragment and compute (`[shader("compute")]` with `[numthreads]`; the
//! workgroup size is part of the module) alike. Flags are `-D<FLAG>=0|1`; library modules are only imported.
//! Build-wide `defines` (`-D<NAME>=1` on every variant) carry the crate's compile-time algorithm choices, usually from its Cargo features,
//! so a choice costs no variant and no run-time branch. The code carries no bounds clamps: the host guarantees its
//! indices, and shaders clamp only indices that come from file data. slangc runs on as many threads as Cargo's job
//! count (`NUM_JOBS`).
//!
//! Identical modules are stored once, LZ4-compressed at the highest HC level (lz4-sys at build time; the game decodes
//! with lz4_flex); release-profile builds drop the SPIR-V debug names first. `$OUT_DIR/shaders.lz4` holds the
//! compressed modules and `$OUT_DIR/shaders.rs` the `(module, flags)` table of entry points (a static `BLOB` plus
//! one `Shader` row per variant) that the including crate's shader module looks up at run time. A shader error
//! therefore fails the build, and the game ships no shader compiler.
//!
//! slangc also writes each module's reflection (`-reflection-json`). `$OUT_DIR/shader_layouts.rs` asserts at compile
//! time that every struct listed in `layouts` has the same size and field offsets on both sides, and that no push
//! struct exceeds the 128-byte push-constant range.

// Build-time only: hashing speed is irrelevant here.
#![allow(clippy::disallowed_types, reason = "build-time only")]

use core::fmt::Write as _;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::{env, fs, thread};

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

fn find_slangc() -> PathBuf {
    println!("cargo:rerun-if-env-changed=SLANGC");
    let path = env::var_os("SLANGC").map_or_else(|| PathBuf::from("slangc"), PathBuf::from);
    let found = Command::new(&path).arg("-v").output().ok().and_then(|out| {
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
        Some((_, version)) if version >= MIN_SLANG => path,
        found => panic!(
            "slangc >= 2026.18 is required to build the shaders (found: {}). Install Slang \
             (https://github.com/shader-slang/slang/releases) and put slangc on PATH or set SLANGC.",
            found.map_or_else(|| "none".to_string(), |(v, _)| v)
        ),
    }
}

struct Job {
    entry: &'static Entry,
    on: Vec<bool>,
    key: String,
}

struct Built {
    words: Vec<u32>,
    entries: Vec<String>,
    reflection: serde_json::Value,
}

fn run_job(
    slangc: &Path,
    dir: &Path,
    include_dirs: &[PathBuf],
    defines: &[&str],
    spv_dir: &Path,
    job: &Job,
) -> Built {
    let stem = format!("{}__{}", job.entry.name, job.key);
    let spv = spv_dir.join(format!("{stem}.spv"));
    let json = spv_dir.join(format!("{stem}.json"));
    let mut cmd = Command::new(slangc);
    cmd.arg(dir.join(format!("{}.slang", job.entry.name)))
        .arg("-I")
        .arg(dir)
        .args(
            include_dirs
                .iter()
                .flat_map(|d| [OsStr::new("-I"), d.as_os_str()]),
        )
        .args([
            "-target",
            "spirv",
            "-profile",
            "spirv_1_6",
            "-fvk-use-entrypoint-name",
        ])
        .args(["-fvk-use-scalar-layout", "-matrix-layout-column-major"])
        .args([
            "-O3",
            "-g0",
            "-warnings-disable",
            "41012",
            "-warnings-as-errors",
            "all",
        ]);
    for (flag, on) in job.entry.flags.iter().zip(&job.on) {
        cmd.arg(format!("-D{flag}={}", u8::from(*on)));
    }
    for name in defines {
        cmd.arg(format!("-D{name}=1"));
    }
    cmd.arg("-o").arg(&spv).arg("-reflection-json").arg(&json);
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("cannot run slangc: {e}"));
    assert!(
        out.status.success(),
        "shader `{}` (flags [{}]) failed to compile:\n{}{}",
        job.entry.name,
        job.key,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(&spv).unwrap_or_else(|e| panic!("{}: {e}", spv.display()));
    assert!(bytes.len() % 4 == 0, "{} is not whole words", spv.display());
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    // Release builds drop the debug names (`OpName` / `OpMemberName` / `OpSource`); dev builds keep them for validation messages.
    let words = if env::var("PROFILE").as_deref() == Ok("release") {
        strip_debug(&words)
    } else {
        words
    };
    let text = fs::read_to_string(&json).unwrap_or_else(|e| panic!("{}: {e}", json.display()));
    let reflection: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", json.display()));
    let entries = reflection["entryPoints"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|e| e["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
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

fn collect_structs(v: &serde_json::Value, out: &mut Vec<(String, Layout)>) {
    match v {
        serde_json::Value::Object(map) => {
            if map.get("kind").and_then(|k| k.as_str()) == Some("struct")
                && let Some(name) = map.get("name").and_then(|n| n.as_str())
                && let Some(size) = map
                    .get("sizes")
                    .and_then(|s| s.as_array())
                    .and_then(|s| s.iter().find(|e| e["kind"] == "uniform"))
                    .and_then(|e| e["value"].as_u64())
            {
                let fields = map
                    .get("fields")
                    .and_then(|f| f.as_array())
                    .map(|f| {
                        f.iter()
                            .filter_map(|f| {
                                Some((
                                    f["name"].as_str()?.to_string(),
                                    f["binding"]["offset"].as_u64()?,
                                ))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                out.push((name.to_string(), Layout { size, fields }));
            }
            for child in map.values() {
                collect_structs(child, out);
            }
        }
        serde_json::Value::Array(a) => {
            for child in a {
                collect_structs(child, out);
            }
        }
        _ => {}
    }
}

fn push_sizes(reflection: &serde_json::Value) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    for p in reflection["parameters"].as_array().into_iter().flatten() {
        if p["binding"]["kind"] != "pushConstantBuffer" {
            continue;
        }
        let ty = &p["type"]["elementType"];
        let size = ty["sizes"]
            .as_array()
            .and_then(|s| s.iter().find(|e| e["kind"] == "uniform"))
            .and_then(|e| e["value"].as_u64());
        if let (Some(name), Some(size)) = (ty["name"].as_str(), size) {
            out.push((name.to_string(), size));
        }
    }
    out
}

/// Writes `shader_layouts.rs`: the size and offset assertions of `layouts`, after checking the push structs
/// fit and that no struct differs between modules.
fn write_layouts(built: &[(String, &Built)], layouts: &[(&str, &str)], out: &Path) {
    let mut found: HashMap<String, (String, Layout)> = HashMap::new();
    for (module, b) in built {
        for (name, size) in push_sizes(&b.reflection) {
            assert!(
                size <= PUSH_BYTES,
                "push struct `{name}` of `{module}` is {size} bytes; the push-constant range is {PUSH_BYTES}"
            );
        }
        let mut structs = Vec::new();
        collect_structs(&b.reflection, &mut structs);
        for (name, layout) in structs {
            if !layouts.iter().any(|(n, _)| *n == name) {
                continue;
            }
            match found.get(&name) {
                Some((first, l)) if *l != layout => {
                    panic!(
                        "struct `{name}` differs between the shader modules `{first}` and `{module}`"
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
            panic!("struct `{name}` in LAYOUTS appears in no shader reflection");
        };
        writeln!(
            text,
            "const _: () = assert!(core::mem::size_of::<{path}>() == {}, \"size of Slang `{name}`\");",
            layout.size
        )
        .expect("write to string");
        for (field, offset) in &layout.fields {
            if field.starts_with('_') {
                continue;
            }
            writeln!(
                text,
                "const _: () = assert!(core::mem::offset_of!({path}, {field}) == {offset}, \"offset of Slang `{name}.{field}`\");"
            )
            .expect("write to string");
        }
    }
    fs::write(out.join("shader_layouts.rs"), text).expect("write shader layouts");
}

/// Compiles every variant of `entries` from the Slang modules in `shader_dir` (plus the `include_dirs` the modules
/// import from) and writes `shaders.lz4`, `shaders.rs` and `shader_layouts.rs` into `$OUT_DIR`. `layouts` maps the
/// shader-visible structs to their Rust mirrors, `(Slang struct name, Rust path)`: each must appear in some
/// module's reflection, and its size and field offsets must match (the assertions live where `shader_layouts.rs`
/// is included, so the Rust fields need that module's visibility at least). `defines` are set to 1 in every variant.
pub fn build(
    shader_dir: &Path,
    include_dirs: &[PathBuf],
    entries: &'static [Entry],
    layouts: &[(&str, &str)],
    defines: &[&str],
) {
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    for dir in include_dirs {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    let out = PathBuf::from(env::var("OUT_DIR").expect("out dir"));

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
    let spv_dir = out.join("spv");
    fs::create_dir_all(&spv_dir).expect("create spv dir");
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Built>>> = Mutex::new((0..jobs.len()).map(|_| None).collect());
    // Cargo's `-j` reaches build scripts as `NUM_JOBS`.
    let workers = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()))
        .clamp(1, jobs.len().max(1));
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let built = run_job(&slangc, shader_dir, include_dirs, defines, &spv_dir, job);
                    results.lock().expect("results lock")[i] = Some(built);
                }
            });
        }
    });
    let built: Vec<Built> = results
        .into_inner()
        .expect("results lock")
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
    let mut blob: Vec<u8> = Vec::new();
    let mut stored: HashMap<&[u32], (usize, usize)> = HashMap::new();
    let mut table = String::new();
    for (job, b) in jobs.iter().zip(&built) {
        let (start, end) = *stored.entry(&b.words).or_insert_with(|| {
            let le: Vec<u8> = b.words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let start = blob.len();
            blob.extend_from_slice(&compress_hc(&le));
            (start, blob.len())
        });
        writeln!(
            table,
            "    Shader {{ module: {:?}, flags: {:?}, words: {}, bytes: {start}..{end}, entries: &{:?}, blob: &BLOB }},",
            job.entry.name,
            job.key,
            b.words.len(),
            b.entries
        )
        .expect("write to string");
    }
    table.push_str("];\n");
    let head = format!(
        "#[allow(dead_code)] // unused when the table is empty\nstatic BLOB: [u8; {}] = *include_bytes!(concat!(env!(\"OUT_DIR\"), \"/shaders.lz4\"));\npub static SHADERS: &[Shader] = &[\n",
        blob.len()
    );
    fs::write(out.join("shaders.lz4"), blob).expect("write shader words");
    fs::write(out.join("shaders.rs"), head + &table).expect("write shader table");
}

/// Drops the debug-only instructions: `OpSource` (3), `OpName` (5), `OpMemberName` (6). slangc `-g0` emits no
/// `OpString` / `OpLine` / NonSemantic debug info, so nothing references them.
fn strip_debug(words: &[u32]) -> Vec<u32> {
    let mut out = words[..5].to_vec();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        assert!(n > 0 && i + n <= words.len(), "malformed SPIR-V");
        if !matches!(words[i] & 0xffff, 3 | 5 | 6) {
            out.extend_from_slice(&words[i..i + n]);
        }
        i += n;
    }
    out
}

/// LZ4 block format at the highest HC level: smaller than lz4_flex's fast compressor, and decodes faster.
fn compress_hc(src: &[u8]) -> Vec<u8> {
    let len = i32::try_from(src.len()).expect("shader under 2 GiB");
    // SAFETY: a pure function of its argument.
    let cap = unsafe { lz4_sys::LZ4_compressBound(len) };
    let mut dst = vec![0u8; cap as usize];
    // SAFETY: `src` holds `len` bytes and `dst` holds `cap` = `LZ4_compressBound(len)` bytes.
    let n = unsafe {
        lz4_sys::LZ4_compress_HC(src.as_ptr().cast(), dst.as_mut_ptr().cast(), len, cap, 12)
    };
    assert!(n > 0, "LZ4_compress_HC failed");
    dst.truncate(n as usize);
    dst
}
