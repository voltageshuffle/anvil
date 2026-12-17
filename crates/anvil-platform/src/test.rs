//! The test runner for `#![feature(custom_test_frameworks)]` crates (no libtest, no std, no unwinding).
//!
//! Tests are `#[test_case] fn name() { .. }` (a panic fails it); [`ignored_test!`](crate::ignored_test) registers
//! one that runs only with `--ignored` / `--include-ignored`. A test is named by the path of its function with the
//! crate name dropped (`module::name`, libtest's names). The crate root wires the runner in (see
//! `anvil_platform::test_entry!`):
//!
//! ```ignore
//! #![cfg_attr(test, no_main, feature(custom_test_frameworks), reexport_test_harness_main = "test_main")]
//! #![cfg_attr(test, test_runner(anvil_platform::test::runner))]
//! #[cfg(test)] anvil_platform::test_entry!();
//! ```
//!
//! # Arguments
//! libtest's filters: positional substrings (any matches), `--exact`, `--skip FILTER`, `--ignored`,
//! `--include-ignored`, `--list` (`name: test` lines; `--format terse` / `-q`: nothing else), `--test-threads N` (shards, default
//! [`available_parallelism`](crate::thread::available_parallelism)), `--show-output` / `--nocapture` (print passing
//! tests' output too). Other libtest flags (`-q`, `--format`, `--color`, ...) are accepted and ignored.
//!
//! # Protocol
//! The binary started by cargo is the *parent*. It lists the tests to run, then runs `min(threads, tests)` shards on
//! as many threads, each repeatedly spawning *itself* as a child with the same arguments plus
//! `--anvil-shard=K/N/FROM`: the child runs the selected tests at positions `p >= FROM` with `p % N == K` one after
//! the other in one process, so a process hosts many tests (positions are indices into the selected list, in
//! definition order). Per test the child writes `\x1eB<p>\n` to standard error, runs it, writes `\x1eE<p>\n`, and
//! prints `test <name> ... ok` to standard output (inherited, so progress is live). A failing test panics, the
//! panic handler writes `panic: ..` to standard error and aborts: the parent, which captured the child's standard
//! error, finds a begin marker without an end marker, prints `test <name> ... FAILED`, keeps everything after the
//! marker as the failure's output and respawns the shard from the next position. Every test runs; a child that
//! dies outside any test fails its whole shard. The parent ends with libtest's summary line
//! `test result: ok|FAILED. N passed; M failed; K ignored; 0 measured; F filtered out; finished in S` and exits
//! 101 if anything failed.

use crate::env;
use crate::format;
use crate::process::{Command, Stdio};
use crate::slice::SliceExt as _;
use crate::string::String;
use crate::sync::Mutex;
use crate::thread;
use crate::time::Instant;
use crate::vec::Vec;
use core::any::type_name;

/// What `#[test_case]` collects: a `fn()` item (its type name is the test's name) or an [`Ignored`].
pub trait Testable {
    fn name(&self) -> &'static str;
    fn ignored(&self) -> bool {
        false
    }
    fn run(&self);
}

impl<F: Fn()> Testable for F {
    fn name(&self) -> &'static str {
        type_name::<F>()
    }

    fn run(&self) {
        self();
    }
}

/// A test registered by [`ignored_test!`](crate::ignored_test).
pub struct Ignored {
    pub name: &'static str,
    pub run: fn(),
}

impl Testable for Ignored {
    fn name(&self) -> &'static str {
        self.name
    }

    fn ignored(&self) -> bool {
        true
    }

    fn run(&self) {
        (self.run)();
    }
}

/// Defines a test function that runs only with `--ignored` / `--include-ignored`:
/// `ignored_test! { fn parity() { .. } }`. Attributes and doc comments are kept on the function.
#[macro_export]
macro_rules! ignored_test {
    ($(#[$m:meta])* fn $name:ident() $body:block) => {
        $(#[$m])*
        fn $name() $body

        #[allow(non_snake_case, dead_code, reason = "the module only holds the registration")]
        mod $name {
            #[test_case]
            static REGISTERED: $crate::test::Ignored = $crate::test::Ignored {
                name: ::core::module_path!(),
                run: super::$name,
            };
        }
    };
}

/// The libtest name of a test: its path without the leading crate name.
fn short(full: &'static str) -> &'static str {
    full.split_once("::").map_or(full, |(_, rest)| rest)
}

#[derive(Default)]
struct Options {
    filters: Vec<String>,
    skips: Vec<String>,
    exact: bool,
    ignored_only: bool,
    include_ignored: bool,
    list: bool,
    /// `--format terse` / `-q`: `--list` prints only the names.
    terse: bool,
    show_output: bool,
    threads: usize,
    /// `(K, N, FROM)` of a child.
    shard: Option<(usize, usize, usize)>,
}

fn parse(args: &[String]) -> Options {
    let mut o = Options::default();
    let mut it = args.iter().skip(1);
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) if arg.starts_with("--") => (f, Some(v)),
            _ => (arg.as_str(), None),
        };
        match flag {
            "--exact" => o.exact = true,
            "--ignored" => o.ignored_only = true,
            "--include-ignored" => o.include_ignored = true,
            "--list" => o.list = true,
            "--show-output" | "--nocapture" => o.show_output = true,
            "-q" | "--quiet" => o.terse = true,
            "--skip" | "--test-threads" | "--anvil-shard" | "--format" | "--color"
            | "--logfile" | "--shuffle-seed" | "-Z" => {
                let Some(v) = inline.or_else(|| it.next().map(String::as_str)) else {
                    break;
                };
                match flag {
                    "--skip" => o.skips.push(String::from(v)),
                    "--test-threads" => o.threads = v.parse().unwrap_or(0),
                    "--format" => o.terse = v == "terse",
                    "--anvil-shard" => {
                        let mut p = v.split('/').map(|x| x.parse::<usize>().unwrap_or(0));
                        o.shard = Some((
                            p.next().unwrap_or(0),
                            p.next().unwrap_or(1),
                            p.next().unwrap_or(0),
                        ));
                    }
                    _ => {}
                }
            }
            f if f.starts_with('-') => {}
            _ => o.filters.push(arg.clone()),
        }
    }
    o
}

impl Options {
    fn matches(&self, name: &str) -> bool {
        let hit = |f: &String| {
            if self.exact {
                name == f
            } else {
                name.contains(f.as_str())
            }
        };
        (self.filters.is_empty() || self.filters.iter().any(hit)) && !self.skips.iter().any(hit)
    }
}

/// The tests a run covers: `run` holds the indices (into the collected tests) to execute, `ignored` those listed
/// as ignored, both in definition order.
struct Selection {
    run: Vec<usize>,
    ignored: Vec<usize>,
    filtered_out: usize,
}

fn select(tests: &[&dyn Testable], names: &[&str], o: &Options) -> Selection {
    let mut s = Selection {
        run: Vec::new(),
        ignored: Vec::new(),
        filtered_out: 0,
    };
    for (i, t) in tests.iter().enumerate() {
        let ign = t.ignored();
        if !o.matches(names[i]) || (o.ignored_only && !ign) {
            s.filtered_out += 1;
        } else if ign && !o.ignored_only && !o.include_ignored {
            s.ignored.push(i);
        } else {
            s.run.push(i);
        }
    }
    s
}

/// The runner named by `#![test_runner(anvil_platform::test::runner)]`; never returns.
pub fn runner(tests: &[&dyn Testable]) -> ! {
    let args = env::args();
    let o = parse(&args);
    let names: Vec<&str> = tests.iter().map(|t| short(t.name())).collect();
    let s = select(tests, &names, &o);
    if o.list {
        let mut all: Vec<usize> = s.run.iter().chain(&s.ignored).copied().collect();
        all.sort_unstable();
        for &i in &all {
            crate::println!(names[i], ": test");
        }
        if !o.terse {
            crate::println!("\n", all.len(), " tests, 0 benchmarks");
        }
        crate::process::exit(0);
    }
    match o.shard {
        Some(shard) => child(tests, &names, &s.run, shard),
        None => parent(&args, &names, &s, &o),
    }
}

/// Runs the shard's tests in this process (positions `>= from`, `% n == k`); a failing test aborts it.
fn child(
    tests: &[&dyn Testable],
    names: &[&str],
    run: &[usize],
    (k, n, from): (usize, usize, usize),
) -> ! {
    debug_assert!(n > 0 && k < n);
    let mut p = from + (k + n - from % n) % n;
    while p < run.len() {
        let i = run[p];
        crate::eprint!("\x1eB", p, "\n");
        tests[i].run();
        crate::eprint!("\x1eE", p, "\n");
        crate::println!("test ", names[i], " ... ok");
        p += n;
    }
    crate::process::exit(0)
}

struct Failure {
    /// The position in the run list (a shard that died outside a test: its first position).
    pos: usize,
    name: String,
    text: String,
}

#[derive(Default)]
struct ShardResult {
    passed: usize,
    failed: Vec<Failure>,
    /// `(position, output)` of passed tests that wrote any (kept for `--show-output`).
    outputs: Vec<(usize, String)>,
}

/// What a child's standard error says: the tests that finished, and the one that began without finishing (its
/// position and the byte offset where its output starts).
fn scan(buf: &[u8], keep_output: bool, r: &mut ShardResult) -> Option<(usize, usize)> {
    let mut open: Option<(usize, usize)> = None;
    let mut i = 0;
    while let Some(at) = buf[i..].iter().position(|&b| b == 0x1e) {
        let m = i + at;
        let Some(nl) = buf[m..].iter().position(|&b| b == b'\n') else {
            break;
        };
        // Anything but `\x1e[BE]<digits>\n` is the test's own output.
        let pos = (nl > 2 && matches!(buf[m + 1], b'B' | b'E'))
            .then(|| {
                core::str::from_utf8(&buf[m + 2..m + nl])
                    .ok()?
                    .parse::<usize>()
                    .ok()
            })
            .flatten();
        let Some(pos) = pos else {
            i = m + 1;
            continue;
        };
        if buf[m + 1] == b'B' {
            open = Some((pos, m + nl + 1));
        } else {
            if let (true, Some((_, start))) = (keep_output, open) {
                let text = String::from_utf8_lossy(&buf[start..m]);
                if !text.trim().is_empty() {
                    r.outputs.push((pos, text.into_owned()));
                }
            }
            r.passed += 1;
            open = None;
        }
        i = m + nl + 1;
    }
    open
}

/// One shard: run the child, and after a failed test start it again from the next position.
fn shard(
    exe: &str,
    args: &[String],
    names: &[&str],
    run: &[usize],
    k: usize,
    n: usize,
    o: &Options,
) -> ShardResult {
    let mut r = ShardResult::default();
    let mut from = 0;
    loop {
        let out = Command::new(exe)
            .args(&args[1..])
            .arg(&format!("--anvil-shard=", k, "/", n, "/", from))
            .stderr(Stdio::Capture)
            .spawn()
            .and_then(|c| c.wait());
        let out = match out {
            Ok(out) => out,
            Err(e) => {
                let text = format!("cannot run the test process: ", e);
                crate::println!("test ", names[run[k]], " ... FAILED");
                r.failed.push(Failure {
                    pos: k,
                    name: String::from(names[run[k]]),
                    text,
                });
                return r;
            }
        };
        match scan(&out.stderr, o.show_output, &mut r) {
            Some((pos, start)) => {
                let name = names[run[pos]];
                crate::println!("test ", name, " ... FAILED");
                let text = String::from_utf8_lossy(&out.stderr[start..]).into_owned();
                // A panic aborts (signal 6 / exit code 3); anything else ended the process inside the test.
                let how = format!("\ntest process: ", out.status, "\n");
                r.failed.push(Failure {
                    pos,
                    name: String::from(name),
                    text: text + &how,
                });
                // The shard's next test is `n` positions on.
                if pos + n >= run.len() {
                    return r;
                }
                from = pos + 1;
            }
            None => {
                if !out.status.success() {
                    let text = format!(
                        "test process: ",
                        out.status,
                        "\n",
                        String::from_utf8_lossy(&out.stderr)
                    );
                    crate::println!("test ", names[run[k]], " ... FAILED");
                    r.failed.push(Failure {
                        pos: k,
                        name: format!(names[run[k]], " (shard ", k, " died)"),
                        text,
                    });
                }
                return r;
            }
        }
    }
}

fn parent(args: &[String], names: &[&str], s: &Selection, o: &Options) -> ! {
    let start = Instant::now();
    let total = s.run.len() + s.ignored.len();
    crate::println!(
        "\nrunning ",
        total,
        " ",
        if total == 1 { "test" } else { "tests" }
    );
    for &i in &s.ignored {
        crate::println!("test ", names[i], " ... ignored");
    }
    let mut passed = 0;
    let mut failed: Vec<Failure> = Vec::new();
    let mut outputs: Vec<(usize, String)> = Vec::new();
    if !s.run.is_empty() {
        let threads = if o.threads > 0 {
            o.threads
        } else {
            thread::available_parallelism()
        };
        let n = threads.min(s.run.len());
        let exe = env::current_exe().unwrap_or_else(|| args[0].clone());
        let results: Vec<Mutex<ShardResult>> =
            (0..n).map(|_| Mutex::new(ShardResult::default())).collect();
        thread::scope(|scope| {
            for (k, slot) in results.iter().enumerate() {
                let exe = &exe;
                scope.spawn("test-shard", move || {
                    *slot.lock() = shard(exe, args, names, &s.run, k, n, o);
                });
            }
        });
        for slot in results {
            let r = slot.into_inner();
            passed += r.passed;
            failed.extend(r.failed);
            outputs.extend(r.outputs);
        }
    }
    if !outputs.is_empty() {
        outputs.sort_by_key(|(p, _)| *p);
        crate::println!("\nsuccesses:");
        for (p, text) in &outputs {
            crate::println!("\n---- ", names[s.run[*p]], " stdout ----\n", text);
        }
    }
    if !failed.is_empty() {
        failed.sort_by_key(|f| f.pos);
        crate::println!("\nfailures:");
        for f in &failed {
            crate::println!("\n---- ", f.name, " stdout ----\n", f.text.trim_end());
        }
        crate::println!("\nfailures:");
        for f in &failed {
            crate::println!("    ", f.name);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    crate::println!(
        "\ntest result: ",
        if failed.is_empty() { "ok" } else { "FAILED" },
        ". ",
        passed,
        " passed; ",
        failed.len(),
        " failed; ",
        s.ignored.len(),
        " ignored; 0 measured; ",
        s.filtered_out,
        " filtered out; finished in ",
        crate::fmt::Fixed(secs, 2),
        "s\n"
    );
    crate::process::exit(if failed.is_empty() { 0 } else { 101 })
}
