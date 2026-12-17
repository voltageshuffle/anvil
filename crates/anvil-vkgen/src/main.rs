//! Generate `crates/anvil-vk/src/generated.rs`: `cargo run -p anvil-vkgen -- <vk.xml> <subset.txt>`
//! writes the Rust bindings to stdout (redirect it, then `rustfmt --edition 2024` the file).
//!
//! `vk.xml` is Khronos' registry (`xml/vk.xml` of Vulkan-Docs, any 1.4.x tag); it is an argument and never
//! tracked. `subset.txt` picks what is generated, one entry per line (`#` starts a comment):
//! - `command <vkName>`: the command gets a `PFN_` type and a field in `EntryFns` / `InstanceFns` / `DeviceFns`;
//! - `extension <VK_NAME>`: the extension is required: its enum values are included and its commands (when
//!   listed) are plain function pointers;
//! - `extension? <VK_NAME>`: optional: its listed commands are `Option` function pointers;
//! - `version 1.3`: the core versions whose enum values and commands are available.
//!
//! Only the types reachable from the selected commands (and `ALWAYS_TYPES`) are emitted, each with the full
//! value set contributed by the selected versions and extensions.
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]
#![cfg_attr(not(test), no_main)]
#![cfg_attr(
    test,
    allow(dead_code, reason = "the test build has the runner and no tests")
)]

use anvil_platform::boxed::Box;
use anvil_platform::collections::{SortedMap, SortedSet};
use anvil_platform::fmt::Hex;
use anvil_platform::fmtln;
use anvil_platform::format;
use anvil_platform::slice::SliceExt;
use anvil_platform::string::StrExt;
use anvil_platform::string::{String, ToString as _};
use anvil_platform::vec::Vec;
use anvil_platform::{eprintln, fs, io};
use xml::{Doc, Node};

mod xml;

macro_rules! wl {
    ($($t:tt)*) => {
        fmtln!($($t)*)
    };
}

/// Types the renderer needs even when no selected command reaches them (they are chained through `pNext`).
const ALWAYS_TYPES: &[&str] = &[
    "VkPhysicalDeviceVulkan12Features",
    "VkPhysicalDeviceVulkan13Features",
    "VkSemaphoreTypeCreateInfo",
    "VkPhysicalDeviceVulkan12Properties",
    "VkMemoryAllocateFlagsInfo",
    "VkDescriptorSetLayoutBindingFlagsCreateInfo",
    "VkPipelineRenderingCreateInfo",
    "VkCommandBufferInheritanceRenderingInfo",
    "VkMemoryDedicatedRequirements",
    "VkMemoryDedicatedAllocateInfo",
    "VkMemoryPriorityAllocateInfoEXT",
    "VkPhysicalDeviceMemoryPriorityFeaturesEXT",
    "VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT",
];

/// Commands that only get a `PFN_` type (the loaders are given them by hand).
const ALWAYS_PFN: &[&str] = &["vkGetInstanceProcAddr"];

/// Platform types and their Rust definitions.
const PLATFORM: &[(&str, &str)] = &[
    ("wl_display", "c_void"),
    ("wl_surface", "c_void"),
    ("xcb_connection_t", "c_void"),
    ("xcb_visualid_t", "u32"),
    ("xcb_window_t", "u32"),
    ("HINSTANCE", "*mut c_void"),
    ("HWND", "*mut c_void"),
    ("HMONITOR", "*mut c_void"),
    ("HANDLE", "*mut c_void"),
    ("SECURITY_ATTRIBUTES", "c_void"),
    ("DWORD", "u32"),
    ("LPCWSTR", "*const u16"),
    ("Display", "c_void"),
    ("VisualID", "c_ulong"),
    ("Window", "c_ulong"),
];

const KEYWORDS: &[&str] = &[
    "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for",
    "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "self", "static", "struct", "super", "trait", "true", "unsafe", "use", "where", "while",
    "async", "await", "dyn", "abstract", "become", "box", "do", "final", "macro", "override",
    "priv", "typeof", "unsized", "virtual", "yield", "try", "gen",
];

#[cfg(not(test))]
anvil_platform::entry!(start);
#[cfg(test)]
anvil_platform::test_entry!();

fn start() -> i32 {
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: ", e);
            1
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = anvil_platform::env::args().into_iter().skip(1).collect();
    let [xml_path, subset_path] = args.as_slice() else {
        return Err("usage: anvil-vkgen <vk.xml> <subset.txt>".into());
    };
    let xml = fs::read_to_string(xml_path).map_err(|e| format!("reading ", xml_path, ": ", e))?;
    let subset_text =
        fs::read_to_string(subset_path).map_err(|e| format!("reading ", subset_path, ": ", e))?;
    let doc = Doc::parse(&xml)?;
    let subset = Subset::parse(&subset_text)?;
    let mut reg = Registry::load(&doc);
    reg.apply_extensions(&subset);
    let out = Generator::new(&reg, &subset).generate();
    io::write_stdout(out.as_bytes());
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------
// subset.txt

struct Subset {
    version: (u32, u32),
    commands: SortedSet<String>,
    required: Vec<String>,
    optional: Vec<String>,
}

impl Subset {
    fn parse(text: &str) -> Result<Subset, String> {
        let mut s = Subset {
            version: (1, 0),
            commands: SortedSet::new(),
            required: Vec::new(),
            optional: Vec::new(),
        };
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (key, value) = line
                .split_once(char::is_whitespace)
                .ok_or_else(|| format!("line ", n + 1, ": entry without a value"))?;
            let value = value.trim();
            match key {
                "command" => {
                    s.commands.insert(value.to_string());
                }
                "extension" => s.required.push(value.to_string()),
                "extension?" => s.optional.push(value.to_string()),
                "version" => {
                    s.version = parse_version(value)
                        .ok_or_else(|| format!("line ", n + 1, ": bad version `", value, "`"))?
                }
                _ => return Err(format!("line ", n + 1, ": unknown entry `", key, "`")),
            }
        }
        Ok(s)
    }
}

fn parse_version(s: &str) -> Option<(u32, u32)> {
    let (a, b) = s.split_once('.')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

// ---------------------------------------------------------------------------------------------------------------
// Registry

enum Kind<'a> {
    Handle {
        dispatchable: bool,
    },
    /// An enum or a flag-bits type; the values live in `Registry::enums`.
    Enum,
    Bitmask {
        bits: Option<String>,
        wide: bool,
    },
    Struct(Node<'a>),
    Union(Node<'a>),
    Func(Node<'a>),
    Base(Node<'a>),
    Platform,
}

#[derive(Clone)]
enum Val {
    Num(i64),
    Alias(String),
}

#[derive(Default)]
struct EnumBlock {
    bitmask: bool,
    wide: bool,
    values: Vec<(String, Val)>,
}

struct Registry<'a> {
    tags: SortedSet<String>,
    header_version: String,
    /// (C name, C type, value expression)
    constants: Vec<(String, String, String)>,
    aliases: SortedMap<String, String>,
    kinds: SortedMap<String, Kind<'a>>,
    enums: SortedMap<String, EnumBlock>,
    commands: SortedMap<String, Node<'a>>,
    command_aliases: SortedMap<String, String>,
    features: Vec<(String, (u32, u32), Node<'a>)>,
    extensions: SortedMap<String, Node<'a>>,
}

fn api_ok(n: Node<'_>) -> bool {
    n.attribute("api")
        .is_none_or(|a| a.split(',').any(|x| x == "vulkan"))
}

fn attr<'a>(n: Node<'a>, name: &str) -> &'a str {
    n.attribute(name).unwrap_or("")
}

fn child_text<'a>(n: Node<'a>, tag: &str) -> Option<&'a str> {
    n.children()
        .find(|c| c.has_tag_name(tag))
        .and_then(|c| c.text())
}

/// The node's text with `<comment>` elements dropped.
fn flat(n: Node<'_>) -> String {
    let mut s = String::new();
    flat_into(n, &mut s);
    s
}

fn flat_into(n: Node<'_>, out: &mut String) {
    for c in n.children() {
        if c.is_text() {
            out.push_str(c.text().unwrap_or(""));
        } else if c.is_element() && !c.has_tag_name("comment") {
            flat_into(c, out);
        }
    }
}

fn parse_int(s: &str) -> i64 {
    let s = s.trim().trim_end_matches(['U', 'L']);
    let (neg, s) = s.strip_prefix('-').map_or((false, s), |r| (true, r));
    let v = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => i64::from_str_radix(h, 16),
        None => s.parse(),
    }
    .unwrap_or_else(|_| panic!());
    if neg { -v } else { v }
}

/// The value an `<enum>` element gives itself: an alias, a bit position or a number; `None` for an extension offset.
fn enum_val(e: Node<'_>) -> Option<Val> {
    if let Some(a) = e.attribute("alias") {
        Some(Val::Alias(a.to_string()))
    } else if let Some(b) = e.attribute("bitpos") {
        Some(Val::Num(1i64 << parse_int(b)))
    } else {
        e.attribute("value").map(|v| Val::Num(parse_int(v)))
    }
}

impl<'a> Registry<'a> {
    fn load(doc: &'a Doc<'a>) -> Registry<'a> {
        let mut r = Registry {
            tags: SortedSet::new(),
            header_version: String::new(),
            constants: Vec::new(),
            aliases: SortedMap::new(),
            kinds: SortedMap::new(),
            enums: SortedMap::new(),
            commands: SortedMap::new(),
            command_aliases: SortedMap::new(),
            features: Vec::new(),
            extensions: SortedMap::new(),
        };
        for section in doc.root_element().children().filter(|n| n.is_element()) {
            match section.name() {
                "tags" => {
                    for t in section.children().filter(|c| c.has_tag_name("tag")) {
                        r.tags.insert(attr(t, "name").to_string());
                    }
                }
                "types" => r.load_types(section),
                "enums" => r.load_enums(section),
                "commands" => r.load_commands(section),
                "feature" if api_ok(section) => {
                    let number = parse_version(attr(section, "number")).expect("feature number");
                    r.features
                        .push((attr(section, "name").to_string(), number, section));
                }
                "extensions" => {
                    for e in section.children().filter(|c| c.has_tag_name("extension")) {
                        if !attr(e, "supported").split(',').any(|x| x == "vulkan") {
                            continue;
                        }
                        r.extensions.insert(attr(e, "name").to_string(), e);
                    }
                }
                _ => {}
            }
        }
        r
    }

    fn load_types(&mut self, section: Node<'a>) {
        for t in section.children().filter(|c| c.has_tag_name("type")) {
            if !api_ok(t) {
                continue;
            }
            let category = attr(t, "category");
            if category == "define" {
                if child_text(t, "name") == Some("VK_HEADER_VERSION") {
                    self.header_version =
                        flat(t).rsplit(' ').next().unwrap_or("").trim().to_string();
                }
                continue;
            }
            if let (Some(name), Some(alias)) = (t.attribute("name"), t.attribute("alias")) {
                self.aliases.insert(name.to_string(), alias.to_string());
                continue;
            }
            let name = match category {
                "handle" | "bitmask" | "funcpointer" | "basetype" => match child_text(t, "name")
                    .or_else(|| {
                        t.children()
                            .find(|c| c.has_tag_name("proto"))
                            .and_then(|p| child_text(p, "name"))
                    }) {
                    Some(n) => n.to_string(),
                    None => continue,
                },
                _ => match t.attribute("name") {
                    Some(n) => n.to_string(),
                    None => continue,
                },
            };
            let kind = match category {
                "handle" => Kind::Handle {
                    dispatchable: child_text(t, "type") == Some("VK_DEFINE_HANDLE"),
                },
                "enum" => Kind::Enum,
                "bitmask" => Kind::Bitmask {
                    bits: t
                        .attribute("requires")
                        .or(t.attribute("bitvalues"))
                        .map(str::to_string),
                    wide: child_text(t, "type") == Some("VkFlags64"),
                },
                "struct" => Kind::Struct(t),
                "union" => Kind::Union(t),
                "funcpointer" => Kind::Func(t),
                "basetype" => Kind::Base(t),
                "" if t.has_attribute("requires") && attr(t, "requires") != "vk_platform" => {
                    Kind::Platform
                }
                _ => continue,
            };
            self.kinds.insert(name, kind);
        }
    }

    fn load_enums(&mut self, block: Node<'a>) {
        let name = attr(block, "name");
        if name == "API Constants" {
            for e in block.children().filter(|c| c.has_tag_name("enum")) {
                self.constants.push((
                    attr(e, "name").to_string(),
                    attr(e, "type").to_string(),
                    attr(e, "value").to_string(),
                ));
            }
            return;
        }
        let ty = attr(block, "type");
        if ty != "enum" && ty != "bitmask" {
            return;
        }
        let eb = self.enums.entry(name.to_string()).or_default();
        eb.bitmask = ty == "bitmask";
        eb.wide = attr(block, "bitwidth") == "64";
        for e in block.children().filter(|c| c.has_tag_name("enum")) {
            if !api_ok(e) {
                continue;
            }
            let n = attr(e, "name").to_string();
            let Some(v) = enum_val(e) else { continue };
            eb.values.push((n, v));
        }
    }

    fn load_commands(&mut self, section: Node<'a>) {
        for c in section.children().filter(|c| c.has_tag_name("command")) {
            if !api_ok(c) {
                continue;
            }
            if let (Some(n), Some(a)) = (c.attribute("name"), c.attribute("alias")) {
                self.command_aliases.insert(n.to_string(), a.to_string());
            } else if let Some(p) = c.children().find(|x| x.has_tag_name("proto")) {
                let name = child_text(p, "name").expect("command name");
                self.commands.insert(name.to_string(), c);
            }
        }
    }

    fn res<'s>(&'s self, mut name: &'s str) -> &'s str {
        while let Some(a) = self.aliases.get(name) {
            name = a;
        }
        name
    }

    fn cmd_res<'s>(&'s self, mut name: &'s str) -> &'s str {
        while let Some(a) = self.command_aliases.get(name) {
            name = a;
        }
        name
    }

    /// Adds the values selected features and extensions contribute to enums.
    fn apply_extensions(&mut self, subset: &Subset) {
        let mut blocks: Vec<(Node<'a>, Option<i64>)> = Vec::new();
        for (_, number, f) in &self.features {
            if *number <= subset.version {
                blocks.extend(
                    f.children()
                        .filter(|c| c.has_tag_name("require"))
                        .map(|c| (c, None)),
                );
            }
        }
        for name in subset.required.iter().chain(&subset.optional) {
            let e = *self.extensions.get(name).unwrap_or_else(|| panic!());
            let num = parse_int(attr(e, "number"));
            blocks.extend(
                e.children()
                    .filter(|c| c.has_tag_name("require"))
                    .map(|c| (c, Some(num))),
            );
        }
        for (req, ext_num) in blocks {
            if !api_ok(req) {
                continue;
            }
            for e in req
                .children()
                .filter(|c| c.has_tag_name("enum") && c.has_attribute("extends") && api_ok(*c))
            {
                let target = self.res(attr(e, "extends")).to_string();
                let name = attr(e, "name").to_string();
                let v = enum_val(e).unwrap_or_else(|| {
                    let number = e
                        .attribute("extnumber")
                        .map(parse_int)
                        .or(ext_num)
                        .expect("extension number");
                    let off = parse_int(attr(e, "offset"));
                    let v = 1_000_000_000 + (number - 1) * 1000 + off;
                    Val::Num(if attr(e, "dir") == "-" { -v } else { v })
                });
                let eb = self.enums.entry(target.clone()).or_default();
                eb.bitmask |= target.contains("FlagBits");
                eb.values.push((name, v));
            }
        }
    }

    /// Whether a selected feature or required extension defines `command`, and whether an optional extension does.
    fn providers(&self, command: &str, subset: &Subset) -> (bool, bool) {
        let (mut required, mut optional) = (false, false);
        let mentions = |req: Node<'_>| {
            req.children()
                .any(|c| c.has_tag_name("command") && self.cmd_res(attr(c, "name")) == command)
        };
        for (_, number, f) in &self.features {
            if *number <= subset.version
                && f.children()
                    .filter(|c| c.has_tag_name("require"))
                    .any(mentions)
            {
                required = true;
            }
        }
        for (list, flag) in [
            (&subset.required, &mut required),
            (&subset.optional, &mut optional),
        ] {
            for n in list {
                let e = self.extensions[n];
                if e.children()
                    .filter(|c| c.has_tag_name("require"))
                    .any(mentions)
                {
                    *flag = true;
                }
            }
        }
        (required, optional)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// C declarations

#[derive(Clone)]
enum Ty {
    /// A C type name (resolved by the generator).
    Path(String),
    Ptr(bool, Box<Ty>),
    Array(Box<Ty>, String),
}

struct Decl {
    ty: Ty,
    name: Option<String>,
}

fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '.' {
            cur.push(ch);
            continue;
        }
        if !cur.is_empty() {
            out.push(core::mem::take(&mut cur));
        }
        if !ch.is_whitespace() {
            out.push(ch.to_string());
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn is_ident(t: &str) -> bool {
    t.chars()
        .next()
        .is_some_and(|c| c.is_alphabetic() || c == '_')
}

/// Parses `const char* const* pName[4]`-style C declarations (the name is optional).
fn parse_decl(text: &str) -> Decl {
    let toks = tokenize(text);
    let mut i = 0;
    let mut cur_const = false;
    let mut base = None;
    while i < toks.len() {
        let t = toks[i].as_str();
        i += 1;
        match t {
            "const" => cur_const = true,
            "struct" | "union" => {}
            t if is_ident(t) => {
                base = Some(t.to_string());
                break;
            }
            _ => panic!(),
        }
    }
    let mut ty = Ty::Path(base.unwrap_or_else(|| panic!()));
    let mut name = None;
    while i < toks.len() {
        let t = toks[i].as_str();
        i += 1;
        match t {
            "*" => {
                ty = Ty::Ptr(cur_const, Box::new(ty));
                cur_const = false;
            }
            "const" => cur_const = true,
            t if is_ident(t) => {
                name = Some(t.to_string());
                break;
            }
            _ => panic!(),
        }
    }
    let mut dims = Vec::new();
    while i < toks.len() {
        match toks[i].as_str() {
            "[" => {
                let mut len = String::new();
                i += 1;
                while toks[i] != "]" {
                    len.push_str(&toks[i]);
                    i += 1;
                }
                dims.push(len);
                i += 1;
            }
            ":" => {
                anvil_platform::eprintln!("bitfield member in `", text, "`");
                panic!()
            }
            t => {
                anvil_platform::eprintln!("unexpected `", t, "` in declaration `", text, "`");
                panic!()
            }
        }
    }
    for len in dims.into_iter().rev() {
        ty = Ty::Array(Box::new(ty), len);
    }
    Decl { ty, name }
}

fn is_void(t: &Ty) -> bool {
    matches!(t, Ty::Path(p) if p == "void")
}

struct Field {
    name: String,
    ty: Ty,
    s_type: Option<String>,
}

fn struct_fields(node: Node<'_>) -> Vec<Field> {
    let mut v = Vec::new();
    for m in node
        .children()
        .filter(|c| c.has_tag_name("member") && api_ok(*c))
    {
        let d = parse_decl(&flat(m));
        let name = d.name.expect("member name");
        let s_type = (name == "sType")
            .then(|| m.attribute("values"))
            .flatten()
            .map(|s| s.split(',').next().unwrap().to_string());
        v.push(Field {
            name,
            ty: d.ty,
            s_type,
        });
    }
    v
}

struct Command {
    ret: Ty,
    params: Vec<Ty>,
}

fn command_sig(node: Node<'_>) -> Command {
    let proto = node
        .children()
        .find(|c| c.has_tag_name("proto"))
        .expect("proto");
    let ret = parse_decl(&flat(proto)).ty;
    let mut params = Vec::new();
    for p in node
        .children()
        .filter(|c| c.has_tag_name("param") && api_ok(*c))
    {
        let mut ty = parse_decl(&flat(p)).ty;
        if let Ty::Array(inner, _) = ty {
            ty = Ty::Ptr(true, inner);
        }
        params.push(ty);
    }
    Command { ret, params }
}

/// A function pointer typedef: return type and parameter types.
fn funcpointer_sig(node: Node<'_>) -> Command {
    if node.children().any(|c| c.has_tag_name("proto")) {
        return command_sig(node);
    }
    let s = flat(node);
    let head = s.find("(VKAPI_PTR").expect("VKAPI_PTR");
    let ret_text = s[..head]
        .trim()
        .strip_prefix("typedef")
        .expect("typedef")
        .trim();
    let ret = parse_decl(ret_text).ty;
    let args_start = s[head..].find(")(").expect(")(") + head + 2;
    let args_end = s.rfind(')').expect("closing paren");
    let mut params = Vec::new();
    for p in s[args_start..args_end].split(',') {
        if p.trim().is_empty() {
            continue;
        }
        let ty = parse_decl(p).ty;
        if !is_void(&ty) {
            params.push(ty);
        }
    }
    Command { ret, params }
}

// ---------------------------------------------------------------------------------------------------------------
// Names

/// `maxImageDimension1D` -> `max_image_dimension1_d`, `pNext` -> `p_next`.
fn snake(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let mut out = String::new();
    for (i, &ch) in c.iter().enumerate() {
        if ch.is_ascii_uppercase() && i > 0 {
            let prev = c[i - 1];
            let next = c.get(i + 1).copied();
            let split = prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next.is_some_and(|n| n.is_ascii_lowercase()));
            if split {
                out.push('_');
            }
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

fn field_name(s: &str) -> String {
    let n = snake(s);
    if n == "type" {
        "ty".to_string()
    } else if KEYWORDS.contains(&n.as_str()) {
        format!(n, "_")
    } else {
        n
    }
}

fn const_name(c: &str) -> String {
    c.strip_prefix("VK_").unwrap_or(c).to_string()
}

fn int_ty(c: &str) -> &'static str {
    match c {
        "uint32_t" => "u32",
        "uint64_t" => "u64",
        "float" => "f32",
        _ => panic!(),
    }
}

/// `(~0U)` -> `!0`, `1000.0F` -> `1000.0`.
fn const_expr(v: &str) -> String {
    let mut s = v.replace(['(', ')'], "").replace('~', "!");
    for suffix in ["ULL", "U", "F"] {
        s = s.replace(suffix, "");
    }
    if !s.contains("0x") {
        s = s.trim_end_matches('f').to_string();
    }
    s
}

struct Generator<'r, 'a> {
    r: &'r Registry<'a>,
    subset: &'r Subset,
    wanted: SortedSet<String>,
    /// Resolved names of the commands to emit with their table and optionality.
    commands: SortedMap<String, (Table, bool)>,
    pfn_only: SortedSet<String>,
}

/// Turns the C names of one enum's values into Rust constant names.
struct ValueNamer<'r> {
    tags: &'r SortedSet<String>,
    /// The vendor tag of the enum's own name.
    tag: Option<String>,
    flags: bool,
    /// The `VK_<TYPE>_` prefix every value of the enum carries.
    prefix: String,
}

impl ValueNamer<'_> {
    fn name(&self, v: &str) -> String {
        let mut n = v
            .strip_prefix(self.prefix.as_str())
            .or_else(|| v.strip_prefix("VK_"))
            .unwrap_or(v)
            .to_string();
        // A vendor suffix after `_BIT`.
        let mut vendor = None;
        if let Some((head, last)) = n.rsplit_once('_')
            && self.tags.contains(last)
        {
            vendor = Some(last.to_string());
            n = head.to_string();
        }
        if self.flags
            && let Some(h) = n.strip_suffix("_BIT")
        {
            n = h.to_string();
        }
        if let Some(t) = vendor
            && self.tag.as_deref() != Some(t.as_str())
        {
            n = format!(n, "_", t);
        }
        if n.starts_with(|c: char| c.is_ascii_digit()) {
            n = format!("TYPE_", n);
        }
        n.to_uppercase()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Table {
    Entry,
    Instance,
    Device,
}

impl<'r, 'a> Generator<'r, 'a> {
    fn new(r: &'r Registry<'a>, subset: &'r Subset) -> Self {
        Generator {
            r,
            subset,
            wanted: SortedSet::new(),
            commands: SortedMap::new(),
            pfn_only: SortedSet::new(),
        }
    }

    fn is_flag_bits(&self, name: &str) -> bool {
        matches!(self.r.kinds.get(name), Some(Kind::Enum)) && name.contains("FlagBits")
    }

    /// The flags type name a `...FlagBits...` enum belongs to.
    fn flags_of(name: &str) -> String {
        name.replacen("FlagBits", "Flags", 1)
    }

    /// The canonical (resolved, flags-folded) C name of a type.
    fn canon(&self, name: &str) -> String {
        let n = self.r.res(name).to_string();
        if self.is_flag_bits(&n) {
            let f = Self::flags_of(&n);
            if matches!(self.r.kinds.get(&f), Some(Kind::Bitmask { .. })) {
                return f;
            }
        }
        n
    }

    fn want_sig(&mut self, sig: &Command) {
        self.want_ty(&sig.ret);
        for p in &sig.params {
            self.want_ty(p);
        }
    }

    fn want_ty(&mut self, ty: &Ty) {
        match ty {
            Ty::Path(p) => self.want(p),
            Ty::Ptr(_, t) | Ty::Array(t, _) => self.want_ty(t),
        }
    }

    fn want(&mut self, name: &str) {
        if prim(name).is_some() {
            return;
        }
        let n = self.canon(name);
        if !self.wanted.insert(n.clone()) {
            return;
        }
        let Some(kind) = self.r.kinds.get(&n) else {
            panic!()
        };
        match kind {
            Kind::Struct(node) | Kind::Union(node) => {
                for f in struct_fields(*node) {
                    self.want_ty(&f.ty);
                }
            }
            Kind::Func(node) => self.want_sig(&funcpointer_sig(*node)),
            Kind::Bitmask { bits: Some(b), .. } => {
                let b = self.r.res(b).to_string();
                if self.r.kinds.contains_key(&b) {
                    self.wanted.insert(b);
                }
            }
            Kind::Base(node) => {
                if let Some(t) = child_text(*node, "type") {
                    self.want(t);
                }
            }
            _ => {}
        }
    }

    fn table_of(&self, sig: &Command, name: &str) -> Table {
        if name == "vkGetDeviceProcAddr" {
            return Table::Instance;
        }
        match sig.params.first() {
            Some(Ty::Path(p)) => match self.r.res(p) {
                "VkInstance" | "VkPhysicalDevice" => Table::Instance,
                "VkDevice" | "VkQueue" | "VkCommandBuffer" => Table::Device,
                _ => Table::Entry,
            },
            _ => Table::Entry,
        }
    }

    fn select_commands(&mut self) {
        for c in &self.subset.commands {
            let name = self.r.cmd_res(c).to_string();
            let node = *self.r.commands.get(&name).unwrap_or_else(|| panic!());
            let (required, optional) = self.r.providers(&name, self.subset);
            assert!(required || optional);
            let sig = command_sig(node);
            let table = self.table_of(&sig, &name);
            self.want_sig(&sig);
            self.commands.insert(name, (table, !required));
        }
        for c in ALWAYS_PFN {
            let sig = command_sig(self.r.commands[*c]);
            self.want_sig(&sig);
            self.pfn_only.insert((*c).to_string());
        }
        for t in ALWAYS_TYPES {
            self.want(t);
        }
    }

    // ---- rendering ----

    fn rust_name(&self, c: &str) -> String {
        if c == "VkResult" {
            return c.to_string();
        }
        let c = if self.is_flag_bits(c) {
            Self::flags_of(c)
        } else {
            c.to_string()
        };
        c.strip_prefix("Vk").map_or(c.clone(), str::to_string)
    }

    fn type_path(&self, c: &str) -> String {
        if let Some(p) = prim(c) {
            return p.to_string();
        }
        let n = self.canon(c);
        match self.r.kinds.get(&n) {
            Some(Kind::Func(_) | Kind::Platform) => n,
            Some(_) => self.rust_name(&n),
            None => panic!(),
        }
    }

    fn render(&self, t: &Ty) -> String {
        match t {
            Ty::Path(p) => self.type_path(p),
            Ty::Ptr(c, inner) => format!(
                "*",
                if *c { "const" } else { "mut" },
                " ",
                self.render(inner)
            ),
            Ty::Array(inner, len) => {
                let len = if len.chars().all(|c| c.is_ascii_digit()) {
                    len.clone()
                } else {
                    format!(const_name(len), " as usize")
                };
                format!("[", self.render(inner), "; ", len, "]")
            }
        }
    }

    fn render_sig(&self, sig: &Command) -> String {
        let params: Vec<String> = sig.params.iter().map(|p| self.render(p)).collect();
        let ret = if is_void(&sig.ret) {
            String::new()
        } else {
            format!(" -> ", self.render(&sig.ret))
        };
        format!("unsafe extern \"system\" fn(", params.join(", "), ")", ret)
    }

    // ---- enum values ----

    fn tag_of<'t>(&self, name: &'t str) -> Option<&'t str> {
        self.r
            .tags
            .iter()
            .filter(|t| name.ends_with(t.as_str()) && name.len() > t.len())
            .filter(|t| {
                let before = name[..name.len() - t.len()]
                    .chars()
                    .next_back()
                    .unwrap_or('A');
                before.is_ascii_lowercase() || before.is_ascii_digit()
            })
            .max_by_key(|t| t.len())
            .map(|t| &name[name.len() - t.len()..])
    }

    /// The naming rules of the values of the enum / flag-bits type `ty_c` (a `Vk...` name), worked out once.
    fn value_namer(&self, ty_c: &str) -> ValueNamer<'r> {
        let base = ty_c.strip_prefix("Vk").unwrap_or(ty_c);
        let tag = self.tag_of(base);
        let no_tag = tag.map_or(base, |t| &base[..base.len() - t.len()]);
        let prefix = match no_tag.split_once("FlagBits") {
            Some((head, "")) => format!("VK_", snake(head).to_uppercase(), "_"),
            Some((head, rest)) => format!("VK_", snake(head).to_uppercase(), "_", rest, "_"),
            None => format!("VK_", snake(no_tag).to_uppercase(), "_"),
        };
        ValueNamer {
            tags: &self.r.tags,
            tag: tag.map(str::to_string),
            flags: no_tag.contains("FlagBits"),
            prefix,
        }
    }

    /// Resolved `(rust const name, value, C name)` of a block, sorted by name. Aliases are folded to numbers.
    fn block_values(&self, block_c: &str) -> Vec<(String, i64, String)> {
        let Some(eb) = self.r.enums.get(block_c) else {
            return Vec::new();
        };
        let numeric: SortedMap<&str, i64> = eb
            .values
            .iter()
            .filter_map(|(n, v)| {
                if let Val::Num(x) = v {
                    Some((n.as_str(), *x))
                } else {
                    None
                }
            })
            .collect();
        let aliases: SortedMap<&str, &str> = eb
            .values
            .iter()
            .filter_map(|(n, v)| {
                if let Val::Alias(a) = v {
                    Some((n.as_str(), a.as_str()))
                } else {
                    None
                }
            })
            .collect();
        let namer = self.value_namer(block_c);
        let mut out: SortedMap<String, (i64, String)> = SortedMap::new();
        for (n, v) in &eb.values {
            let val = match v {
                Val::Num(x) => *x,
                Val::Alias(a) => {
                    let mut t = a.as_str();
                    while let Some(next) = aliases.get(t) {
                        t = next;
                    }
                    match numeric.get(t) {
                        Some(x) => *x,
                        None => continue,
                    }
                }
            };
            let rn = namer.name(n);
            match out.get(&rn) {
                Some((old, _)) if *old != val => {
                    panic!()
                }
                Some(_) => {}
                None => {
                    out.insert(rn, (val, n.clone()));
                }
            }
        }
        out.into_iter().map(|(n, (v, c))| (n, v, c)).collect()
    }

    // ---- emission ----

    fn generate(mut self) -> String {
        self.select_commands();
        let r = self.r;
        let mut o = String::new();
        wl!(
            o,
            "// Generated by anvil-vkgen from vk.xml VK_HEADER_VERSION ",
            r.header_version,
            ". Do not edit."
        );
        o.push_str(HEADER);

        // Constants.
        wl!(o, "pub const HEADER_VERSION: u32 = ", r.header_version, ";");
        o.push_str("pub const TRUE: Bool32 = 1;\npub const FALSE: Bool32 = 0;\n");
        let mut consts: SortedMap<String, String> = SortedMap::new();
        for (n, t, v) in &r.constants {
            if n == "VK_TRUE" || n == "VK_FALSE" {
                continue;
            }
            consts.insert(
                const_name(n),
                format!(
                    "pub const ",
                    const_name(n),
                    ": ",
                    int_ty(t),
                    " = ",
                    const_expr(v),
                    ";\n"
                ),
            );
        }
        for line in consts.values() {
            o.push_str(line);
        }
        for ext in self.subset.required.iter().chain(&self.subset.optional) {
            let n = format!(const_name(ext).to_uppercase(), "_NAME");
            wl!(o, "pub const ", n, ": &CStr = c\"", ext, "\";");
        }

        // Group wanted types by emission kind, sorted by Rust name.
        let mut handles = SortedMap::new();
        let mut enums = SortedMap::new();
        let mut flags: SortedMap<String, (Option<String>, bool)> = SortedMap::new();
        let mut structs = SortedMap::new();
        let mut funcs = SortedMap::new();
        let mut bases = SortedMap::new();
        let mut platform = SortedSet::new();
        for n in &self.wanted {
            let Some(kind) = r.kinds.get(n) else { continue };
            // A bits enum with a flags typedef is emitted through the typedef.
            if self.is_flag_bits(n) && self.canon(n) != *n {
                continue;
            }
            match kind {
                Kind::Handle { dispatchable } => {
                    handles.insert(self.rust_name(n), *dispatchable);
                }
                Kind::Enum if self.is_flag_bits(n) => {
                    let wide = r.enums.get(n).is_some_and(|e| e.wide);
                    flags.insert(self.rust_name(n), (Some(n.clone()), wide));
                }
                Kind::Enum => {
                    enums.insert(self.rust_name(n), n.clone());
                }
                Kind::Bitmask { bits, wide } => {
                    let bits = bits
                        .as_deref()
                        .map(|b| r.res(b).to_string())
                        .filter(|b| r.kinds.contains_key(b));
                    let wide = *wide
                        || bits
                            .as_ref()
                            .is_some_and(|b| r.enums.get(b).is_some_and(|e| e.wide));
                    flags.insert(self.rust_name(n), (bits, wide));
                }
                Kind::Struct(node) => {
                    structs.insert(self.rust_name(n), (n.clone(), *node, false));
                }
                Kind::Union(node) => {
                    structs.insert(self.rust_name(n), (n.clone(), *node, true));
                }
                Kind::Func(node) => {
                    funcs.insert(n.clone(), *node);
                }
                Kind::Base(node) => {
                    bases.insert(self.rust_name(n), *node);
                }
                Kind::Platform => {
                    platform.insert(n.clone());
                }
            }
        }

        o.push_str("\n// Base and platform types.\n");
        for (name, node) in &bases {
            let t = child_text(*node, "type").unwrap_or_else(|| panic!());
            let ptr = flat(*node).contains('*');
            let rt = self.type_path(t);
            wl!(
                o,
                "pub type ",
                name,
                " = ",
                if ptr { "*mut " } else { "" },
                rt,
                ";"
            );
        }
        for name in &platform {
            let def = PLATFORM
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!())
                .1;
            wl!(o, "pub type ", name, " = ", def, ";");
        }

        o.push_str("\n// Handles.\n");
        for (name, dispatchable) in &handles {
            let inner = if *dispatchable { "usize" } else { "u64" };
            wl!(
                o,
                "#[repr(transparent)]\n#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]\npub struct ",
                name,
                "(pub ",
                inner,
                ");\nimpl ",
                name,
                " ",
                '{',
                "\n    pub const NULL: Self = Self(0);\n",
                '}'
            );
        }

        o.push_str("\n// Enums.\n");
        for (name, c) in &enums {
            wl!(
                o,
                "#[repr(transparent)]\n#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]\npub struct ",
                name,
                "(pub i32);\nimpl ",
                name,
                " ",
                '{'
            );
            for (vn, val, _) in self.block_values(c) {
                assert!(i32::try_from(val).is_ok());
                wl!(o, "    pub const ", vn, ": Self = Self(", val, ");");
            }
            if name == "VkResult" {
                o.push_str(
                    "    pub const fn name(self) -> &'static str {\n        match self.0 {\n",
                );
                let mut by_value: SortedMap<i64, &str> = SortedMap::new();
                if let Some(eb) = r.enums.get(c) {
                    // The first non-alias definition names a value.
                    for (n, v) in &eb.values {
                        if let Val::Num(x) = v {
                            by_value.entry(*x).or_insert(n);
                        }
                    }
                }
                for (v, n) in by_value {
                    wl!(o, "            ", v, " => \"", n, "\",");
                }
                o.push_str("            _ => \"unknown\",\n        }\n    }\n");
            }
            o.push_str("}\n");
        }

        o.push_str("\n// Bitmasks.\n");
        for (name, (bits, wide)) in &flags {
            let inner = if *wide { "u64" } else { "u32" };
            wl!(
                o,
                "#[repr(transparent)]\n#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]\npub struct ",
                name,
                "(pub ",
                inner,
                ");\nimpl ",
                name,
                " ",
                '{'
            );
            if let Some(b) = bits {
                for (vn, val, _) in self.block_values(b) {
                    wl!(
                        o,
                        "    pub const ",
                        vn,
                        ": Self = Self(",
                        "0x",
                        Hex(val),
                        ");"
                    );
                }
            }
            wl!(o, '}', "\nflags_impl!(", name, ", ", inner, ");");
        }

        o.push_str("\n// Function pointer types.\n");
        for (name, node) in &funcs {
            let sig = funcpointer_sig(*node);
            wl!(
                o,
                "pub type ",
                name,
                " = Option<",
                self.render_sig(&sig),
                ">;"
            );
        }

        o.push_str("\n// Structs and unions.\n");
        let s_types: SortedSet<String> = self
            .block_values("VkStructureType")
            .into_iter()
            .map(|(n, ..)| n)
            .collect();
        let s_type_namer = self.value_namer("VkStructureType");
        for (name, (_, node, union)) in &structs {
            let fields = struct_fields(*node);
            let kw = if *union { "union" } else { "struct" };
            wl!(
                o,
                "#[repr(C)]\n#[derive(Clone, Copy)]\npub ",
                kw,
                " ",
                name,
                " ",
                '{'
            );
            for f in &fields {
                wl!(
                    o,
                    "    pub ",
                    field_name(&f.name),
                    ": ",
                    self.render(&f.ty),
                    ","
                );
            }
            wl!(
                o,
                '}',
                "\nimpl Default for ",
                name,
                " ",
                '{',
                "\n    fn default() -> Self ",
                '{'
            );
            let s_type = fields.iter().find_map(|f| f.s_type.as_deref());
            if let Some(st) = s_type {
                let vn = s_type_namer.name(st);
                assert!(s_types.contains(&vn));
                wl!(
                    o,
                    "        let mut s: Self = unsafe ",
                    '{',
                    " core::mem::zeroed() ",
                    '}',
                    ";\n        s.s_type = StructureType::",
                    vn,
                    ";\n        s"
                );
            } else {
                o.push_str("        unsafe { core::mem::zeroed() }\n");
            }
            o.push_str("    }\n}\n");
        }

        o.push_str("\n// Commands.\n");
        let mut pfns: SortedMap<String, String> = SortedMap::new();
        for name in self.commands.keys().chain(&self.pfn_only) {
            let sig = command_sig(r.commands[name]);
            pfns.insert(
                format!("PFN_", name),
                format!("pub type PFN_", name, " = ", self.render_sig(&sig), ";\n"),
            );
        }
        for line in pfns.values() {
            o.push_str(line);
        }

        for (table, title) in [
            (Table::Entry, "EntryFns"),
            (Table::Instance, "InstanceFns"),
            (Table::Device, "DeviceFns"),
        ] {
            let members: Vec<(&String, bool)> = self
                .commands
                .iter()
                .filter(|(_, (t, _))| *t == table)
                .map(|(n, (_, opt))| (n, *opt))
                .collect();
            let field = |n: &str| snake(n.strip_prefix("vk").unwrap_or(n));
            wl!(o, "\n#[derive(Clone, Copy)]\npub struct ", title, " ", '{');
            for (n, opt) in &members {
                let ty = if *opt {
                    format!("Option<PFN_", n, ">")
                } else {
                    format!("PFN_", n)
                };
                wl!(o, "    pub ", field(n), ": ", ty, ",");
            }
            wl!(
                o,
                '}',
                "\nimpl ",
                title,
                " ",
                '{',
                "\n    /// # Safety\n    /// `get` must return pointers of the commands' real signatures.\n    pub unsafe fn load(mut get: impl FnMut(&CStr) -> PFN_vkVoidFunction) -> core::result::Result<Self, &'static CStr> ",
                '{',
                "\n        Ok(Self ",
                '{'
            );
            for (n, opt) in &members {
                let cast = format!(
                    "core::mem::transmute::<unsafe extern \"system\" fn(), PFN_",
                    n, ">(f)"
                );
                if *opt {
                    wl!(
                        o,
                        "            ",
                        field(n),
                        ": get(c\"",
                        n,
                        "\").map(|f| unsafe ",
                        '{',
                        " ",
                        cast,
                        " ",
                        '}',
                        "),"
                    );
                } else {
                    wl!(
                        o,
                        "            ",
                        field(n),
                        ": match get(c\"",
                        n,
                        "\") ",
                        '{',
                        "\n                Some(f) => unsafe ",
                        '{',
                        " ",
                        cast,
                        " ",
                        '}',
                        ",\n                None => return Err(c\"",
                        n,
                        "\"),\n            ",
                        '}',
                        ","
                    );
                }
            }
            o.push_str("        })\n    }\n}\n");
        }
        o
    }
}

fn prim(c: &str) -> Option<&'static str> {
    Some(match c {
        "void" => "c_void",
        "char" => "c_char",
        "int" => "c_int",
        "float" => "f32",
        "double" => "f64",
        "int8_t" => "i8",
        "uint8_t" => "u8",
        "int16_t" => "i16",
        "uint16_t" => "u16",
        "int32_t" => "i32",
        "uint32_t" => "u32",
        "int64_t" => "i64",
        "uint64_t" => "u64",
        "size_t" => "usize",
        _ => return None,
    })
}

const HEADER: &str = r#"
use core::ffi::{c_char, c_int, c_ulong, c_void, CStr};

macro_rules! flags_impl {
    ($name:ident, $bits:ty) => {
        impl $name {
            pub const fn empty() -> Self {
                Self(0)
            }
            pub const fn bits(self) -> $bits {
                self.0
            }
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }
            pub const fn contains(self, other: Self) -> bool {
                self.0 & other.0 == other.0
            }
        }
        impl core::ops::BitOr for $name {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }
        impl core::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }
        impl core::ops::BitAnd for $name {
            type Output = Self;
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }
    };
}

pub const fn make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}
pub const API_VERSION_1_0: u32 = make_api_version(0, 1, 0, 0);
pub const API_VERSION_1_1: u32 = make_api_version(0, 1, 1, 0);
pub const API_VERSION_1_2: u32 = make_api_version(0, 1, 2, 0);
pub const API_VERSION_1_3: u32 = make_api_version(0, 1, 3, 0);

"#;
