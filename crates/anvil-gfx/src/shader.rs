//! The SPIR-V shaders, compiled from Slang by `build.rs`.
//!
//! `build.rs` embeds one SPIR-V module per (entry module, flag combination) variant; nothing is compiled at run time.
//! A [`Shader`] is looked up by module name and the set of flags that are on ([`get`]); its words are LZ4-compressed
//! in the table ([`Shader::words`] decodes them) and reach the driver as they are: the bindings are the global
//! bindless set's, not numbered per module (see `gpu::bindless`).

use anvil_platform::slice::SliceExt;
use anvil_platform::slice::SliceSort as _;
use anvil_platform::string::String;
use anvil_platform::vec;
use anvil_platform::vec::Vec;
use core::ops::Range;

// The table stores the words little-endian; the decoder hands them to the driver as they are.
const _: () = assert!(cfg!(target_endian = "little"));

pub struct Shader {
    pub module: &'static str,
    pub flags: &'static str,
    pub words: usize,
    pub bytes: Range<usize>,
    pub entries: &'static [&'static str],
    /// The table's LZ4 blob, which `bytes` indexes.
    pub blob: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

// The compile-time check that every shader-visible struct has the same size and field offsets as its Rust mirror
// (`build.rs`, `UI_LAYOUTS`).
include!(concat!(env!("OUT_DIR"), "/shader_layouts.rs"));

impl Shader {
    pub fn has_entry(&self, entry: &str) -> bool {
        self.entries.contains(&entry)
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = vec![0u32; self.words];
        let packed = &self.blob[self.bytes.clone()];
        let written = anvil_codec::lz4::decompress_into(
            packed,
            anvil_platform::pod::cast_slice_mut(&mut words),
        )
        .unwrap();
        debug_assert!(written == self.words * 4);
        words
    }
}

/// Entry module `name` of `table` with the given flags (`(flag, on)` pairs; flags that are off need not be listed). Fails when
/// the build produced no such variant, i.e. the renderer asks for a module or flag combination `build.rs` does not
/// list.
pub fn find(
    table: &'static [Shader],
    name: &str,
    flags: &[(&str, bool)],
) -> Result<&'static Shader, String> {
    let mut on: Vec<&str> = flags
        .iter()
        .filter_map(|(flag, on)| on.then_some(*flag))
        .collect();
    on.unstable_sort();
    let key = on.join("+");
    table
        .iter()
        .find(|shader| shader.module == name && shader.flags == key)
        .ok_or_else(|| {
            anvil_platform::format!(
                "no built shader `",
                name,
                "` with flags [",
                key,
                "]; add it to build.rs"
            )
        })
}

/// The engine's own shaders (`ui`); a game looks its own up in its own table with [`find`].
pub fn get(name: &str, flags: &[(&str, bool)]) -> Result<&'static Shader, String> {
    find(SHADERS, name, flags)
}
