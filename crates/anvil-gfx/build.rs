//! Compiles the engine's shaders (`src/shaders/*.slang`: the bindless, view and mesh library modules and, with the
//! `ui` feature, the UI shader) to the SPIR-V table `shader` looks up (`anvil-shader-build` does the work), and
//! publishes the shader directory as `DEP_ANVIL_GFX_SHADERS` so a game's own shaders can import the library modules.
use anvil_shader_build::{Entry, entry};
use std::path::Path;

/// The Rust mirror of every shader-visible struct here: `(Slang struct name, Rust path)`.
const UI_LAYOUTS: &[(&str, &str)] = &[("UiPush", "crate::ui_draw::UiPush")];

const UI_ENTRIES: &[Entry] = &[entry("ui", &[])];

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir");
    let shaders = Path::new(&manifest).join("src/shaders");
    println!("cargo:rerun-if-changed=build.rs");
    let ui = std::env::var_os("CARGO_FEATURE_UI").is_some();
    let (entries, layouts) = if ui {
        (UI_ENTRIES, UI_LAYOUTS)
    } else {
        (&[][..], &[][..])
    };
    let skin_affine = std::env::var_os("CARGO_FEATURE_SKIN_AFFINE").is_some();
    let defines: &[&str] = if skin_affine {
        &["ANVIL_SKIN_AFFINE"]
    } else {
        &[]
    };
    anvil_shader_build::build(&shaders, &[], entries, layouts, defines);
    println!("cargo::metadata=shaders={}", shaders.display());
    // Dependents compile shaders that import `anvil_mesh`: they set `ANVIL_SKIN_AFFINE` when this is present.
    if skin_affine {
        println!("cargo::metadata=skin_affine=1");
    }
}
