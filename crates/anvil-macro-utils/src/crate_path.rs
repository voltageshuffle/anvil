extern crate proc_macro;

use proc_macro::TokenStream;

/// The absolute path (`::name`) of the engine crate `name`, which every crate that uses a derive depends on directly.
pub fn get_path(name: &str) -> syn::Path {
    try_parse_str(&alloc::format!("::{name}")).unwrap()
}

fn try_parse_str<T: syn::parse::Parse>(path: &str) -> Option<T> {
    syn::parse(path.parse::<TokenStream>().ok()?).ok()
}
