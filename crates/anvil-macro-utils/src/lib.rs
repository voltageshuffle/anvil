#![forbid(unsafe_code)]
#![allow(clippy::disallowed_types, reason = "proc-macro host code")]

//! Helper types and functions shared by the engine's proc macros.

extern crate alloc;
extern crate proc_macro;

mod crate_path;
pub mod fq_std;
mod label;
mod shape;

pub use crate_path::*;
pub use label::*;
pub use shape::*;
