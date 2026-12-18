//! `Future`, only as the language item: nothing in the engine or its games is `async`, but some of clippy's lints
//! look the trait up and fail without it. No `poll`, no `Context`: an `async` block does not compile.

/// An asynchronous value (the `future_trait` language item); unused.
#[lang = "future_trait"]
pub trait Future {
    #[lang = "future_output"]
    type Output;
}
