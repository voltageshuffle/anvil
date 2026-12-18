use anvil_platform::sync::atomic::{AtomicUsize, Ordering};

/// A unique identifier for a [`World`](crate::world::World); ids are never reused.
#[derive(Copy, Clone, PartialEq, Eq)]
pub struct WorldId(usize);

static MAX_WORLD_ID: AtomicUsize = AtomicUsize::new(0);

impl WorldId {
    pub(crate) fn new() -> Self {
        WorldId(MAX_WORLD_ID.fetch_add(1, Ordering::Relaxed))
    }
}
