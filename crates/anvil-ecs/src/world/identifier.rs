use anvil_base::sync::atomic::{AtomicUsize, Ordering};

/// A unique identifier for a [`World`](crate::world::World); ids are never reused.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct WorldId(usize);

/// The next [`WorldId`].
static MAX_WORLD_ID: AtomicUsize = AtomicUsize::new(0);

impl WorldId {
    /// Creates a new, unique [`WorldId`].
    pub(crate) fn new() -> Self {
        // `Relaxed`: the counter only needs to be consistent with itself.
        WorldId(MAX_WORLD_ID.fetch_add(1, Ordering::Relaxed))
    }
}
