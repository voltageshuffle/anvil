/// Makes any type unconditionally [`Sync`] by only handing out mutable access (`std::sync::Exclusive`).
#[repr(transparent)]
pub struct SyncCell<T: ?Sized> {
    inner: T,
}

impl<T> SyncCell<T> {
    /// Wraps `inner`.
    pub fn new(inner: T) -> Self {
        Self { inner }
    }
}

impl<T: ?Sized> SyncCell<T> {
    /// The wrapped value.
    pub fn get(&mut self) -> &mut T {
        &mut self.inner
    }
}

// SAFETY: `Sync` only allows shared access, and reading the `!Sync` value needs `&mut SyncCell`.
unsafe impl<T: ?Sized> Sync for SyncCell<T> {}
