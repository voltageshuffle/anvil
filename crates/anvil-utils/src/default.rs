/// `Default::default()` for struct update syntax: `Foo { a: 10, ..default() }`.
#[inline]
pub fn default<T: Default>() -> T {
    Default::default()
}
