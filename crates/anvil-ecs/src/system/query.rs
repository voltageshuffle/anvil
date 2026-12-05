use crate::{
    batching::BatchingStrategy,
    change_detection::Tick,
    entity::{ContainsEntity, Entity, EntityEquivalent},
    query::{
        DebugCheckedUnwrap, QueryData, QueryEntityError, QueryFilter, QueryIter, QueryParIter,
        QueryState, ROQueryItem, ReadOnlyQueryData,
    },
    world::unsafe_world_cell::UnsafeWorldCell,
};

/// A [system parameter](crate::system::SystemParam) that provides selective access to component data in the world.
///
/// `D` is the [`QueryData`] fetched for each matching entity, `F` an optional [`QueryFilter`].
/// Two queries in one system must not conflict (a mutable access overlapping another access), or
/// system initialization panics; use `Without` filters or a `ParamSet` to make them disjoint.
pub struct Query<'world, 'state, D: QueryData, F: QueryFilter = ()> {
    // SAFETY: Must have access to the components registered in `state`.
    world: UnsafeWorldCell<'world>,
    state: &'state QueryState<D, F>,
    last_run: Tick,
    this_run: Tick,
}

impl<D: ReadOnlyQueryData, F: QueryFilter> Clone for Query<'_, '_, D, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: ReadOnlyQueryData, F: QueryFilter> Copy for Query<'_, '_, D, F> {}

impl<'w, 's, D: QueryData, F: QueryFilter> Query<'w, 's, D, F> {
    /// Creates a new query.
    ///
    /// # Safety
    ///
    /// * This will create a query that could violate memory safety rules. Make sure that this is only
    ///   called in ways that ensure the queries have unique mutable access.
    /// * `world` must be the world used to create `state`.
    #[inline]
    pub(crate) unsafe fn new(
        world: UnsafeWorldCell<'w>,
        state: &'s QueryState<D, F>,
        last_run: Tick,
        this_run: Tick,
    ) -> Self {
        Self {
            world,
            state,
            last_run,
            this_run,
        }
    }

    /// A `Query` over the read-only version of the query items, borrowing this one.
    pub fn as_readonly(&self) -> Query<'_, 's, D::ReadOnly, F> {
        // SAFETY: The reborrowed query is converted to read-only, so it cannot perform mutable access,
        // and the original query is held with a shared borrow, so it cannot perform mutable access either.
        unsafe { self.reborrow_unsafe() }.into_readonly()
    }

    /// A `Query` over the read-only version of the query items, keeping the full `'w` lifetime.
    pub fn into_readonly(self) -> Query<'w, 's, D::ReadOnly, F> {
        let new_state = self.state.as_readonly();
        // SAFETY: turning the query immutable is memory safe; the world is the one `self` was constructed with.
        unsafe { Query::new(self.world, new_state, self.last_run, self.this_run) }
    }

    /// A `Query` reborrowing the access from this one; this one is unusable while the new one exists.
    pub fn reborrow(&mut self) -> Query<'_, 's, D, F> {
        // SAFETY: this query is exclusively borrowed while the new one exists, so no overlapping access can occur.
        unsafe { self.reborrow_unsafe() }
    }

    /// # Safety
    ///
    /// The returned query must not be used in a way that aliases a mutable access of this one.
    unsafe fn reborrow_unsafe(&self) -> Query<'_, 's, D, F> {
        // SAFETY: the caller ensures there are no conflicting references; the world is the one `self` was constructed with.
        unsafe { Query::new(self.world, self.state, self.last_run, self.this_run) }
    }

    /// Iterates the read-only query items; each matching entity once, in no guaranteed order.
    #[inline]
    pub fn iter(&self) -> QueryIter<'_, 's, D::ReadOnly, F> {
        self.as_readonly().into_iter()
    }

    /// Iterates the query items; each matching entity once, in no guaranteed order.
    #[inline]
    pub fn iter_mut(&mut self) -> QueryIter<'_, 's, D, F> {
        self.reborrow().iter_inner()
    }

    /// [`iter_mut`](Self::iter_mut) consuming the query, with the full `'w` lifetime.
    #[inline]
    pub fn iter_inner(self) -> QueryIter<'w, 's, D, F> {
        // SAFETY:
        // - `self.world` has permission to access the required components.
        // - We consume the query, so mutable queries cannot alias.
        //   Read-only queries are `Copy`, but may alias themselves.
        unsafe { QueryIter::new(self.world, self.state, self.last_run, self.this_run) }
    }

    /// Parallel iterator over the read-only query items; each matching entity once.
    #[inline]
    pub fn par_iter(&self) -> QueryParIter<'_, 's, D::ReadOnly, F> {
        self.as_readonly().par_iter_inner()
    }

    /// Parallel iterator over the query items; each matching entity once.
    #[inline]
    pub fn par_iter_mut(&mut self) -> QueryParIter<'_, 's, D, F> {
        self.reborrow().par_iter_inner()
    }

    /// [`par_iter_mut`](Self::par_iter_mut) consuming the query, with the full `'w` lifetime.
    #[inline]
    pub fn par_iter_inner(self) -> QueryParIter<'w, 's, D, F> {
        QueryParIter {
            world: self.world,
            state: self.state,
            last_run: self.last_run,
            this_run: self.this_run,
            batching: BatchingStrategy::new(),
        }
    }

    /// Returns the read-only query item for the given [`Entity`] in `O(1)`, or a [`QueryEntityError`].
    #[inline]
    pub fn get(&self, entity: Entity) -> Result<ROQueryItem<'_, D>, QueryEntityError> {
        self.as_readonly().get_inner(entity)
    }

    /// Returns the query item for the given [`Entity`] in `O(1)`, or a [`QueryEntityError`].
    #[inline]
    pub fn get_mut(&mut self, entity: Entity) -> Result<D::Item<'_>, QueryEntityError> {
        self.reborrow().get_inner(entity)
    }

    /// [`get_mut`](Self::get_mut) consuming the query, with the full `'w` lifetime.
    #[inline]
    pub fn get_inner(self, entity: Entity) -> Result<D::Item<'w>, QueryEntityError> {
        // SAFETY: system runs without conflicts with other systems.
        // same-system queries have runtime borrow checks when they conflict
        unsafe {
            let location = self.world.entities().get_spawned(entity)?;
            if !self
                .state
                .matched_archetypes
                .contains(location.archetype_id.index())
            {
                return Err(QueryEntityError::QueryDoesNotMatch(
                    entity,
                    location.archetype_id,
                ));
            }
            let archetype = self
                .world
                .archetypes()
                .get(location.archetype_id)
                .debug_checked_unwrap();
            let mut fetch = D::init_fetch(
                self.world,
                &self.state.fetch_state,
                self.last_run,
                self.this_run,
            );
            let mut filter = F::init_fetch(
                self.world,
                &self.state.filter_state,
                self.last_run,
                self.this_run,
            );

            let table = self
                .world
                .storages()
                .tables
                .get(location.table_id)
                .debug_checked_unwrap();
            D::set_archetype(&mut fetch, &self.state.fetch_state, archetype, table);
            F::set_archetype(&mut filter, &self.state.filter_state, archetype, table);

            if F::filter_fetch(
                &self.state.filter_state,
                &mut filter,
                entity,
                location.table_row,
            ) && let Some(item) = D::fetch(
                &self.state.fetch_state,
                &mut fetch,
                entity,
                location.table_row,
            ) {
                Ok(item)
            } else {
                Err(QueryEntityError::QueryDoesNotMatch(
                    entity,
                    location.archetype_id,
                ))
            }
        }
    }

    /// [`get_mut`](Self::get_mut) through a shared reference, for parallel loops that touch disjoint entities.
    ///
    /// # Safety
    ///
    /// No other live item of this query may alias the returned one.
    #[inline]
    pub unsafe fn get_unchecked(&self, entity: Entity) -> Result<D::Item<'_>, QueryEntityError> {
        // SAFETY: the caller guarantees the item is not aliased.
        unsafe { self.reborrow_unsafe() }.get_inner(entity)
    }

    /// The read-only query items of `entities`, in order; an entity that does not match (or is not spawned) yields
    /// a [`QueryEntityError`].
    #[inline]
    pub fn iter_many<L: IntoIterator<Item: EntityEquivalent>>(
        &self,
        entities: L,
    ) -> impl Iterator<Item = Result<ROQueryItem<'_, D>, QueryEntityError>> {
        let query = self.as_readonly();
        entities
            .into_iter()
            .map(move |e| query.get_inner(e.entity()))
    }

    /// The only query item, or `None` if there are none or several.
    #[inline]
    pub fn single(&self) -> Option<ROQueryItem<'_, D>> {
        self.as_readonly().single_inner()
    }

    /// The only query item, or `None` if there are none or several.
    #[inline]
    pub fn single_mut(&mut self) -> Option<D::Item<'_>> {
        self.reborrow().single_inner()
    }

    /// [`single_mut`](Self::single_mut) consuming the query, with the full `'w` lifetime.
    #[inline]
    pub fn single_inner(self) -> Option<D::Item<'w>> {
        let mut iter = self.iter_inner();
        let item = iter.next()?;
        iter.next().is_none().then_some(item)
    }

    /// `true` if no entity matches. Worst case `O(n)` in the potential matches when the filter is not archetypal
    /// (`Added`, `Changed`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.iter().next().is_none()
    }

    /// `true` if `entity` matches the query, in `O(1)`.
    #[inline]
    pub fn contains(&self, entity: Entity) -> bool {
        self.get(entity).is_ok()
    }

    /// The number of matching entities.
    #[inline]
    pub fn count(&self) -> usize {
        self.iter().count()
    }
}

impl<'w, 's, D: QueryData, F: QueryFilter> IntoIterator for Query<'w, 's, D, F> {
    type Item = D::Item<'w>;
    type IntoIter = QueryIter<'w, 's, D, F>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_inner()
    }
}

impl<'w, 's, D: QueryData, F: QueryFilter> IntoIterator for &'w Query<'_, 's, D, F> {
    type Item = ROQueryItem<'w, D>;
    type IntoIter = QueryIter<'w, 's, D::ReadOnly, F>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'w, 's, D: QueryData, F: QueryFilter> IntoIterator for &'w mut Query<'_, 's, D, F> {
    type Item = D::Item<'w>;
    type IntoIter = QueryIter<'w, 's, D, F>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}
