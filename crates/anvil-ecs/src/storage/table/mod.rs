mod column;

pub use column::Column;

use crate::{
    change_detection::{CheckChangeTicks, ComponentTicks, Tick},
    component::{ComponentId, ComponentInfo, Components},
    entity::Entity,
    query::DebugCheckedUnwrap,
    storage::{AbortOnPanic, ImmutableSparseSet, SparseSet},
};
use alloc::{boxed::Box, vec, vec::Vec};
use anvil_base::collections::HashMap;
use anvil_ptr::{OwningPtr, Ptr};
use core::{
    cell::UnsafeCell,
    num::NonZeroUsize,
    ops::{Index, IndexMut},
};
use nonmax::NonMaxU32;

/// An opaque unique ID for a [`Table`] within a [`World`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableId(u32);

impl TableId {
    #[inline]
    pub const fn from_usize(index: usize) -> Self {
        debug_assert!(index as u32 as usize == index);
        Self(index as u32)
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }
}

/// An opaque newtype for rows in [`Table`]s. Specifies a single row in a specific table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct TableRow(NonMaxU32);

impl TableRow {
    #[inline]
    pub const fn new(index: NonMaxU32) -> Self {
        Self(index)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0.get() as usize
    }

    #[inline]
    pub const fn index_u32(self) -> u32 {
        self.0.get()
    }
}

pub(crate) struct TableBuilder {
    columns: SparseSet<ComponentId, Column>,
    entities: Vec<Entity>,
}

impl TableBuilder {
    pub fn with_capacity(capacity: usize, column_capacity: usize) -> Self {
        Self {
            columns: SparseSet::with_capacity(column_capacity),
            entities: Vec::with_capacity(capacity),
        }
    }

    #[must_use]
    pub fn add_column(mut self, id: ComponentId, component_info: &ComponentInfo) -> Self {
        self.columns.insert(
            id,
            Column::with_capacity(component_info, self.entities.capacity()),
        );
        self
    }

    #[must_use]
    pub fn build(self) -> Table {
        assert!(self.columns.indices().is_sorted());
        Table {
            columns: self.columns.into_immutable(),
            entities: self.entities,
        }
    }
}

pub struct Table {
    columns: ImmutableSparseSet<ComponentId, Column>,
    entities: Vec<Entity>,
}

impl Table {
    #[inline]
    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.entities.capacity()
    }

    /// Removes the entity at the given row and returns the entity swapped in to replace it (if an
    /// # Safety
    /// `row` must be in-bounds (`row.as_usize()` < `self.len()`)
    pub(crate) unsafe fn swap_remove_unchecked(&mut self, row: TableRow) -> Option<Entity> {
        debug_assert!(row.index_u32() < self.entity_count());
        let last_element_index = self.entity_count() - 1;
        if row.index_u32() != last_element_index {
            for col in self.columns.values_mut() {
                // SAFETY: `row` < `len`; `last_element_index` = `len` - 1; `row` != `last_element_index`.
                unsafe {
                    col.swap_remove_and_drop_unchecked_nonoverlapping(
                        last_element_index as usize,
                        row,
                    );
                };
            }
        } else {
            for col in self.columns.values_mut() {
                col.drop_last_component(last_element_index as usize);
            }
        }
        let is_last = row.index_u32() == last_element_index;
        self.entities.swap_remove(row.index());
        if is_last {
            None
        } else {
            // SAFETY: This was swap removed and was not last, so it must be in bounds.
            unsafe { Some(*self.entities.get_unchecked(row.index())) }
        }
    }

    /// Get the data of the column matching `component_id` as a slice.
    /// # Safety
    /// `row.as_usize()` < `self.len()`
    /// - `T` must match the `component_id`
    pub unsafe fn get_data_slice_for<T>(
        &self,
        component_id: ComponentId,
    ) -> Option<&[UnsafeCell<T>]> {
        self.get_column(component_id)
            .map(|col| col.get_data_slice(self.entity_count() as usize))
    }

    pub fn get_added_ticks_slice_for(
        &self,
        component_id: ComponentId,
    ) -> Option<&[UnsafeCell<Tick>]> {
        self.get_column(component_id)
            // SAFETY: `self.len()` is guaranteed to be the len of the ticks array
            .map(|col| unsafe { col.get_added_ticks_slice(self.entity_count() as usize) })
    }

    pub fn get_changed_ticks_slice_for(
        &self,
        component_id: ComponentId,
    ) -> Option<&[UnsafeCell<Tick>]> {
        self.get_column(component_id)
            // SAFETY: `self.len()` is guaranteed to be the len of the ticks array
            .map(|col| unsafe { col.get_changed_ticks_slice(self.entity_count() as usize) })
    }

    /// Get the [`ComponentTicks`] of the component matching `component_id` in `row`.
    /// # Safety
    /// - `row.as_usize()` < `self.len()`
    pub unsafe fn get_ticks_unchecked(
        &self,
        component_id: ComponentId,
        row: TableRow,
    ) -> Option<ComponentTicks> {
        self.get_column(component_id)
            .map(|col| col.get_ticks_unchecked(row))
    }

    #[inline]
    pub fn get_column(&self, component_id: ComponentId) -> Option<&Column> {
        self.columns.get(component_id)
    }

    #[inline]
    pub(crate) fn get_column_mut(&mut self, component_id: ComponentId) -> Option<&mut Column> {
        self.columns.get_mut(component_id)
    }

    #[inline]
    pub fn has_column(&self, component_id: ComponentId) -> bool {
        self.columns.contains(component_id)
    }

    pub(crate) fn reserve(&mut self, additional: usize) {
        if (self.capacity() - self.entity_count() as usize) < additional {
            let column_cap = self.capacity();
            self.entities.reserve(additional);

            let new_capacity = self.entities.capacity();

            if column_cap == 0 {
                // SAFETY: the current capacity is 0
                unsafe { self.alloc_columns(NonZeroUsize::new_unchecked(new_capacity)) };
            } else {
                // SAFETY: `column_cap` is indeed the columns' capacity
                unsafe {
                    self.realloc_columns(
                        NonZeroUsize::new_unchecked(column_cap),
                        NonZeroUsize::new_unchecked(new_capacity),
                    );
                };
            }
        }
    }

    /// Allocate memory for the columns in the [`Table`]
    /// # Safety
    /// The capacity of all columns is determined by that of the `entities` Vec. This means that
    /// it must be the correct capacity to allocate, reallocate, and deallocate all columns. This
    /// means the safety invariant must be enforced even in `TableBuilder`.
    fn alloc_columns(&mut self, new_capacity: NonZeroUsize) {
        let _guard = AbortOnPanic;
        for col in self.columns.values_mut() {
            col.alloc(new_capacity);
        }
        core::mem::forget(_guard); // The allocation was successful, so we don't drop the guard.
    }

    /// Reallocate memory for the columns in the [`Table`]
    /// # Safety
    /// - `current_column_capacity` is indeed the capacity of the columns
    ///
    /// The capacity of all columns is determined by that of the `entities` Vec. This means that
    /// it must be the correct capacity to allocate, reallocate, and deallocate all columns. This
    /// means the safety invariant must be enforced even in `TableBuilder`.
    unsafe fn realloc_columns(
        &mut self,
        current_column_capacity: NonZeroUsize,
        new_capacity: NonZeroUsize,
    ) {
        let _guard = AbortOnPanic;

        // SAFETY: There's no overflow; `current_capacity` is indeed the capacity - safety requirement; current capacity > 0.
        for col in self.columns.values_mut() {
            col.realloc(current_column_capacity, new_capacity);
        }
        core::mem::forget(_guard); // The allocation was successful, so we don't drop the guard.
    }

    /// Allocates space for a new entity
    /// # Safety
    ///
    /// The allocated row must be written to immediately with valid values in each column
    pub(crate) unsafe fn allocate(&mut self, entity: Entity) -> TableRow {
        self.reserve(1);
        // SAFETY: No entity index may be in more than one table row at once, so there are no duplicates,
        // and there can not be an entity index of u32::MAX. Therefore, this can not be max either.
        let row = unsafe { TableRow::new(NonMaxU32::new_unchecked(self.entity_count())) };
        self.entities.push(entity);
        row
    }

    #[inline]
    pub fn entity_count(&self) -> u32 {
        self.entities.len() as u32
    }

    #[inline]
    pub fn get_drop_for(&self, component_id: ComponentId) -> Option<unsafe fn(OwningPtr<'_>)> {
        self.get_column(component_id)?.get_drop()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        let len = self.entity_count() as usize;
        for col in self.columns.values_mut() {
            // SAFETY: `len` is the actual length of the column
            unsafe { col.check_change_ticks(len, check) };
        }
    }

    pub(crate) fn clear(&mut self) {
        let len = self.entity_count() as usize;
        self.entities.clear();
        for column in self.columns.values_mut() {
            // SAFETY: we defer `self.entities.clear()` until after clearing the columns,
            // so `self.len()` should match the columns' len
            unsafe { column.clear(len) };
        }
    }

    /// Moves component data out of the [`Table`].
    /// # Safety
    /// - This table must hold the component matching `component_id`
    /// - `row` must be in bounds
    /// - The row's inconsistent state that happens after taking the component must be resolved—either initialize a new component or remove the row.
    pub(crate) unsafe fn take_component(
        &mut self,
        component_id: ComponentId,
        row: TableRow,
    ) -> OwningPtr<'_> {
        self.get_column_mut(component_id)
            .debug_checked_unwrap()
            .get_data_unchecked(row)
            .assert_unique()
            .promote()
    }

    /// Get the component at a given `row`, if the [`Table`] stores components with the given `component_id`
    /// # Safety
    /// `row.as_usize()` < `self.len()`
    pub unsafe fn get_component(
        &self,
        component_id: ComponentId,
        row: TableRow,
    ) -> Option<Ptr<'_>> {
        self.get_column(component_id)
            .map(|col| col.get_data_unchecked(row))
    }
}

/// A collection of [`Table`] storages, indexed by [`TableId`]
pub struct Tables {
    tables: Vec<Table>,
    table_ids: HashMap<Box<[ComponentId]>, TableId>,
}

impl Default for Tables {
    fn default() -> Self {
        let empty_table = TableBuilder::with_capacity(0, 0).build();
        Tables {
            tables: vec![empty_table],
            table_ids: HashMap::default(),
        }
    }
}

pub(crate) struct TableMoveResult<'a> {
    pub swapped_entity: Option<Entity>,
    pub new_table: &'a mut Table,
    pub new_row: TableRow,
}

impl Tables {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    #[inline]
    pub fn get(&self, id: TableId) -> Option<&Table> {
        self.tables.get(id.as_usize())
    }

    /// Fetches a [`Table`] by its [`TableId`] without doing bounds checking.
    /// # Safety
    /// - `id` must represent a valid [`Table`] for this [`Tables`].
    #[inline]
    pub(crate) unsafe fn get_unchecked_mut(&mut self, id: TableId) -> &mut Table {
        // SAFETY: The caller ensures that `id` is in-bounds.
        unsafe { self.tables.get_unchecked_mut(id.as_usize()) }
    }

    /// Attempts to fetch a table based on the provided components,
    /// # Safety
    /// `component_ids` must only contain components that exist in `components`.
    pub(crate) unsafe fn get_id_or_insert(
        &mut self,
        component_ids: &[ComponentId],
        components: &Components,
    ) -> TableId {
        if component_ids.is_empty() {
            return TableId::empty();
        }

        let tables = &mut self.tables;
        let (_key, value) = self
            .table_ids
            .raw_entry_mut()
            .from_key(component_ids)
            .or_insert_with(|| {
                let mut table = TableBuilder::with_capacity(0, component_ids.len());
                for component_id in component_ids {
                    table = table
                        .add_column(*component_id, components.get_info_unchecked(*component_id));
                }
                tables.push(table.build());
                (component_ids.into(), TableId::from_usize(tables.len() - 1))
            });

        *value
    }

    pub(crate) fn clear(&mut self) {
        for table in &mut self.tables {
            table.clear();
        }
    }

    pub(crate) fn check_change_ticks(&mut self, check: CheckChangeTicks) {
        for table in &mut self.tables {
            table.check_change_ticks(check);
        }
    }

    /// Moves the `row` column values from `old_table_id` to a new row in `new_table_id`,
    /// # Safety
    /// - `old_table_id` and `new_table_id` must not be equal.
    /// - `old_table_id` and `new_table_id` must be valid indices for this [`Tables`].
    /// - `row` must be a valid index for the table corresponding to `old_table_id`.
    /// - If `DROP` is `true`, the caller must not drop any removed components
    ///   at any point.
    /// - If `DROP` is `false`, the caller must have previously obtained ownership
    ///   of all removed components and is responsible for dropping them.
    /// - If any components were added,
    ///   the returned row will be uninitialized in the corresponding columns
    ///   and must have valid values written to those columns immediately.
    pub(crate) unsafe fn move_row<const DROP: bool>(
        &mut self,
        old_table_id: TableId,
        new_table_id: TableId,
        row: TableRow,
        change_tick: Tick,
    ) -> TableMoveResult<'_> {
        #[cfg(debug_assertions)]
        debug_assert!(old_table_id != new_table_id);
        // SAFETY: The caller ensures `old_table_id` and `new_table_id` do not overlap.
        let [src_table, dst_table] = unsafe {
            self.tables
                .get_disjoint_unchecked_mut([old_table_id.as_usize(), new_table_id.as_usize()])
        };
        let last_index = (src_table.entity_count() - 1) as usize;
        #[cfg(debug_assertions)]
        debug_assert!(row.index() <= last_index);
        // SAFETY: All pre-existing columns will be written to immediately.
        let dst_row = unsafe { dst_table.allocate(src_table.entities.swap_remove(row.index())) };

        let mut dst_iter = dst_table.columns.iter_mut().peekable();

        for (src_component_id, src_column) in src_table.columns.iter_mut() {
            while dst_iter
                .next_if(|(dst_component_id, _)| *dst_component_id < src_component_id)
                .is_some()
            {}

            if let Some((_, dst_column)) =
                dst_iter.next_if(|(dst_component_id, _)| *dst_component_id == src_component_id)
            {
                // SAFETY: `src_column` and `dst_column` correspond to the same `ComponentId`.
                unsafe {
                    dst_column.initialize_from_unchecked(
                        src_column,
                        last_index,
                        row,
                        dst_row,
                        change_tick,
                    );
                }
            } else {
                // SAFETY: `last_index` is the index of the last element; The caller ensures `row` <= `last_index`.
                unsafe {
                    src_column.swap_remove_unchecked::<DROP>(last_index, row);
                }
            }
        }

        drop(dst_iter);

        TableMoveResult {
            new_table: dst_table,
            new_row: dst_row,
            swapped_entity: if row.index() == last_index {
                None
            } else {
                // SAFETY: This was swap-removed and was not last, so it must be in-bounds.
                unsafe { Some(*src_table.entities.get_unchecked(row.index())) }
            },
        }
    }
}

impl Index<TableId> for Tables {
    type Output = Table;

    #[inline]
    fn index(&self, index: TableId) -> &Self::Output {
        &self.tables[index.as_usize()]
    }
}

impl IndexMut<TableId> for Tables {
    #[inline]
    fn index_mut(&mut self, index: TableId) -> &mut Self::Output {
        &mut self.tables[index.as_usize()]
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        let len = self.entity_count() as usize;
        let cap = self.capacity();
        self.entities.clear();
        for col in self.columns.values_mut() {
            // SAFETY: `cap` and `len` are correct. `col` is never accessed again after this call.
            unsafe {
                col.drop(cap, len);
            }
        }
    }
}
