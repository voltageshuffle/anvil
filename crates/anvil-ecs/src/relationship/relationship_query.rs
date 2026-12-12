use crate::{
    entity::Entity,
    query::{QueryData, QueryFilter},
    relationship::{Relationship, RelationshipTarget},
    system::Query,
};

impl<'w, 's, D: QueryData, F: QueryFilter> Query<'w, 's, D, F> {
    pub fn root_ancestor<R: Relationship>(&self, entity: Entity) -> Entity
    where
        for<'a> D::ReadOnly: QueryData<Item<'a> = &'a R>,
    {
        let mut entity = entity;
        while let Ok(parent) = self.get(entity) {
            entity = parent.get();
        }
        entity
    }

    #[inline]
    pub fn for_each_descendant<S: RelationshipTarget>(
        &self,
        entity: Entity,
        mut f: impl FnMut(Entity),
    ) where
        for<'a> D::ReadOnly: QueryData<Item<'a> = &'a S>,
    {
        self.walk_descendants(entity, &mut f);
    }

    #[inline]
    pub fn for_each_in_tree<S: RelationshipTarget>(&self, entity: Entity, mut f: impl FnMut(Entity))
    where
        for<'a> D::ReadOnly: QueryData<Item<'a> = &'a S>,
    {
        f(entity);
        self.walk_descendants(entity, &mut f);
    }

    fn walk_descendants<S: RelationshipTarget>(&self, entity: Entity, f: &mut impl FnMut(Entity))
    where
        for<'a> D::ReadOnly: QueryData<Item<'a> = &'a S>,
    {
        if let Ok(children) = self.get(entity) {
            for child in children.iter() {
                f(child);
                self.walk_descendants(child, f);
            }
        }
    }
}
