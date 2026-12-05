use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DataStruct, Ident, Member, spanned::Spanned};

use crate::component::relationship_field;

const ENTITIES: &str = "entities";

/// Implements `MapEntities`
pub fn map_entities(
    data: &Data,
    self_ident: Ident,
    is_relationship: bool,
    is_relationship_target: bool,
) -> Option<TokenStream> {
    match data {
        Data::Struct(DataStruct { fields, .. }) => {
            let mut map = Vec::with_capacity(fields.len());

            let relationship = if is_relationship || is_relationship_target {
                relationship_field(fields, "MapEntities", fields.span()).ok()
            } else {
                None
            };
            fields
                .iter()
                .enumerate()
                .filter(|(_, field)| {
                    field.attrs.iter().any(|a| a.path().is_ident(ENTITIES))
                        || relationship.is_some_and(|relationship| relationship == *field)
                })
                .for_each(|(index, field)| {
                    let field_member = field
                        .ident
                        .clone()
                        .map_or(Member::from(index), Member::Named);

                    map.push(quote!(#self_ident.#field_member.map_entities(mapper);));
                });
            if map.is_empty() {
                return None;
            };
            Some(quote!(
                #(#map)*
            ))
        }
        Data::Enum(_) | Data::Union(_) => None,
    }
}
