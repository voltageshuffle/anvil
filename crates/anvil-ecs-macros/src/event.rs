use crate::fq_std::{FQSend, FQSync};
use proc_macro::TokenStream;
use quote::quote;
use syn::{
    Data, DataStruct, DeriveInput, Fields, Index, Member, Path, Result, Type, parse_macro_input,
    parse_quote, spanned::Spanned,
};

pub fn derive_event(input: TokenStream) -> TokenStream {
    let mut ast = parse_macro_input!(input as DeriveInput);
    let ecs_path: Path = crate::ecs_path();

    ast.generics
        .make_where_clause()
        .predicates
        .push(parse_quote! { Self: #FQSend + #FQSync + 'static });

    let struct_name = &ast.ident;
    let (impl_generics, type_generics, where_clause) = &ast.generics.split_for_impl();

    TokenStream::from(quote! {
        impl #impl_generics #ecs_path::event::Event for #struct_name #type_generics #where_clause {
            type Trigger<'a> = #ecs_path::event::GlobalTrigger;
        }
    })
}

pub fn derive_entity_event(input: TokenStream) -> TokenStream {
    let mut ast = parse_macro_input!(input as DeriveInput);

    ast.generics
        .make_where_clause()
        .predicates
        .push(parse_quote! { Self: #FQSend + #FQSync + 'static });

    let mut trigger: Option<Type> = None;
    let ecs_path: Path = crate::ecs_path();

    for attr in ast
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("entity_event"))
    {
        if let Err(e) = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("trigger") {
                trigger = Some(meta.value()?.parse()?);
                Ok(())
            } else {
                Err(meta.error("unsupported attribute"))
            }
        }) {
            return e.to_compile_error().into();
        }
    }

    let entity_field = match get_event_target_field(&ast) {
        Ok(value) => value,
        Err(err) => return err.into_compile_error().into(),
    };

    let struct_name = &ast.ident;
    let (impl_generics, type_generics, where_clause) = &ast.generics.split_for_impl();

    let trigger = if let Some(trigger) = trigger {
        quote! {#trigger}
    } else {
        quote! {#ecs_path::event::EntityTrigger}
    };

    TokenStream::from(quote! {
        impl #impl_generics #ecs_path::event::Event for #struct_name #type_generics #where_clause {
            type Trigger<'a> = #trigger;
        }

        impl #impl_generics #ecs_path::event::EntityEvent for #struct_name #type_generics #where_clause {
            fn event_target(&self) -> #ecs_path::entity::Entity {
                #ecs_path::entity::ContainsEntity::entity(&self.#entity_field)
            }
        }
    })
}

/// The field named `entity`, or the only field of a tuple struct.
fn get_event_target_field(ast: &DeriveInput) -> Result<Member> {
    let Data::Struct(DataStruct { fields, .. }) = &ast.data else {
        return Err(syn::Error::new(
            ast.span(),
            "EntityEvent can only be derived for structs.",
        ));
    };
    match fields {
        Fields::Named(fields) => fields
            .named
            .iter()
            .find(|field| field.ident.as_ref().is_some_and(|i| i == "entity"))
            .map(|field| Member::Named(field.ident.clone().unwrap()))
            .ok_or_else(|| {
                syn::Error::new(
                    fields.span(),
                    "EntityEvent derive expected a field named 'entity'.",
                )
            }),
        Fields::Unnamed(fields) if fields.unnamed.len() == 1 => Ok(Member::Unnamed(Index::from(0))),
        _ => Err(syn::Error::new(
            fields.span(),
            "EntityEvent derive expects a field named 'entity' or a tuple struct with one field.",
        )),
    }
}
