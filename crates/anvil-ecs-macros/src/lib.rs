//! Macros for deriving ECS traits.

extern crate proc_macro;

mod component;
mod event;
mod fq_std;
mod label;
mod message;
mod resource;

use crate::component::{DeriveComponent, StorageTy};
use crate::fq_std::FQResult;
use crate::label::derive_label;
use proc_macro::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::{
    ConstParam, Data, DataStruct, DeriveInput, GenericParam, TypeParam, parse_macro_input,
    parse_quote, punctuated::Punctuated, token::Comma,
};

/// Implement [`SystemParam`] to use a struct as a parameter in a system.
///
/// [`SystemParam`]: trait.SystemParam.html#derive
#[proc_macro_derive(SystemParam, attributes(system_param))]
pub fn derive_system_param(input: TokenStream) -> TokenStream {
    let ast = parse_macro_input!(input as DeriveInput);

    match derive_system_param_impl(ast) {
        Ok(t) => t.into(),
        Err(e) => e.into_compile_error().into(),
    }
}

fn derive_system_param_impl(ast: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let Data::Struct(DataStruct { fields, .. }) = &ast.data else {
        return Err(syn::Error::new_spanned(
            &ast.ident,
            "#[derive(SystemParam)] only supports structs",
        ));
    };
    let path = ecs_path();

    let field_locals = fields
        .members()
        .map(|m| format_ident!("field{}", m))
        .collect::<Vec<_>>();
    let field_members = fields.members().collect::<Vec<_>>();
    let field_types = fields.iter().map(|f| &f.ty).collect::<Vec<_>>();

    let field_validation_names = fields.members().map(|m| format!("::{}", quote! { #m }));
    let mut field_validation_messages = Vec::with_capacity(fields.len());
    for attr in fields
        .iter()
        .map(|f| f.attrs.iter().find(|a| a.path().is_ident("system_param")))
    {
        let mut field_validation_message = None;
        if let Some(attr) = attr {
            attr.parse_nested_meta(|nested| {
                if nested.path.is_ident("validation_message") {
                    field_validation_message = Some(nested.value()?.parse()?);
                    Ok(())
                } else {
                    Err(nested.error("Unsupported attribute"))
                }
            })?;
        }
        field_validation_messages
            .push(field_validation_message.unwrap_or_else(|| quote! { err.message }));
    }

    let generics = ast.generics;

    // Emit an error if there's any unrecognized lifetime names.
    let w = format_ident!("w");
    let s = format_ident!("s");
    for lt in generics.lifetimes() {
        let ident = &lt.lifetime.ident;
        if ident != &w && ident != &s {
            return Err(syn::Error::new_spanned(
                lt,
                r#"invalid lifetime name: expected `'w` or `'s`
 'w -- refers to data stored in the World.
 's -- refers to data stored in the SystemParam's state.'"#,
            ));
        }
    }

    let (_impl_generics, ty_generics, where_clause) = generics.split_for_impl();

    let lifetimeless_generics: Vec<_> = generics
        .params
        .iter()
        .filter(|g| !matches!(g, GenericParam::Lifetime(_)))
        .collect();

    let shadowed_lifetimes: Vec<_> = generics.lifetimes().map(|_| quote!('_)).collect();

    let mut punctuated_generics = Punctuated::<_, Comma>::new();
    punctuated_generics.extend(lifetimeless_generics.iter().map(|g| match g {
        GenericParam::Type(g) => GenericParam::Type(TypeParam {
            default: None,
            ..g.clone()
        }),
        GenericParam::Const(g) => GenericParam::Const(ConstParam {
            default: None,
            ..g.clone()
        }),
        _ => unreachable!(),
    }));

    let mut punctuated_generic_idents = Punctuated::<_, Comma>::new();
    punctuated_generic_idents.extend(lifetimeless_generics.iter().map(|g| match g {
        GenericParam::Type(g) => &g.ident,
        GenericParam::Const(g) => &g.ident,
        _ => unreachable!(),
    }));

    let punctuated_generics_no_bounds: Punctuated<_, Comma> = lifetimeless_generics
        .iter()
        .map(|&g| match g.clone() {
            GenericParam::Type(mut g) => {
                g.bounds.clear();
                GenericParam::Type(g)
            }
            g => g,
        })
        .collect();

    let mut tuple_types: Vec<_> = field_types.iter().map(ToTokens::to_token_stream).collect();
    let mut tuple_patterns: Vec<_> = field_locals.iter().map(ToTokens::to_token_stream).collect();

    // If the number of fields exceeds the 16-parameter limit,
    // fold the fields into tuples of tuples until we are below the limit.
    const LIMIT: usize = 16;
    while tuple_types.len() > LIMIT {
        let end = Vec::from_iter(tuple_types.drain(..LIMIT));
        tuple_types.push(parse_quote!( (#(#end,)*) ));

        let end = Vec::from_iter(tuple_patterns.drain(..LIMIT));
        tuple_patterns.push(parse_quote!( (#(#end,)*) ));
    }
    // Create a where clause for the `ReadOnlySystemParam` impl.
    // Ensure that each field implements `ReadOnlySystemParam`.
    let mut read_only_generics = generics.clone();
    let read_only_where_clause = read_only_generics.make_where_clause();
    for field_type in &field_types {
        read_only_where_clause
            .predicates
            .push(syn::parse_quote!(#field_type: #path::system::ReadOnlySystemParam));
    }

    let fields_alias = format_ident!("__AnvilStructFieldsAlias");

    let struct_name = &ast.ident;
    let state_struct_visibility = &ast.vis;
    let state_struct_name = format_ident!("__AnvilFetchState");

    Ok(quote! {
        // We define the FetchState struct in an anonymous scope to avoid polluting the user namespace.
        // The struct can still be accessed via SystemParam::State, e.g. MessageReaderState can be accessed via
        // <MessageReader<'static, 'static, T> as SystemParam>::State
        const _: () = {
            // Allows rebinding the lifetimes of each field type.
            type #fields_alias <'w, 's, #punctuated_generics_no_bounds> = (#(#tuple_types,)*);

            #[doc(hidden)]
            #state_struct_visibility struct #state_struct_name <#(#lifetimeless_generics,)*>
            #where_clause {
                state: <#fields_alias::<'static, 'static, #punctuated_generic_idents> as #path::system::SystemParam>::State,
            }

            unsafe impl<#punctuated_generics> #path::system::SystemParam for
                #struct_name <#(#shadowed_lifetimes,)* #punctuated_generic_idents> #where_clause
            {
                type State = #state_struct_name<#punctuated_generic_idents>;
                type Item<'w, 's> = #struct_name #ty_generics;

                fn init_state(world: &mut #path::world::World) -> Self::State {
                    #state_struct_name {
                        state: <#fields_alias::<'_, '_, #punctuated_generic_idents> as #path::system::SystemParam>::init_state(world),
                    }
                }

                fn init_access(
                    state: &Self::State,
                    system_meta: &mut #path::system::SystemMeta,
                    system_access: &mut #path::system::SystemAccess,
                    world: &mut #path::world::World
                ) {
                    <#fields_alias::<'_, '_, #punctuated_generic_idents> as #path::system::SystemParam>::init_access(&state.state, system_meta, system_access, world);
                }

                fn apply(state: &mut Self::State, system_meta: &#path::system::SystemMeta, world: &mut #path::world::World) {
                    <#fields_alias::<'_, '_, #punctuated_generic_idents> as #path::system::SystemParam>::apply(&mut state.state, system_meta, world);
                }

                fn queue(state: &mut Self::State, system_meta: &#path::system::SystemMeta, world: #path::world::DeferredWorld) {
                    <#fields_alias::<'_, '_, #punctuated_generic_idents> as #path::system::SystemParam>::queue(&mut state.state, system_meta, world);
                }

                #[inline]
                unsafe fn get_param<'w, 's>(
                    state: &'s mut Self::State,
                    system_meta: &#path::system::SystemMeta,
                    world: #path::world::unsafe_world_cell::UnsafeWorldCell<'w>,
                    change_tick: #path::change_detection::Tick,
                ) -> #FQResult<Self::Item<'w, 's>, #path::system::SystemParamValidationError> {
                    let (#(#tuple_patterns,)*) = &mut state.state;
                    #(
                        let #field_locals = unsafe {
                            <#field_types as #path::system::SystemParam>::get_param(#field_locals, system_meta, world, change_tick)
                        }.map_err(|err| #path::system::SystemParamValidationError::new::<Self>(#field_validation_messages, #field_validation_names))?;
                    )*
                    #FQResult::Ok(#struct_name {
                        #(#field_members: #field_locals,)*
                    })
                }
            }

            // Safety: Each field is `ReadOnlySystemParam`, so this can only read from the `World`
            unsafe impl<'w, 's, #punctuated_generics> #path::system::ReadOnlySystemParam for #struct_name #ty_generics #read_only_where_clause {}

        };
    })
}

/// Derive macro generating an impl of the trait [`ScheduleLabel`].
///
/// This does not work for unions.
///
/// [`ScheduleLabel`]: trait.ScheduleLabel.html
#[proc_macro_derive(ScheduleLabel)]
pub fn derive_schedule_label(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let mut trait_path = ecs_path();
    trait_path.segments.push(format_ident!("schedule").into());
    trait_path
        .segments
        .push(format_ident!("ScheduleLabel").into());
    derive_label(input, "ScheduleLabel", &trait_path).into()
}

/// Derive macro generating an impl of the trait [`SystemSet`].
///
/// This does not work for unions.
///
/// [`SystemSet`]: trait.SystemSet.html
#[proc_macro_derive(SystemSet)]
pub fn derive_system_set(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let mut trait_path = ecs_path();
    trait_path.segments.push(format_ident!("schedule").into());
    trait_path.segments.push(format_ident!("SystemSet").into());
    derive_label(input, "SystemSet", &trait_path).into()
}

pub(crate) fn ecs_path() -> syn::Path {
    syn::parse_str("::anvil_ecs").unwrap()
}

/// Implement the [`Event`] trait.
///
/// [`Event`]: trait.Event.html
#[proc_macro_derive(Event)]
pub fn derive_event(input: TokenStream) -> TokenStream {
    event::derive_event(input)
}

/// Implement the [`EntityEvent`] trait.
///
/// [`EntityEvent`]: ../event/trait.EntityEvent.html
#[proc_macro_derive(EntityEvent, attributes(entity_event))]
pub fn derive_entity_event(input: TokenStream) -> TokenStream {
    event::derive_entity_event(input)
}

/// Implement the [`Message`] trait.
///
/// [`Message`]: ../message/trait.Message.html
#[proc_macro_derive(Message)]
pub fn derive_message(input: TokenStream) -> TokenStream {
    message::derive_message(input)
}

/// Implement the [`Resource`] trait (`#[component(hook ...)]` attributes).
///
/// [`Resource`]: ../resource/trait.Resource.html
#[proc_macro_derive(Resource, attributes(component, require))]
pub fn derive_resource(input: TokenStream) -> TokenStream {
    let mut ast = parse_macro_input!(input as DeriveInput);
    TokenStream::from(resource::derive_resource(&mut ast))
}

/// Implement the [`Component`] trait (`#[require]`, `#[relationship]`, `#[relationship_target]` and
/// `#[component(on_insert/on_discard/on_despawn ...)]` attributes).
///
/// [`Component`]: ../component/trait.Component.html
#[proc_macro_derive(
    Component,
    attributes(component, require, relationship, relationship_target)
)]
pub fn derive_component(input: TokenStream) -> TokenStream {
    let mut ast = parse_macro_input!(input as DeriveInput);
    let derive_component = match DeriveComponent::parse(&ast) {
        Ok(value) => value,
        Err(e) => return e.into_compile_error().into(),
    };
    let anvil_ecs = ecs_path();
    let impl_component =
        match derive_component.impl_component(&mut ast, &anvil_ecs, StorageTy::Table) {
            Ok(value) => value,
            Err(err) => return err.into_compile_error().into(),
        };
    TokenStream::from(impl_component)
}
