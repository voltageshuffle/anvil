use proc_macro2::TokenStream;
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;

/// `trait_name` is `SystemSet` or `ScheduleLabel`; the id comes from the matching `anvil_ecs::label` register fn.
pub(crate) fn derive_label(
    input: syn::DeriveInput,
    trait_name: &str,
    trait_path: &syn::Path,
    register: &str,
) -> TokenStream {
    let method = syn::Ident::new(
        if trait_name == "SystemSet" {
            "set_id"
        } else {
            "schedule_id"
        },
        input.ident.span(),
    );
    let register = syn::Ident::new(register, input.ident.span());
    let ident = &input.ident;
    let arms = match &input.data {
        syn::Data::Struct(data) if matches!(data.fields, syn::Fields::Unit) => {
            let name = ident.to_string();
            quote! { Self { .. } => (0u32, #name) }
        }
        syn::Data::Enum(data)
            if data
                .variants
                .iter()
                .all(|v| matches!(v.fields, syn::Fields::Unit)) =>
        {
            let arms = data.variants.iter().enumerate().map(|(i, variant)| {
                let v = &variant.ident;
                let i = i as u32;
                let name = format!("{ident}::{v}");
                quote! { Self::#v => (#i, #name) }
            });
            quote! { #(#arms,)* }
        }
        _ => {
            let message = format!(
                "Cannot derive {trait_name}: only unit structs and enums with unit variants map to a u32 id; implement it by hand with `anvil_ecs::label::{register}`."
            );
            return quote_spanned! { input.span() => ::core::compile_error!(#message); };
        }
    };
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let mut where_clause = where_clause.cloned().unwrap_or_else(|| syn::WhereClause {
        where_token: Default::default(),
        predicates: Default::default(),
    });
    where_clause
        .predicates
        .push(syn::parse2(quote! { Self: 'static }).unwrap());
    let anvil_ecs = crate::ecs_path();
    quote! {
        impl #impl_generics #trait_path for #ident #ty_generics #where_clause {
            fn #method(&self) -> u32 {
                let (variant, name): (u32, &'static str) = match self { #arms };
                #anvil_ecs::label::#register(::core::any::TypeId::of::<Self>(), variant, name)
            }
        }
    }
}
