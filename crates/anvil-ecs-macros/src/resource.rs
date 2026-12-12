use crate::component::{DeriveComponent, StorageTy};
use proc_macro2::TokenStream;
use quote::quote;
use syn::{DeriveInput, Path};

pub fn derive_resource(ast: &mut DeriveInput) -> TokenStream {
    let anvil_ecs: Path = crate::ecs_path();
    let derive_component = match DeriveComponent::parse(ast) {
        Ok(value) => value,
        Err(e) => return e.into_compile_error(),
    };

    // A resource is registered as a component only for its id, layout and drop; its value lives in the world's
    // dense resource storage.
    let component_impl = match derive_component.impl_component(ast, &anvil_ecs, StorageTy::Table) {
        Ok(value) => value,
        Err(err) => return err.into_compile_error(),
    };

    let struct_name = &ast.ident;
    let (impl_generics, type_generics, where_clause) = &ast.generics.split_for_impl();

    quote! {
        #component_impl
        impl #impl_generics #anvil_ecs::resource::Resource for #struct_name #type_generics #where_clause {
        }
    }
}
