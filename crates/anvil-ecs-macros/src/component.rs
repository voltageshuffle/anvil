use crate::fq_std::{FQDefault, FQOption, FQSend, FQSync};
use proc_macro2::{Span, TokenStream};
use quote::{ToTokens, quote};
use syn::{
    Data, DataStruct, DeriveInput, Expr, ExprPath, Field, Fields, Ident, Member, Path, Result,
    Token, Type, parse::Parse, parse_quote, punctuated::Punctuated, spanned::Spanned, token::Comma,
};

pub(crate) struct DeriveComponent {
    requires: Option<Punctuated<Require, Comma>>,
    on_insert: Option<ExprPath>,
    on_discard: Option<ExprPath>,
    on_remove: Option<ExprPath>,
    on_despawn: Option<ExprPath>,
    relationship: Option<Relationship>,
    relationship_target: Option<RelationshipTarget>,
    pub(crate) additional_requires: Vec<TokenStream>,
}

impl DeriveComponent {
    pub(crate) fn parse(ast: &DeriveInput) -> Result<DeriveComponent> {
        let mut attrs = DeriveComponent {
            on_insert: None,
            on_discard: None,
            on_remove: None,
            on_despawn: None,
            requires: None,
            relationship: None,
            relationship_target: None,
            additional_requires: Vec::new(),
        };

        let mut require_paths = Vec::new();
        for attr in ast.attrs.iter() {
            if attr.path().is_ident(COMPONENT) {
                attr.parse_nested_meta(|nested| {
                    if nested.path.is_ident(ON_INSERT) {
                        attrs.on_insert = Some(parse_hook(nested.input, || {
                            parse_quote! { Self::on_insert }
                        })?);
                        Ok(())
                    } else if nested.path.is_ident(ON_DISCARD) {
                        attrs.on_discard = Some(parse_hook(nested.input, || {
                            parse_quote! { Self::on_discard }
                        })?);
                        Ok(())
                    } else if nested.path.is_ident(ON_REMOVE) {
                        attrs.on_remove = Some(parse_hook(nested.input, || {
                            parse_quote! { Self::on_remove }
                        })?);
                        Ok(())
                    } else if nested.path.is_ident(ON_DESPAWN) {
                        attrs.on_despawn = Some(parse_hook(nested.input, || {
                            parse_quote! { Self::on_despawn }
                        })?);
                        Ok(())
                    } else {
                        Err(nested.error("Unsupported attribute"))
                    }
                })?;
            } else if attr.path().is_ident(REQUIRE) {
                let punctuated =
                    attr.parse_args_with(Punctuated::<Require, Comma>::parse_terminated)?;
                for require in punctuated.iter() {
                    let path = require.path.to_token_stream().to_string();
                    if require_paths.contains(&path) {
                        return Err(syn::Error::new(
                            require.path.span(),
                            "Duplicate required components are not allowed.",
                        ));
                    }
                    require_paths.push(path);
                }
                if let Some(current) = &mut attrs.requires {
                    current.extend(punctuated);
                } else {
                    attrs.requires = Some(punctuated);
                }
            } else if attr.path().is_ident(RELATIONSHIP) {
                let relationship = attr.parse_args::<Relationship>()?;
                attrs.relationship = Some(relationship);
            } else if attr.path().is_ident(RELATIONSHIP_TARGET) {
                let relationship_target = attr.parse_args::<RelationshipTarget>()?;
                attrs.relationship_target = Some(relationship_target);
            }
        }

        Ok(attrs)
    }

    pub(crate) fn impl_component(
        self,
        ast: &mut DeriveInput,
        anvil_ecs: &Path,
        default_storage: StorageTy,
    ) -> Result<TokenStream> {
        let non_static_lifetime_error = ast
            .generics
            .lifetimes()
            .filter(|lifetime| !lifetime.bounds.iter().any(|bound| bound.ident == "static"))
            .map(|param| syn::Error::new(param.span(), "Lifetimes must be 'static"))
            .reduce(|mut err_acc, err| {
                err_acc.combine(err);
                err_acc
            });
        if let Some(err) = non_static_lifetime_error {
            return Err(err);
        }

        let relationship = match self.derive_relationship(ast, anvil_ecs) {
            Ok(value) => value,
            Err(err) => Some(err.into_compile_error()),
        };
        let relationship_target = match self.derive_relationship_target(ast, anvil_ecs) {
            Ok(value) => value,
            Err(err) => Some(err.into_compile_error()),
        };

        let storage = storage_path(anvil_ecs, default_storage);

        let on_remove_path = Vec::from_iter(self.on_remove.map(ToTokens::into_token_stream));

        let mut on_insert_path = Vec::from_iter(self.on_insert.map(ToTokens::into_token_stream));

        let mut on_discard_path = Vec::from_iter(self.on_discard.map(ToTokens::into_token_stream));

        let mut on_despawn_path = Vec::from_iter(self.on_despawn.map(ToTokens::into_token_stream));

        if relationship.is_some() {
            on_insert_path
                .push(quote!(<Self as #anvil_ecs::relationship::Relationship>::on_insert));
            on_discard_path
                .push(quote!(<Self as #anvil_ecs::relationship::Relationship>::on_discard));
        }
        if let Some(target) = self.relationship_target {
            on_discard_path
                .push(quote!(<Self as #anvil_ecs::relationship::RelationshipTarget>::on_discard));
            if target.linked_spawn {
                on_despawn_path.push(
                    quote!(<Self as #anvil_ecs::relationship::RelationshipTarget>::on_despawn),
                );
            }
        }

        let on_insert = hook_register_function_call(anvil_ecs, quote! {on_insert}, &on_insert_path);
        let on_discard =
            hook_register_function_call(anvil_ecs, quote! {on_discard}, &on_discard_path);
        let on_remove = hook_register_function_call(anvil_ecs, quote! {on_remove}, &on_remove_path);
        let on_despawn =
            hook_register_function_call(anvil_ecs, quote! {on_despawn}, &on_despawn_path);

        let requires = &self.requires;
        let mut register_required = Vec::with_capacity(self.requires.iter().len());
        if let Some(requires) = requires {
            for require in requires {
                let ident = &require.path;
                let constructor = match &require.func {
                    Some(func) => quote! { || { let x: #ident = (#func)().into(); x } },
                    None => quote! { <#ident as #FQDefault>::default },
                };
                register_required.push(quote! {
                    required_components.register_required::<#ident>(#constructor);
                });
            }
        }
        let additional_requires = &self.additional_requires;
        let struct_name = &ast.ident;
        ast.generics
            .make_where_clause()
            .predicates
            .push(parse_quote! { Self: #FQSend + #FQSync + 'static });
        let (impl_generics, type_generics, where_clause) = &ast.generics.split_for_impl();

        let required_component_docs = self.requires.map(|r| {
            let paths = r
                .iter()
                .map(|r| format!("[`{}`]", r.path.to_token_stream()))
                .collect::<Vec<_>>()
                .join(", ");
            let doc = format!("**Required Components**: {paths}. \n\n A component's Required Components are inserted whenever it is inserted. Note that this will also insert the required components _of_ the required components, recursively, in depth-first order.");
            quote! {
                #[doc = #doc]
            }
        });

        let mutable_type = relationship
            .is_some()
            .then_some(quote! { #anvil_ecs::component::Immutable })
            .unwrap_or(quote! { #anvil_ecs::component::Mutable });

        Ok(quote! {
            #required_component_docs
            impl #impl_generics #anvil_ecs::component::Component for #struct_name #type_generics #where_clause {
                const STORAGE_TYPE: #anvil_ecs::component::StorageType = #storage;
                type Mutability = #mutable_type;
                fn register_required_components(
                    _requiree: #anvil_ecs::component::ComponentId,
                    required_components: &mut #anvil_ecs::component::RequiredComponentsRegistrator,
                ) {
                    #(#register_required)*
                    #(#additional_requires)*
                }

                #on_insert
                #on_discard
                #on_remove
                #on_despawn
            }

            #relationship

            #relationship_target
        })
    }
    fn derive_relationship(
        &self,
        ast: &DeriveInput,
        anvil_ecs: &Path,
    ) -> Result<Option<TokenStream>> {
        let Some(relationship) = &self.relationship else {
            return Ok(None);
        };
        let Data::Struct(DataStruct {
            fields,
            struct_token,
            ..
        }) = &ast.data
        else {
            return Err(syn::Error::new(
                ast.span(),
                "Relationship can only be derived for structs.",
            ));
        };
        let field = relationship_field(fields, "Relationship", struct_token.span())?;

        let relationship_member = field.ident.clone().map_or(Member::from(0), Member::Named);

        let struct_name = &ast.ident;
        let (impl_generics, type_generics, where_clause) = &ast.generics.split_for_impl();

        let relationship_target = &relationship.relationship_target;

        Ok(Some(quote! {
            impl #impl_generics #anvil_ecs::relationship::Relationship for #struct_name #type_generics #where_clause {
                type RelationshipTarget = #relationship_target;

                #[inline(always)]
                fn get(&self) -> #anvil_ecs::entity::Entity {
                    self.#relationship_member
                }
            }
        }))
    }

    fn derive_relationship_target(
        &self,
        ast: &DeriveInput,
        anvil_ecs: &Path,
    ) -> Result<Option<TokenStream>> {
        let Some(relationship_target) = &self.relationship_target else {
            return Ok(None);
        };

        let Data::Struct(DataStruct {
            fields,
            struct_token,
            ..
        }) = &ast.data
        else {
            return Err(syn::Error::new(
                ast.span(),
                "RelationshipTarget can only be derived for structs.",
            ));
        };
        let field = relationship_field(fields, "RelationshipTarget", struct_token.span())?;

        let relationship_member = field.ident.clone().map_or(Member::from(0), Member::Named);

        let members = fields
            .members()
            .filter(|member| member != &relationship_member);

        let relationship = &relationship_target.relationship;
        let struct_name = &ast.ident;
        let (impl_generics, type_generics, where_clause) = &ast.generics.split_for_impl();
        let linked_spawn = relationship_target.linked_spawn;
        let fqdefault = FQDefault.into_token_stream();
        let alloc_vec = quote!(#anvil_ecs::__macro_exports::Vec);
        Ok(Some(quote! {
            impl #impl_generics #anvil_ecs::relationship::RelationshipTarget for #struct_name #type_generics #where_clause {
                const LINKED_SPAWN: bool = #linked_spawn;
                type Relationship = #relationship;

                #[inline]
                fn collection(&self) -> &#alloc_vec<#anvil_ecs::entity::Entity> {
                    &self.#relationship_member
                }

                #[inline]
                fn collection_mut_risky(&mut self) -> &mut #alloc_vec<#anvil_ecs::entity::Entity> {
                    &mut self.#relationship_member
                }

                #[inline]
                fn from_collection_risky(collection: #alloc_vec<#anvil_ecs::entity::Entity>) -> Self {
                    Self {
                        #(#members: #fqdefault::default(),)*
                        #relationship_member: collection
                    }
                }
            }
        }))
    }
}

const COMPONENT: &str = "component";
const REQUIRE: &str = "require";
const RELATIONSHIP: &str = "relationship";
const RELATIONSHIP_TARGET: &str = "relationship_target";

const ON_INSERT: &str = "on_insert";
const ON_DISCARD: &str = "on_discard";
const ON_REMOVE: &str = "on_remove";
const ON_DESPAWN: &str = "on_despawn";

fn parse_hook(
    input: syn::parse::ParseStream,
    default_hook_path: impl FnOnce() -> ExprPath,
) -> Result<ExprPath> {
    if input.peek(Token![=]) {
        input.parse::<Token![=]>()?;
        input.parse::<ExprPath>()
    } else {
        Ok(default_hook_path())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum StorageTy {
    Table,
}

struct Require {
    path: Path,
    func: Option<TokenStream>,
}

struct Relationship {
    relationship_target: Type,
}

struct RelationshipTarget {
    relationship: Type,
    linked_spawn: bool,
}

impl Parse for Require {
    fn parse(input: syn::parse::ParseStream) -> Result<Self> {
        let path = input.parse::<Path>()?;
        let func = if input.peek(Token![=]) {
            input.parse::<Token![=]>()?;
            let expr: Expr = input.parse()?;
            Some(quote!(|| #expr ))
        } else {
            None
        };
        Ok(Require { path, func })
    }
}

fn storage_path(ecs_path: &Path, ty: StorageTy) -> TokenStream {
    let storage_type = match ty {
        StorageTy::Table => Ident::new("Table", Span::call_site()),
    };

    quote! { #ecs_path::component::StorageType::#storage_type }
}

fn hook_register_function_call(
    ecs_path: &Path,
    hook: TokenStream,
    functions: &[TokenStream],
) -> TokenStream {
    let hook_function = match functions {
        [] => return TokenStream::new(),
        [single] => single.clone(),
        multiple => {
            quote! {
                |mut world: #ecs_path::world::DeferredWorld, context: #ecs_path::lifecycle::HookContext| {
                    #(#multiple(world.reborrow(), context.clone());)*
                }
            }
        }
    };
    quote! {
        fn #hook() -> #FQOption<#ecs_path::lifecycle::ComponentHook> {
            #FQOption::Some(#hook_function)
        }
    }
}

mod kw {
    syn::custom_keyword!(relationship_target);
    syn::custom_keyword!(relationship);
    syn::custom_keyword!(linked_spawn);
}

impl Parse for Relationship {
    fn parse(input: syn::parse::ParseStream) -> Result<Self> {
        let mut relationship_target: Option<Type> = None;

        while !input.is_empty() {
            let lookahead = input.lookahead1();
            if lookahead.peek(kw::relationship_target) {
                input.parse::<kw::relationship_target>()?;
                input.parse::<Token![=]>()?;
                relationship_target = Some(input.parse()?);
            } else {
                return Err(lookahead.error());
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(Relationship {
            relationship_target: relationship_target.ok_or_else(|| {
                syn::Error::new(input.span(), "Missing `relationship_target = X` attribute")
            })?,
        })
    }
}

impl Parse for RelationshipTarget {
    fn parse(input: syn::parse::ParseStream) -> Result<Self> {
        let mut relationship: Option<Type> = None;
        let mut linked_spawn: bool = false;

        while !input.is_empty() {
            let lookahead = input.lookahead1();
            if lookahead.peek(kw::linked_spawn) {
                input.parse::<kw::linked_spawn>()?;
                linked_spawn = true;
            } else if lookahead.peek(kw::relationship) {
                input.parse::<kw::relationship>()?;
                input.parse::<Token![=]>()?;
                relationship = Some(input.parse()?);
            } else {
                return Err(lookahead.error());
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(RelationshipTarget {
            relationship: relationship.ok_or_else(|| {
                syn::Error::new(input.span(), "Missing `relationship = X` attribute")
            })?,
            linked_spawn,
        })
    }
}

fn relationship_field<'a>(
    fields: &'a Fields,
    derive: &'static str,
    span: Span,
) -> Result<&'a Field> {
    match fields {
        Fields::Named(fields) if fields.named.len() == 1 => Ok(fields.named.first().unwrap()),
        Fields::Named(fields) => fields.named.iter().find(|field| {
            field
                .attrs
                .iter()
                .any(|attr| attr.path().is_ident(RELATIONSHIP))
        }).ok_or(syn::Error::new(
            span,
            format!("{derive} derive expected named structs with a single field or with a field annotated with #[relationship].")
        )),
        Fields::Unnamed(fields) if fields.unnamed.len() == 1 => Ok(fields.unnamed.first().unwrap()),
        Fields::Unnamed(fields) => fields.unnamed.iter().find(|field| {
                field
                    .attrs
                    .iter()
                    .any(|attr| attr.path().is_ident(RELATIONSHIP))
            })
            .ok_or(syn::Error::new(
                span,
                format!("{derive} derive expected unnamed structs with one field or with a field annotated with #[relationship]."),
            )),
        Fields::Unit => Err(syn::Error::new(
            span,
            format!("{derive} derive expected named or unnamed struct, found unit struct."),
        )),
    }
}
