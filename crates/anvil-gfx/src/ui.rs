//! The engine's UI: absolutely positioned quads in physical pixels, collected by [`pass::UiCollector`]
//! and drawn by [`crate::ui_draw`] over the finished gamma frame. Every rect is
//! precomputed by the game; this module only lays out, batches, stacks and clips quads.
//!
//! Components ([`Node`], [`ImageNode`], [`BackgroundColor`], [`GlobalZIndex`], [`ZIndex`], [`UiTransform`];
//! [`Visibility`] is the scene's) are resolved by `layout` to screen rects ([`ComputedNode`]): absolute `Val::Px`
//! children, `Val::Percent` against the parent, `Auto` sizes from the children's extent plus padding (labels sized by
//! their text), children placed in the padded content box, right/bottom anchoring, one clip rect per `Overflow::Clip`
//! ancestor, `UiTransform` (translation/scale/rotation) about the node's centre, `Display::None` and
//! `Visibility::Hidden` hiding the subtree.
//!
//! Blending is gamma-space (see the crate doc): vertex colours are sRGB, textures sampled raw. The frame's final
//! `ui_to_linear` ramp covers the UI too.
//!
//! Draw order: the tree in depth-first spawn order, roots sorted by (`GlobalZIndex`, local `ZIndex`, [`UiSeq`]).
//! Spawn order is the explicit [`UiSeq`] counter, not the entity index (the entity free list is LIFO, so a rebuild
//! reuses freed indices in reverse). Nodes without a [`UiSeq`] sort before sequenced ones (key 0), tie-broken by
//! entity index; `Entity`'s own `Ord` never orders UI (its index half is bit-inverted, so it runs newest-first).
//! Batches break on texture, blend mode or scissor; each batch is one indexed quad range in the frame's vertex/index
//! buffers.
use crate::prelude::*;
use anvil_scene::assets::AssetId;

#[derive(Clone, Copy, PartialEq, Default)]
pub enum Val {
    #[default]
    Auto,
    Px(f32),
    Percent(f32),
}

impl Val {
    pub fn resolve(self, parent: f32) -> Option<f32> {
        match self {
            Val::Auto => None,
            Val::Px(v) => Some(v),
            Val::Percent(p) => Some(parent * p * 0.01),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Display {
    #[default]
    Flex,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Overflow {
    #[default]
    Visible,
    Clip,
}

#[derive(Clone, Copy, PartialEq, Default)]
pub struct UiRect {
    pub left: Val,
    pub top: Val,
    pub right: Val,
    pub bottom: Val,
}

impl UiRect {
    pub fn all(v: Val) -> Self {
        Self {
            left: v,
            top: v,
            right: v,
            bottom: v,
        }
    }
}

/// A UI node: an absolute rect in physical px under its parent's content box (its rect minus `padding`).
/// `Auto` width/height size to the children's extent plus padding; `right`/`bottom` anchor to the content
/// box's far edge when the matching size is `Auto` or the near edge is unset.
#[derive(Clone, PartialEq, Default)]
pub struct Node {
    pub display: Display,
    pub overflow: Overflow,
    pub left: Val,
    pub top: Val,
    pub right: Val,
    pub bottom: Val,
    pub width: Val,
    pub height: Val,
    pub padding: UiRect,
    pub border: UiRect,
}
impl anvil_ecs::component::Component for Node {
    fn register_required_components(
        _requiree: anvil_ecs::component::ComponentId,
        r: &mut anvil_ecs::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<Visibility>(<Visibility as ::core::default::Default>::default);
    }
}

/// A textured quad: `image` sampled over `rect` (texels of the image, any size including 1x1; `None` = the whole
/// texture), tinted `color` (sRGB).
#[derive(Clone, PartialEq)]
pub struct ImageNode {
    pub image: Handle<Image>,
    pub color: Color,
    pub rect: Option<Rect>,
}
anvil_ecs::components!(ImageNode);

impl Default for ImageNode {
    fn default() -> Self {
        Self {
            image: Handle::default(),
            color: Color::WHITE,
            rect: None,
        }
    }
}

impl ImageNode {
    pub fn new(image: Handle<Image>) -> Self {
        Self { image, ..default() }
    }
}

#[derive(Clone, Copy, PartialEq, Default)]
pub struct BackgroundColor(pub Color);
anvil_ecs::components!(BackgroundColor);

/// A vertical two-colour gradient (sRGB), top to bottom.
#[derive(Clone, Copy, PartialEq)]
pub struct BackgroundGradient {
    pub top: Color,
    pub bottom: Color,
}
anvil_ecs::components!(BackgroundGradient);

#[derive(Clone, Copy, PartialEq, Default)]
pub struct BorderColor(pub Color);
anvil_ecs::components!(BorderColor);

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct GlobalZIndex(pub i32);
anvil_ecs::components!(GlobalZIndex);

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct ZIndex(pub i32);
anvil_ecs::components!(ZIndex);

/// A node's spawn sequence, stamped from [`UiSeqCounter`] at spawn: the draw-order tie-break among siblings and roots.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct UiSeq(pub u64);
anvil_ecs::components!(UiSeq);

/// The global UI spawn-sequence counter: one increasing number per spawned node ([`UiSeq`]).
#[derive(Default)]
pub struct UiSeqCounter(pub u64);
anvil_ecs::resources!(UiSeqCounter);

impl UiSeqCounter {
    pub fn tick(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }
}

/// A 2D affine transform applied about the node's centre: pan (translation, px), zoom (scale) and
/// rotation (radians, magnitude at most 8192) — a pannable view, a dial, markers.
#[derive(Clone, Copy, PartialEq)]
pub struct UiTransform {
    pub translation: Vec2,
    pub scale: Vec2,
    pub rotation: f32,
}
anvil_ecs::components!(UiTransform);

impl Default for UiTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl UiTransform {
    pub const IDENTITY: Self = Self {
        translation: Vec2::ZERO,
        scale: Vec2::ONE,
        rotation: 0.0,
    };
    pub fn from_scale(s: Vec2) -> Self {
        Self {
            scale: s,
            ..Self::IDENTITY
        }
    }
    pub fn from_rotation(r: f32) -> Self {
        Self {
            rotation: r,
            ..Self::IDENTITY
        }
    }
    /// Rotation after scale as one 2x2; an unrotated transform skips the trigonometry.
    #[inline]
    fn linear(&self) -> Mat2 {
        let (sin, cos) = if self.rotation == 0.0 {
            (0.0, 1.0)
        } else {
            self.rotation.sin_cos()
        };
        Mat2::from_cols(
            Vec2::new(cos * self.scale.x, sin * self.scale.x),
            Vec2::new(-sin * self.scale.y, cos * self.scale.y),
        )
    }
    pub fn apply(&self, p: Vec2) -> Vec2 {
        self.linear() * p + self.translation
    }
}

/// A [`UiTransform`] about a pivot, resolved once per node (the sine and cosine are not recomputed per corner or
/// per descendant): `p -> pivot + linear * (p - pivot) + translation`.
#[derive(Clone, Copy)]
struct Xf {
    pivot: Vec2,
    linear: Mat2,
    translation: Vec2,
}

impl Xf {
    fn new(pivot: Vec2, t: &UiTransform) -> Self {
        Self {
            pivot,
            linear: t.linear(),
            translation: t.translation,
        }
    }

    #[inline]
    fn apply(&self, corners: &mut [Vec2; 4]) {
        for c in corners {
            *c = self.pivot + (self.linear * (*c - self.pivot) + self.translation);
        }
    }
}

/// The node's resolved screen quad (physical px), its clip rect and its draw key — written by
/// `layout`, read by the pass and by consumers that place against a laid-out node (anchored labels).
#[derive(Clone, Copy, PartialEq)]
pub struct ComputedNode {
    /// The node's axis-aligned bounds in screen px (after transforms); hit tests and sizing use it.
    pub rect: Rect,
    /// The quad's corners in screen px: top-left, top-right, bottom-right, bottom-left. Equal to
    /// `rect`'s corners unless a [`UiTransform`] rotates/scales it — the pass draws these, so
    /// rotated quads (links, a dial) keep their shape instead of their bounds.
    pub corners: [Vec2; 4],
    /// The clip rect from the nearest `Overflow::Clip` ancestor (screen px); the whole screen when none.
    pub clip: Rect,
    pub visible: bool,
    pub order: u32,
}
anvil_ecs::components!(ComputedNode);

impl ComputedNode {
    pub fn size(&self) -> Vec2 {
        self.rect.size()
    }
}

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            PostUpdate,
            layout.in_set(UiSystems::Layout).run_if(ui_dirty),
        )
        .init_default::<UiSeqCounter>();
    }
}

/// The UI layout set: consumers that project world positions into nodes run before it; consumers that
/// toggle roots run before [`UiSystems::Prepare`] (the collection boundary).
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum UiSystems {
    Layout,
    Prepare,
}
anvil_ecs::system_sets!(UiSystems { Layout, Prepare });

/// Whether `r` saw a removal since it last looked, and marks them all seen.
fn drain<T: Component>(r: &mut RemovedComponents<T>) -> bool {
    let any = !r.is_empty();
    r.clear();
    any
}

/// Whether any input of [`layout`] changed since the last evaluation: the window size, or a UI component
/// was added, mutated or removed. Layout is a pure function of these, so an unchanged tree keeps its
/// [`ComputedNode`]s. Every removal reader is drained (no short-circuit) so none replays next frame.
fn ui_dirty(
    window: Res<Window>,
    mut size: Local<UVec2>,
    changed: Query<
        (),
        Or<(
            Changed<Node>,
            Changed<ChildOf>,
            Changed<Visibility>,
            Changed<GlobalZIndex>,
            Changed<ZIndex>,
            Changed<UiSeq>,
            Changed<UiTransform>,
        )>,
    >,
    mut node: RemovedComponents<Node>,
    mut child_of: RemovedComponents<ChildOf>,
    mut global_z: RemovedComponents<GlobalZIndex>,
    mut z: RemovedComponents<ZIndex>,
    mut seq: RemovedComponents<UiSeq>,
    mut xf: RemovedComponents<UiTransform>,
) -> bool {
    let removed = drain(&mut node)
        | drain(&mut child_of)
        | drain(&mut global_z)
        | drain(&mut z)
        | drain(&mut seq)
        | drain(&mut xf);
    let resized = *size != window.physical_size();
    *size = window.physical_size();
    resized || removed || changed.iter().next().is_some()
}

/// Resolves every [`Node`] tree to screen rects, clips and draw order. Roots are entities with a
/// [`Node`] and no parent [`Node`]; the screen size comes from the window.
fn layout(
    window: Res<Window>,
    roots: Query<Entity, (With<Node>, Without<ChildOf>)>,
    nodes: Query<(
        &Node,
        Option<&ChildOf>,
        Option<&Children>,
        Option<&Visibility>,
        Option<&GlobalZIndex>,
        Option<&ZIndex>,
        Option<&UiSeq>,
        Option<&UiTransform>,
    )>,
    mut computed: Query<&mut ComputedNode>,
    mut commands: Commands,
    mut scratch: Local<Vec<(Entity, i32, i32, u64)>>,
) {
    let win = &*window;
    let screen = win.physical_size().as_vec2();
    let full = Rect::new(0.0, 0.0, screen.x, screen.y);
    // Roots sorted by (global z, local z, spawn sequence) — the window stack.
    scratch.clear();
    scratch.extend(roots.iter().filter_map(|e| {
        let (_, _, _, _, gz, z, seq, _) = nodes.get(e).ok()?;
        Some((
            e,
            gz.map_or(0, |g| g.0),
            z.map_or(0, |z| z.0),
            seq.map_or(0, |s| s.0),
        ))
    }));
    scratch.sort_unstable_by_key(|&(e, g, z, seq)| (g, z, seq, e.index().index()));
    let mut order = 0u32;
    // The roots stay at the bottom of the scratch; each tree's children stack above them.
    for i in 0..scratch.len() {
        let root = scratch[i].0;
        resolve(
            root,
            Vec2::ZERO,
            screen,
            full,
            true,
            None,
            &nodes,
            &mut computed,
            &mut commands,
            &mut order,
            &mut scratch,
        );
    }
    scratch.clear();
}

/// Resolves one node and its children. `origin` is the parent's top-left (screen px), `parent` the
/// parent's size, `clip` the inherited clip rect, `visible` the inherited visibility, `xf` the
/// inherited centre-transform (applied about this node's centre).
fn resolve(
    e: Entity,
    origin: Vec2,
    parent: Vec2,
    clip: Rect,
    visible: bool,
    xf: Option<Xf>,
    nodes: &Query<(
        &Node,
        Option<&ChildOf>,
        Option<&Children>,
        Option<&Visibility>,
        Option<&GlobalZIndex>,
        Option<&ZIndex>,
        Option<&UiSeq>,
        Option<&UiTransform>,
    )>,
    computed: &mut Query<&mut ComputedNode>,
    commands: &mut Commands,
    order: &mut u32,
    scratch: &mut Vec<(Entity, i32, i32, u64)>,
) {
    let Ok((node, _, children, vis, _, _, _, own_xf)) = nodes.get(e) else {
        return;
    };
    let shown = visible && node.display != Display::None && vis != Some(&Visibility::Hidden);
    // Size: explicit, or the children's extent + padding (computed below for Auto). Children lay out inside the
    // content box (the rect minus padding): their left/top offset from its top-left, right/bottom anchor to its
    // bottom-right, and percentages resolve against its size.
    let pad = |v: Val| v.resolve(parent.x).unwrap_or(0.0);
    let pad_y = |v: Val| v.resolve(parent.y).unwrap_or(0.0);
    let pl = pad(node.padding.left);
    let pt = pad_y(node.padding.top);
    let pr = pad(node.padding.right);
    let pb = pad_y(node.padding.bottom);
    // Children's natural extent for Auto sizing: resolve them first with a provisional rect.
    let mut content = Vec2::ZERO;
    if (node.width == Val::Auto || node.height == Val::Auto)
        && let Some(kids) = children
    {
        // An Auto box has no content size yet: the children's percentages resolve against the space it can
        // take, the parent's minus this node's padding.
        let avail = Vec2::new(parent.x - pl - pr, parent.y - pt - pb);
        for k in kids.iter() {
            if let Ok((kn, _, _, _, _, _, _, _)) = nodes.get(k) {
                if kn.display == Display::None {
                    continue;
                }
                let kx = kn.left.resolve(avail.x).unwrap_or(0.0);
                let ky = kn.top.resolve(avail.y).unwrap_or(0.0);
                let kw = kn.width.resolve(avail.x).unwrap_or(0.0);
                let kh = kn.height.resolve(avail.y).unwrap_or(0.0);
                content.x = content.x.max(kx + kw);
                content.y = content.y.max(ky + kh);
            }
        }
    }
    let w = node.width.resolve(parent.x).unwrap_or(content.x + pl + pr);
    let h = node.height.resolve(parent.y).unwrap_or(content.y + pt + pb);
    // Position: left/top, or right/bottom anchoring.
    let x = node
        .left
        .resolve(parent.x)
        .unwrap_or_else(|| parent.x - w - node.right.resolve(parent.x).unwrap_or(0.0));
    let y = node
        .top
        .resolve(parent.y)
        .unwrap_or_else(|| parent.y - h - node.bottom.resolve(parent.y).unwrap_or(0.0));
    let rect = Rect::new(
        origin.x + x,
        origin.y + y,
        origin.x + x + w,
        origin.y + y + h,
    );
    // This node's transform (about its centre), composed with the inherited one. The layout rect stays
    // untransformed (children anchor against it, hit tests read it); only the drawn corners rotate.
    let centre = rect.center();
    let mut corners = [
        rect.min,
        Vec2::new(rect.max.x, rect.min.y),
        rect.max,
        Vec2::new(rect.min.x, rect.max.y),
    ];
    let own = own_xf.map(|t| Xf::new(centre, t));
    if let Some(x) = own {
        x.apply(&mut corners);
    }
    if let Some(x) = xf {
        x.apply(&mut corners);
    }
    // Clip rects follow the drawn bounds only for a rotated node itself; descendants keep the
    // untransformed layout clip so their scissors don't shrink to a rotated node's bounds.
    let my_clip = if node.overflow == Overflow::Clip {
        intersect(clip, rect)
    } else {
        clip
    };
    let key = *order;
    *order += 1;
    let cn = ComputedNode {
        rect,
        corners,
        clip: my_clip,
        visible: shown,
        order: key,
    };
    if let Ok(mut c) = computed.get_mut(e) {
        // Unchanged results keep their change tick, so the collector reuses its quads.
        c.set_if_neq(cn);
    } else {
        commands.entity(e).put(cn);
    }
    if let Some(kids) = children {
        // Siblings with a local ZIndex sort by it; the rest keep spawn sequence. The shared scratch holds this
        // node's children above its ancestors' (which stay below `start`).
        let start = scratch.len();
        scratch.extend(kids.iter().filter_map(|k| {
            let (_, _, _, _, _, z, seq, _) = nodes.get(k).ok()?;
            Some((k, 0, z.map_or(0, |z| z.0), seq.map_or(0, |s| s.0)))
        }));
        scratch[start..].sort_unstable_by_key(|&(k, g, z, seq)| (g, z, seq, k.index().index()));
        let pass_xf = own.or(xf);
        let inner_min = rect.min + Vec2::new(pl, pt);
        let inner_size = (rect.size() - Vec2::new(pl + pr, pt + pb)).max(Vec2::ZERO);
        for i in start..scratch.len() {
            let k = scratch[i].0;
            resolve(
                k, inner_min, inner_size, my_clip, shown, pass_xf, nodes, computed, commands,
                order, scratch,
            );
        }
        scratch.truncate(start);
    }
}

fn intersect(a: Rect, b: Rect) -> Rect {
    let mn = a.min.max(b.min);
    let mx = a.max.min(b.max);
    Rect::new(mn.x, mn.y, mx.x.max(mn.x), mx.y.max(mn.y))
}

pub mod pass {
    use super::*;

    /// One extracted quad: screen corners, uv rect, sRGB colour, blend/gradient kind, scissor, draw order.
    #[derive(Clone, Copy)]
    pub struct UiQuad {
        /// Screen corners: top-left, top-right, bottom-right, bottom-left (rotated quads keep shape).
        pub corners: [Vec2; 4],
        /// The sampled rect: texels of `image` when `texels`, else normalised.
        pub uv: Rect,
        pub texels: bool,
        pub color: [f32; 4],
        /// `None` for the untextured kinds and for a gradient (which never reads a texture).
        pub image: Option<AssetId<Image>>,
        pub kind: QuadKind,
        /// The clip as a non-empty integer scissor `[x, y, width, height]` in the target: each endpoint is
        /// clamped to the viewport on its own, then truncated to a pixel.
        pub scissor: [u32; 4],
        /// The node's draw order shifted left 3, plus the quad's index within the node (at most 8 quads each):
        /// unique, so an unstable sort keeps the draw order.
        pub order: u32,
        pub bottom: [f32; 4],
        /// Mask texture + its screen-space span (kind == Masked).
        pub mask: Option<AssetId<Image>>,
        pub mask_rect: Rect,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum QuadKind {
        Over,
        Additive,
        Masked,
        Gradient,
    }

    /// The edge width of a [`BorderColor`] node's border quads, px.
    const BORDER_PX: f32 = 2.0;

    /// The collected quads, reused by [`UiCollector::collect`] while its inputs are unchanged. Feed one
    /// `ExtractedUi` from one collector.
    #[derive(Default)]
    pub struct ExtractedUi {
        /// The quads in query order (not draw order; they are large, so they are never moved). Every quad
        /// has a non-empty scissor.
        pub quads: Vec<UiQuad>,
        /// Indices into `quads` in draw order (ascending [`UiQuad::order`]).
        pub draw: Vec<u32>,
        /// The UI target's physical size the quads were collected for.
        pub viewport: Vec2,
        layout_size: Vec2,
        /// `quads` and `draw` are the collection of `viewport` / `layout_size`.
        valid: bool,
        /// Bumped on every rebuild of `quads` / `draw`: [`UiFrame`](crate::ui_draw::UiFrame) rebuilds its
        /// vertex stream only when this moved.
        pub revision: u64,
        keys: Vec<u64>,
        scratch: Vec<u64>,
    }
    anvil_ecs::resources!(ExtractedUi);

    /// Sorts `keys` by their high 32 bits (the quad's draw order; the low half carries the quad index): an LSD
    /// radix sort of 11-bit digits with as many passes as the largest order needs, a comparison sort when there
    /// are few keys. `scratch` is the ping-pong buffer; the result is in `keys`.
    fn sort_by_order(keys: &mut Vec<u64>, scratch: &mut Vec<u64>) {
        const DIGIT: u32 = 11;
        let n = keys.len();
        if keys.is_sorted() {
            return;
        }
        if n < 512 {
            keys.sort_unstable();
            return;
        }
        let bits = 32 - ((keys.iter().fold(0, |a, &k| a | k) >> 32) as u32).leading_zeros();
        scratch.clear();
        scratch.resize(n, 0);
        let mut shift = 32;
        while shift < 32 + bits {
            let mut next = [0u32; 1 << DIGIT];
            for &k in keys.iter() {
                next[(k >> shift) as usize & ((1 << DIGIT) - 1)] += 1;
            }
            let mut sum = 0;
            for c in &mut next {
                let count = *c;
                *c = sum;
                sum += count;
            }
            for &k in keys.iter() {
                let slot = &mut next[(k >> shift) as usize & ((1 << DIGIT) - 1)];
                scratch[*slot as usize] = k;
                *slot += 1;
            }
            core::mem::swap(keys, scratch);
            shift += DIGIT;
        }
    }

    /// The scissor rectangle `[x, y, width, height]` of `clip` in a `viewport`, `None` when it covers no pixel.
    /// Each endpoint is clamped to the viewport on its own, then truncated to a pixel.
    fn scissor(clip: Rect, viewport: Vec2) -> Option<[u32; 4]> {
        let x0 = clip.min.x.max(0.0).min(viewport.x) as u32;
        let y0 = clip.min.y.max(0.0).min(viewport.y) as u32;
        let x1 = clip.max.x.max(0.0).min(viewport.x) as u32;
        let y1 = clip.max.y.max(0.0).min(viewport.y) as u32;
        (x1 > x0 && y1 > y0).then(|| [x0, y0, x1 - x0, y1 - y0])
    }

    anvil_ecs::system_param! {
    /// The one-world UI collector (the gfx layer's extract): reads the main world's UI entities
    /// directly after `super::layout` has resolved them. It runs every frame: each call consumes the
    /// change ticks and removal events of everything a quad is built from ([`ComputedNode`] and the visual
    /// components), so a frame in which none changed (and the sizes match) keeps the previous collection.
    pub struct UiCollector<'w, 's> {
        nodes: Query<
            'w,
            's,
            (
                &'static ComputedNode,
                Option<&'static ImageNode>,
                Option<&'static BackgroundColor>,
                Option<&'static BackgroundGradient>,
                Option<&'static BorderColor>,
                Option<&'static UiMaterialQuad>,
            ),
        >,
        changed: Query<
            'w,
            's,
            (),
            Or<(
                Changed<ComputedNode>,
                Changed<ImageNode>,
                Changed<BackgroundColor>,
                Changed<BackgroundGradient>,
                Changed<BorderColor>,
                Changed<UiMaterialQuad>,
            )>,
        >,
        removed_node: RemovedComponents<'w, 's, ComputedNode>,
        removed_image: RemovedComponents<'w, 's, ImageNode>,
        removed_bg: RemovedComponents<'w, 's, BackgroundColor>,
        removed_gradient: RemovedComponents<'w, 's, BackgroundGradient>,
        removed_border: RemovedComponents<'w, 's, BorderColor>,
        removed_material: RemovedComponents<'w, 's, UiMaterialQuad>,
    }
    }

    impl UiCollector<'_, '_> {
        /// Collects the quads into `out`, returning whether they were rebuilt (false: `out` still holds the
        /// previous collection, nothing changed). `viewport` is the UI target's physical size: the layout ran
        /// against the primary window (`layout_size`), so every quad is rescaled when the target differs
        /// (the gfx scene window). Nodes that are hidden, empty or whose clip covers no pixel add no quad. A
        /// kept `out` allocates nothing in steady state.
        pub fn collect(
            &mut self,
            viewport: Vec2,
            layout_size: Vec2,
            out: &mut ExtractedUi,
        ) -> bool {
            // Every reader is drained (no short-circuit) so none replays next frame.
            let removed = drain(&mut self.removed_node)
                | drain(&mut self.removed_image)
                | drain(&mut self.removed_bg)
                | drain(&mut self.removed_gradient)
                | drain(&mut self.removed_border)
                | drain(&mut self.removed_material);
            let dirty = removed | self.changed.iter().next().is_some();
            if out.valid && !dirty && out.viewport == viewport && out.layout_size == layout_size {
                return false;
            }
            out.viewport = viewport;
            out.layout_size = layout_size;
            out.valid = true;
            out.revision += 1;
            let scale = (viewport != layout_size && layout_size.x > 0.0 && layout_size.y > 0.0)
                .then(|| viewport / layout_size);
            out.quads.clear();
            for (cn, img, bg, grad, border, mat) in self.nodes.iter() {
                if !cn.visible || cn.rect.width() <= 0.0 || cn.rect.height() <= 0.0 {
                    continue;
                }
                let clip = match scale {
                    Some(s) => Rect {
                        min: cn.clip.min * s,
                        max: cn.clip.max * s,
                    },
                    None => cn.clip,
                };
                let Some(sc) = scissor(clip, viewport) else {
                    continue;
                };
                let start = out.quads.len();
                push_node(&mut out.quads, cn, sc, img, bg, grad, border, mat);
                for (i, q) in out.quads[start..].iter_mut().enumerate() {
                    q.order = q.order << 3 | i as u32;
                }
            }
            if let Some(s) = scale {
                for q in &mut out.quads {
                    for c in &mut q.corners {
                        *c *= s;
                    }
                }
            }
            let ExtractedUi {
                quads,
                draw,
                keys,
                scratch,
                ..
            } = out;
            keys.clear();
            keys.extend(
                quads
                    .iter()
                    .enumerate()
                    .map(|(i, q)| (q.order as u64) << 32 | i as u64),
            );
            sort_by_order(keys, scratch);
            draw.clear();
            draw.extend(keys.iter().map(|&k| k as u32));
            true
        }
    }

    /// Pushes the quads of one visible, non-empty node (`sc`: its scissor).
    #[allow(
        clippy::too_many_arguments,
        reason = "hot quad emitter; passing flat values beats a context struct"
    )]
    fn push_node(
        quads: &mut Vec<UiQuad>,
        cn: &ComputedNode,
        sc: [u32; 4],
        img: Option<&ImageNode>,
        bg: Option<&BackgroundColor>,
        grad: Option<&BackgroundGradient>,
        border: Option<&BorderColor>,
        mat: Option<&UiMaterialQuad>,
    ) {
        const UNIT: Rect = Rect {
            min: Vec2::new(0.0, 0.0),
            max: Vec2::new(1.0, 1.0),
        };
        if let Some(m) = mat {
            quads.push(UiQuad {
                corners: cn.corners,
                uv: m.uv,
                texels: m.uv.width() > 1.0 || m.uv.height() > 1.0,
                color: m.color.to_srgba().to_f32_array(),
                image: (m.kind != QuadKind::Gradient).then(|| m.image.id()),
                kind: m.kind,
                scissor: sc,
                order: cn.order,
                bottom: [0.0; 4],
                mask: m.mask.as_ref().map(|h| h.id()),
                mask_rect: m.mask_rect,
            });
            return;
        }
        if let Some(g) = grad {
            quads.push(UiQuad {
                corners: cn.corners,
                uv: UNIT,
                texels: false,
                color: g.top.to_srgba().to_f32_array(),
                image: None,
                kind: QuadKind::Gradient,
                scissor: sc,
                order: cn.order,
                bottom: g.bottom.to_srgba().to_f32_array(),
                mask: None,
                mask_rect: Rect::default(),
            });
        }
        if let Some(bg) = bg {
            let c = bg.0.to_srgba();
            if c.alpha > 0.0 {
                quads.push(UiQuad {
                    corners: cn.corners,
                    uv: UNIT,
                    texels: false,
                    color: c.to_f32_array(),
                    image: None,
                    kind: QuadKind::Gradient,
                    scissor: sc,
                    order: cn.order,
                    bottom: c.to_f32_array(),
                    mask: None,
                    mask_rect: Rect::default(),
                });
            }
        }
        if let Some(img) = img {
            quads.push(UiQuad {
                corners: cn.corners,
                uv: img.rect.unwrap_or(UNIT),
                texels: img.rect.is_some(),
                color: img.color.to_srgba().to_f32_array(),
                image: Some(img.image.id()),
                kind: QuadKind::Over,
                scissor: sc,
                order: cn.order,
                bottom: [0.0; 4],
                mask: None,
                mask_rect: Rect::default(),
            });
        }
        if let Some(b) = border {
            // A `BorderColor` node draws four edge quads of `BORDER_PX`.
            let c = b.0.to_srgba().to_f32_array();
            if c[3] > 0.0 {
                let r = cn.rect;
                let bw = BORDER_PX;
                for edge in [
                    Rect::new(r.min.x, r.min.y, r.max.x, r.min.y + bw),
                    Rect::new(r.min.x, r.max.y - bw, r.max.x, r.max.y),
                    Rect::new(r.min.x, r.min.y, r.min.x + bw, r.max.y),
                    Rect::new(r.max.x - bw, r.min.y, r.max.x, r.max.y),
                ] {
                    quads.push(UiQuad {
                        corners: [
                            edge.min,
                            Vec2::new(edge.max.x, edge.min.y),
                            edge.max,
                            Vec2::new(edge.min.x, edge.max.y),
                        ],
                        uv: UNIT,
                        texels: false,
                        color: c,
                        image: None,
                        kind: QuadKind::Gradient,
                        scissor: sc,
                        order: cn.order,
                        bottom: c,
                        mask: None,
                        mask_rect: Rect::default(),
                    });
                }
            }
        }
    }

    /// A quad drawn with an image (and optionally a mask) instead of a flat or gradient fill. `uv` is
    /// normalised, or in texels when either extent exceeds 1 (a 1x1 texel rect is ambiguous: use [`ImageNode`]).
    #[derive(Clone)]
    pub struct UiMaterialQuad {
        pub image: Handle<Image>,
        pub color: Color,
        pub uv: Rect,
        pub kind: QuadKind,
        pub mask: Option<Handle<Image>>,
        pub mask_rect: Rect,
    }
    anvil_ecs::components!(UiMaterialQuad);
}
