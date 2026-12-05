//! The engine's UI: absolutely positioned quads in physical pixels, collected by [`pass::collect_ui`]
//! and drawn by [`crate::ui_draw`] over the finished gamma frame. Every rect is
//! precomputed by the game; this module only lays out, batches, stacks and clips quads.
//!
//! Components are named after a retained-mode UI's ([`Node`], [`ImageNode`], [`BackgroundColor`], [`GlobalZIndex`], [`ZIndex`],
//! [`UiTransform`]; [`Visibility`] is the scene's); `layout` resolves them to screen rects ([`ComputedNode`]) with the
//! engine's rules: absolute `Val::Px` children, `Val::Percent` against the parent, `Auto` sizes from the children's
//! extent plus padding (the ground loot labels), right/bottom anchoring, one clip rect per `Overflow::clip` ancestor,
//! `UiTransform` (translation/scale/rotation) about the node's centre, `Display::None` and `Visibility::Hidden`
//! hiding the subtree.
//!
//! Blending is gamma-space (the engine's UNORM back buffer): vertex colours are sRGB, and every
//! texture is the engine's UNORM texture, sampled raw, so the texel is the stored gamma byte —
//! the engine's colour × texel product, no decode/re-encode anywhere. The frame's final
//! `ui_to_linear` ramp covers the UI too.
//!
//! Draw order: the tree in depth-first spawn order, roots sorted by (`GlobalZIndex`, local `ZIndex`,
//! [`UiSeq`]) — the engine's window stack. "Spawn order" is the explicit [`UiSeq`] counter stamped
//! at spawn, NOT the entity index: the entity free list is LIFO, so a rebuild reuses freed
//! indices in reverse and index order flips. Nodes without a [`UiSeq`] sort before sequenced ones
//! (key 0), tie-broken by entity index; `Entity`'s own `Ord` never orders UI (it compares the raw
//! bits, whose index half is bit-inverted by `NonMaxU32`, so it runs newest-first). Batches break on
//! texture or blend mode; each batch is one indexed quad range in the frame's vertex/index buffers.
use crate::prelude::*;
use anvil_scene::assets::AssetId;

#[derive(Clone, Copy, Debug, PartialEq, Default)]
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PositionType {
    #[default]
    Absolute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Display {
    #[default]
    Flex,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Overflow {
    #[default]
    Visible,
    Clip,
}

impl Overflow {
    pub fn clip() -> Self {
        Overflow::Clip
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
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

/// A UI node: an absolute rect in physical px under its parent. `Auto` width/height size to the
/// children's extent plus padding; `right`/`bottom` anchor to the parent's far edge when the
/// matching size is `Auto` or the near edge is unset.
#[derive(Component, Clone, Debug, PartialEq)]
#[require(Visibility)]
pub struct Node {
    pub position_type: PositionType,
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

impl Default for Node {
    fn default() -> Self {
        Self {
            position_type: PositionType::Absolute,
            display: Display::Flex,
            overflow: Overflow::Visible,
            left: Val::Auto,
            top: Val::Auto,
            right: Val::Auto,
            bottom: Val::Auto,
            width: Val::Auto,
            height: Val::Auto,
            padding: UiRect::default(),
            border: UiRect::default(),
        }
    }
}

/// A textured quad: `image` sampled over `rect` (texture px; `None` = the whole texture), tinted
/// `color` (sRGB).
#[derive(Component, Clone, Debug, PartialEq)]
pub struct ImageNode {
    pub image: Handle<Image>,
    pub color: Color,
    pub rect: Option<Rect>,
}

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
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Default)]
pub struct BackgroundColor(pub Color);

/// A vertical two-colour gradient (sRGB), top to bottom — the ground loot labels' background.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct BackgroundGradient {
    pub top: Color,
    pub bottom: Color,
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Default)]
pub struct BorderColor(pub Color);

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GlobalZIndex(pub i32);

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ZIndex(pub i32);

/// A node's spawn sequence, stamped from [`UiSeqCounter`] at spawn: the draw-order tie-break
/// among siblings and roots. The entity index is NOT spawn order — the ECS's LIFO free list hands
/// a rebuild the freed indices in reverse.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiSeq(pub u64);

/// The global UI spawn-sequence counter: one monotonically increasing number per spawned node
/// ([`UiSeq`]). Global order is enough for the sibling tie-break: parents always spawn before
/// their children and earlier siblings before later ones. Lives here (not in the game's UI layer, which
/// depends on this crate); the kit threads it through [`UiSeq`]-stamping spawn helpers.
#[derive(Resource, Default)]
pub struct UiSeqCounter(pub u64);

impl UiSeqCounter {
    pub fn tick(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }
}

/// A 2D affine transform applied about the node's centre: pan (translation, px), zoom (scale) and
/// rotation (radians) — a pannable map, a compass, markers.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct UiTransform {
    pub translation: Vec2,
    pub scale: Vec2,
    pub rotation: f32,
}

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
    pub fn from_translation(t: Vec2) -> Self {
        Self {
            translation: t,
            ..Self::IDENTITY
        }
    }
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
    pub fn apply(&self, p: Vec2) -> Vec2 {
        let (sin, cos) = self.rotation.sin_cos();
        let s = p * self.scale;
        Vec2::new(s.x * cos - s.y * sin, s.x * sin + s.y * cos) + self.translation
    }
}

/// The node's resolved screen quad (physical px), its clip rect and its draw key — written by
/// `layout`, read by the pass and by consumers that place against a laid-out node (loot labels).
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct ComputedNode {
    /// The node's axis-aligned bounds in screen px (after transforms); hit tests and sizing use it.
    pub rect: Rect,
    /// The quad's corners in screen px: top-left, top-right, bottom-right, bottom-left. Equal to
    /// `rect`'s corners unless a [`UiTransform`] rotates/scales it — the pass draws these, so
    /// rotated quads (map links, a compass) keep their shape instead of their bounds.
    pub corners: [Vec2; 4],
    /// The clip rect from the nearest `Overflow::Clip` ancestor (screen px); the whole screen when none.
    pub clip: Rect,
    pub visible: bool,
    pub order: u32,
}

impl ComputedNode {
    pub fn size(&self) -> Vec2 {
        self.rect.size()
    }
}

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostUpdate, layout.in_set(UiSystems::Layout))
            .init_default::<UiSeqCounter>();
    }
}

/// The UI layout set: consumers that project world positions into nodes run before it; consumers that
/// toggle roots run before [`UiSystems::Prepare`] (the collection boundary).
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum UiSystems {
    Layout,
    Prepare,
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
    scratch.sort_by_key(|&(e, g, z, seq)| (g, z, seq, e.index().index()));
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
#[allow(clippy::too_many_arguments)]
fn resolve(
    e: Entity,
    origin: Vec2,
    parent: Vec2,
    clip: Rect,
    visible: bool,
    xf: Option<(Vec2, &UiTransform)>,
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
    // Size: explicit, or the children's extent + padding (computed below for Auto).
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
        for k in kids.iter() {
            if let Ok((kn, _, _, _, _, _, _, _)) = nodes.get(k) {
                if kn.display == Display::None {
                    continue;
                }
                let kx = kn.left.resolve(parent.x).unwrap_or(0.0);
                let ky = kn.top.resolve(parent.y).unwrap_or(0.0);
                let kw = kn.width.resolve(parent.x).unwrap_or(0.0);
                let kh = kn.height.resolve(parent.y).unwrap_or(0.0);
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
    // This node's transform (about its centre), composed with the inherited one. The LAYOUT rect
    // stays untransformed — children anchor against it and hit tests read it, like a retained-mode UI's
    // ComputedNode; only the drawn quad (corners) rotates.
    let centre = rect.center();
    let mut corners = [
        rect.min,
        Vec2::new(rect.max.x, rect.min.y),
        rect.max,
        Vec2::new(rect.min.x, rect.max.y),
    ];
    if let Some(t) = own_xf {
        for c in &mut corners {
            *c = centre + t.apply(*c - centre);
        }
    }
    if let Some((pc, t)) = xf {
        for c in &mut corners {
            *c = pc + t.apply(*c - pc);
        }
    }
    // Clip rects follow the drawn bounds only for a rotated node itself; descendants keep the
    // untransformed layout clip so their scissors don't shrink to a rotated link's bounds.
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
        *c = cn;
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
        scratch[start..].sort_by_key(|&(k, g, z, seq)| (g, z, seq, k.index().index()));
        let child_xf = own_xf.map(|t| (centre, t));
        let pass_xf = child_xf.or(xf);
        for i in start..scratch.len() {
            let k = scratch[i].0;
            resolve(
                k,
                rect.min,
                rect.size(),
                my_clip,
                shown,
                pass_xf,
                nodes,
                computed,
                commands,
                order,
                scratch,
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

    /// One extracted quad: screen corners, uv rect, sRGB colour, blend/gradient kind, clip, draw order.
    #[derive(Clone, Copy, Debug)]
    pub struct UiQuad {
        /// Screen corners: top-left, top-right, bottom-right, bottom-left (rotated quads keep shape).
        pub corners: [Vec2; 4],
        pub uv: Rect,
        pub color: [f32; 4],
        pub image: Option<AssetId<Image>>,
        pub kind: QuadKind,
        pub clip: Rect,
        pub order: u32,
        pub bottom: [f32; 4],
        /// Mask texture + its uv rect (kind == Masked).
        pub mask: Option<AssetId<Image>>,
        pub mask_rect: Rect,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum QuadKind {
        Over,
        Additive,
        Masked,
        Gradient,
    }

    #[derive(Resource, Default)]
    pub struct ExtractedUi {
        pub quads: Vec<UiQuad>,
    }

    /// The one-world UI collector (the gfx layer's extract): reads the main world's UI entities
    /// directly after `super::layout` has resolved them.
    /// `viewport` is the UI target's physical size: the layout ran against the primary window, so
    /// every quad is rescaled when the target differs (the gfx scene window).
    pub fn collect_ui(
        nodes: &Query<(
            &ComputedNode,
            Option<&ImageNode>,
            Option<&BackgroundColor>,
            Option<&BackgroundGradient>,
            Option<&BorderColor>,
            Option<&UiMaterialQuad>,
        )>,
        viewport: Vec2,
        layout_size: Vec2,
    ) -> ExtractedUi {
        let mut out = ExtractedUi::default();
        for (cn, img, bg, grad, border, mat) in nodes.iter() {
            push_node(&mut out.quads, cn, img, bg, grad, border, mat);
        }
        if viewport != layout_size && layout_size.x > 0.0 && layout_size.y > 0.0 {
            let s = viewport / layout_size;
            for q in &mut out.quads {
                for c in &mut q.corners {
                    *c *= s;
                }
                q.clip = Rect::new(
                    q.clip.min.x * s.x,
                    q.clip.min.y * s.y,
                    q.clip.max.x * s.x,
                    q.clip.max.y * s.y,
                );
            }
        }
        out.quads.sort_by_key(|q| q.order);
        out
    }

    fn push_node(
        quads: &mut Vec<UiQuad>,
        cn: &ComputedNode,
        img: Option<&ImageNode>,
        bg: Option<&BackgroundColor>,
        grad: Option<&BackgroundGradient>,
        border: Option<&BorderColor>,
        mat: Option<&UiMaterialQuad>,
    ) {
        if !cn.visible || cn.rect.width() <= 0.0 || cn.rect.height() <= 0.0 {
            return;
        }
        if let Some(m) = mat {
            quads.push(UiQuad {
                corners: cn.corners,
                uv: m.uv,
                color: m.color.to_srgba().to_f32_array(),
                image: Some(m.image.id()),
                kind: m.kind,
                clip: cn.clip,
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
                uv: Rect::new(0.0, 0.0, 1.0, 1.0),
                color: g.top.to_srgba().to_f32_array(),
                image: None,
                kind: QuadKind::Gradient,
                clip: cn.clip,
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
                    uv: Rect::new(0.0, 0.0, 1.0, 1.0),
                    color: c.to_f32_array(),
                    image: None,
                    kind: QuadKind::Gradient,
                    clip: cn.clip,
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
                uv: img.rect.unwrap_or(Rect::new(0.0, 0.0, 1.0, 1.0)),
                color: img.color.to_srgba().to_f32_array(),
                image: Some(img.image.id()),
                kind: QuadKind::Over,
                clip: cn.clip,
                order: cn.order,
                bottom: [0.0; 4],
                mask: None,
                mask_rect: Rect::default(),
            });
        }
        if let Some(b) = border {
            // Border pieces are spawned as separate quads by the kit; BorderColor on a node with
            // a `border` draws four edge quads.
            let c = b.0.to_srgba().to_f32_array();
            if c[3] > 0.0 {
                let r = cn.rect;
                let bw = 2.0; // the apply window's mark border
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
                        uv: Rect::new(0.0, 0.0, 1.0, 1.0),
                        color: c,
                        image: None,
                        kind: QuadKind::Gradient,
                        clip: cn.clip,
                        order: cn.order,
                        bottom: c,
                        mask: None,
                        mask_rect: Rect::default(),
                    });
                }
            }
        }
    }

    #[derive(Component, Clone, Debug)]
    pub struct UiMaterialQuad {
        pub image: Handle<Image>,
        pub color: Color,
        pub uv: Rect,
        pub kind: QuadKind,
        pub mask: Option<Handle<Image>>,
        pub mask_rect: Rect,
    }
}
