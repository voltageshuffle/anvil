// The binding contract every shader shares (host side: gfx/gpu/bindless.rs).
//
// Set 0 is the one global bindless set. Textures are reached by the index the host stores in a push constant
// or a record (`TextureView::index`), samplers by an index into the immutable table. Every other resource is a
// buffer device address: a pointer (`T*`) in the push constants or in another buffer. There are no other
// bindings. Layout: scalar block layout, column-major matrices (`-matrix-layout-column-major`; `mul(M, v)` is the
// mathematical M·v, and the host's `Mat4`s upload as they are).
//
// Uniformity invariant: every bindless index used in one draw is the same for all invocations, so no
// `NonUniformResourceIndex` is needed. A future per-invocation index must use it.
//
// Depth textures sit in these arrays too: read with `.Load(...).r`, or sampled with `g_shadow_sampler`, whose
// comparison passes (1) when the reference is >= the stored depth (reverse Z: at or in front of the occluder) and
// filters the four texels' results bilinearly.
// 64-bit integers are not available (the device does not enable shaderInt64): an address is a pointer type.

[[vk::binding(0, 0)]] Texture2D g_tex2d[];
[[vk::binding(1, 0)]] Texture2DArray g_tex2d_array[];
[[vk::binding(2, 0)]] TextureCube g_tex_cube[];
[[vk::binding(3, 0)]] SamplerState g_samplers[33];
[[vk::binding(4, 0)]] SamplerComparisonState g_shadow_sampler;

// Index of the linear / linear, mip nearest, clamp-to-edge sampler (gfx::gpu::SAMPLER_LINEAR_CLAMP).
static const uint SAMPLER_LINEAR_CLAMP = 32;

uint2 dims2d(Texture2D t)
{
    uint w, h;
    t.GetDimensions(w, h);
    return uint2(w, h);
}

uint2 dims2d_array(Texture2DArray t)
{
    uint w, h, n;
    t.GetDimensions(w, h, n);
    return uint2(w, h);
}
