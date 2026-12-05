import anvil_bindless;

struct UiPush
{
    // Physical viewport size (px) in xy.
    float4 viewport;
    uint tex;
    uint mask;
    uint smp;
    uint _pad;
};

[[vk::push_constant]] ConstantBuffer<UiPush> pc;

struct VertexOutput
{
    float2 uv : TEXCOORD0;
    float2 mask_uv : TEXCOORD1;
    float4 color : TEXCOORD2;
    float4 bottom : TEXCOORD3;
    float4 position : SV_Position;
};

[shader("vertex")]
VertexOutput vertex(
    [[vk::location(0)]] float2 pos : POSITION0,
    [[vk::location(1)]] float2 uv : TEXCOORD0,
    [[vk::location(2)]] float2 mask_uv : TEXCOORD1,
    [[vk::location(3)]] float4 color : COLOR0,
    [[vk::location(4)]] float4 bottom : COLOR1)
{
    VertexOutput o;
    // Screen px (top-left origin) -> clip: x right, y down.
    float2 ndc = pos / pc.viewport.xy * 2.0 - float2(1.0, 1.0);
    o.position = float4(ndc.x, -ndc.y, 0.0, 1.0);
    o.uv = uv;
    o.mask_uv = mask_uv;
    o.color = color;
    o.bottom = bottom;
    return o;
}

// Every texture is bound through a raw UNORM view, so the texel is the stored gamma byte and the
// tint is the engine's colour x texel product in gamma space. The target is a raw UNORM view of
// the swapchain, so the blend runs on gamma bytes too (an sRGB view would blend in linear space and
// brighten every translucent quad).

[shader("fragment")]
float4 frag_over(VertexOutput i) : SV_Target0
{
    float4 t = g_tex2d[pc.tex].Sample(g_samplers[pc.smp], i.uv);
    float3 rgb = t.rgb * i.color.rgb;
    return float4(rgb, t.a * i.color.a);
}

[shader("fragment")]
float4 frag_gradient(VertexOutput i) : SV_Target0
{
    float4 c = lerp(i.color, i.bottom, i.uv.y);
    return float4(c.rgb, c.a);
}

[shader("fragment")]
float4 frag_masked(VertexOutput i) : SV_Target0
{
    float4 t = g_tex2d[pc.tex].Sample(g_samplers[pc.smp], i.uv);
    float m = g_tex2d[pc.mask].Sample(g_samplers[pc.smp], i.mask_uv).a;
    float3 rgb = t.rgb * i.color.rgb;
    return float4(rgb, t.a * i.color.a * m);
}
