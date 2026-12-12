// The engine's view and globals (gfx::view: ViewUniform, Globals). Shaders reach them through `View*` / `Globals*`
// pointers in their push constants. A doll view's light rig is `rig`.
struct DollRig {
    float4 light;
    float4 sky;
    float4 ground;
    float4 dir;
    float on;
    float _pad0;
    float _pad1;
    float _pad2;
};

struct View {
    float4x4 clip_from_world;
    float4x4 world_from_clip;
    float4x4 world_from_view;
    float4x4 view_from_world;
    float4x4 clip_from_view;
    float4 world_position;
    float4 viewport;
    float4 frustum[6];
    DollRig rig;
    float exposure;
    float _pad0;
    float _pad1;
    float _pad2;
};

struct Globals {
    float time;
    float _pad0;
    float _pad1;
    float _pad2;
};

float4 col(float4x4 m, int i)
{
    return transpose(m)[i];
}

float3 col(float3x3 m, int i)
{
    return transpose(m)[i];
}

float4 position_world_to_clip(View* view, float3 p)
{
    return mul(view->clip_from_world, float4(p, 1.0));
}
