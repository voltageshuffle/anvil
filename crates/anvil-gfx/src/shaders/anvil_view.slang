// The engine's view and globals (gfx::view: ViewUniform, Globals). Shaders reach them through `View*` / `Globals*`
// pointers in their push constants. An offscreen view's light rig rides in `color_grading`.
struct ColorGrading {
    float4 balance[3];
    float4 saturation;
    float4 contrast;
    float4 gamma;
    float4 gain;
    float4 lift;
    float2 midtone_range;
    float exposure;
    float hue;
    float post_saturation;
    float _pad0;
    float _pad1;
    float _pad2;
};

struct View {
    float4x4 clip_from_world;
    float4x4 unjittered_clip_from_world;
    float4x4 world_from_clip;
    float4x4 world_from_view;
    float4x4 view_from_world;
    float4x4 clip_from_view;
    float4x4 view_from_clip;
    // world_position.xyz, exposure in w.
    float4 world_position;
    float4 viewport;
    float4 main_pass_viewport;
    float4 frustum[6];
    float4 lod_view_world_position;
    ColorGrading color_grading;
    float exposure;
    float mip_bias;
    uint frame_count;
    uint _pad;
};

struct Globals {
    float time;
    float delta_time;
    uint frame_count;
    uint _pad;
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
