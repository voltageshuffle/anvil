// The engine's mesh vertex contract (vertex in/out, per-draw record, skinning). The interleaved vertex layout matches
// gfx::mesh::vertex_layout (stride 68; normal and tangent are snorm16, color half, weights unorm16; with
// `packed-vertex` stride 56, normal and tangent 10-bit snorm, weights unorm8), which the vertex fetch widens to the
// float inputs below.
//
// Every draw has one `DrawData` record in the frame arena (gfx::view::DrawData); its index is the draw's
// `firstInstance`, which the vertex shader reads as `SV_VulkanInstanceID`: `pc.draws[instance]`.

struct Vertex {
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
    [[vk::location(3)]] float2 uv_b;
    [[vk::location(4)]] float4 tangent;
    [[vk::location(5)]] float4 color;
    [[vk::location(6)]] uint4 joint_indices;
    [[vk::location(7)]] float4 joint_weights;
};

struct VertexOutput {
    float4 position : SV_Position;
    float4 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float2 uv_b : TEXCOORD3;
    float4 world_tangent : TEXCOORD4;
    float4 color : TEXCOORD5;
};

// The per-draw record: the model matrix (world_from_local), the bone palette (`bone_count` matrices; an unskinned
// draw points at the default palette with `bone_count` 1) and the mesh tag (light group / highlight bits). With
// `ANVIL_SKIN_AFFINE` a bone is three float4 rows (the affine transform, fourth row implied (0, 0, 0, 1)), so the
// palette is `float4` rows, three per bone.
#if defined(ANVIL_SKIN_AFFINE)
typealias BonePtr = float4*;
#else
typealias BonePtr = float4x4*;
#endif

struct DrawData {
    float4x4 world_from_local;
    BonePtr bones;
    uint tag;
    uint bone_count;
};

float3 mesh_normal_local_to_world(DrawData d, float3 n)
{
    // The engine's meshes are uniformly scaled; the inverse-transpose reduces to the rotation part.
    return normalize(mul(d.world_from_local, float4(n, 0.0)).xyz);
}

float4 mesh_tangent_local_to_world(float4x4 m, float4 t)
{
    return float4(normalize(mul(m, float4(t.xyz, 0.0)).xyz), t.w);
}

// Blend the four bone influences (the engine's skin_model). The joint indices come from the mesh file, so they are
// clamped to the palette.
#if defined(ANVIL_SKIN_AFFINE)
float4x4 bone_matrix(DrawData d, uint index)
{
    float4* b = d.bones + index * 3u;
    return float4x4(b[0], b[1], b[2], float4(0.0, 0.0, 0.0, 1.0));
}

float4x4 skin_model(DrawData d, uint4 joints, float4 weights)
{
    uint hi = d.bone_count - 1u;
    float4* a = d.bones + min(joints.x, hi) * 3u;
    float4* b = d.bones + min(joints.y, hi) * 3u;
    float4* c = d.bones + min(joints.z, hi) * 3u;
    float4* e = d.bones + min(joints.w, hi) * 3u;
    return float4x4(
        weights.x * a[0] + weights.y * b[0] + weights.z * c[0] + weights.w * e[0],
        weights.x * a[1] + weights.y * b[1] + weights.z * c[1] + weights.w * e[1],
        weights.x * a[2] + weights.y * b[2] + weights.z * c[2] + weights.w * e[2],
        float4(0.0, 0.0, 0.0, 1.0));
}
#else
float4x4 bone_matrix(DrawData d, uint index)
{
    return d.bones[index];
}

float4x4 skin_model(DrawData d, uint4 joints, float4 weights)
{
    uint hi = d.bone_count - 1u;
    return weights.x * d.bones[min(joints.x, hi)]
         + weights.y * d.bones[min(joints.y, hi)]
         + weights.z * d.bones[min(joints.z, hi)]
         + weights.w * d.bones[min(joints.w, hi)];
}
#endif

// The first bone's world matrix (the engine turns the normal/tangent by bone 0 only).
float4x4 skin_first_bone(DrawData d, uint4 joints)
{
    return bone_matrix(d, min(joints.x, d.bone_count - 1u));
}
