#include "Common.h"

struct GlassVertexOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
};

vertex GlassVertexOut glass_vertex(
    uint vid [[vertex_id]],
    constant Vertex* vertices [[buffer(0)]],
    constant ObjectUniforms& obj [[buffer(1)]],
    constant FrameUniforms& frame [[buffer(2)]]
) {
    Vertex v = vertices[vid];
    float4 world = obj.modelMatrix * float4(v.position, 1.0);
    GlassVertexOut out;
    out.position = frame.viewProjMatrix * world;
    out.worldPos = world.xyz;
    out.normal = normalize((obj.normalMatrix * float4(v.normal, 0.0)).xyz);
    return out;
}

fragment float4 glass_fragment(
    GlassVertexOut in [[stage_in]],
    constant MaterialData* materials [[buffer(0)]],
    constant ObjectUniforms& obj [[buffer(1)]],
    constant FrameUniforms& frame [[buffer(2)]],
    texture2d<float> opaqueScene [[texture(0)]],
    sampler linearSampler [[sampler(0)]]
) {
    MaterialData mat = materials[obj.materialIndex];
    float3 V = normalize(frame.cameraPos - in.worldPos);
    float3 N = normalize(in.normal);
    if (dot(N, V) < 0.0) N = -N;

    float NdotV = saturate(dot(N, V));
    float f0 = pow((mat.optical.y - 1.0) / (mat.optical.y + 1.0), 2.0);
    float fresnel = f0 + (1.0 - f0) * pow(1.0 - NdotV, 5.0);

    float2 uv = in.position.xy / frame.screenSize;
    float2 refractOffset = N.xy * (0.0018 + 0.0025 * (1.0 - NdotV));
    float3 background = opaqueScene.sample(linearSampler, clamp(uv + refractOffset, 0.0, 1.0)).rgb;

    // Beer-Lambert 的轻量近似：正视更透明，掠射角烟灰吸收更明显。
    float opticalPath = 0.45 / max(NdotV, 0.16);
    float3 absorption = exp(-float3(0.55, 0.42, 0.30) * opticalPath);
    float3 smokeTint = mix(float3(1.0), saturate(mat.albedo * 2.2), 0.52);
    float3 transmitted = background * absorption * smokeTint;

    float3 skyReflection = mix(float3(0.35, 0.45, 0.62),
                               float3(0.78, 0.84, 0.92),
                               saturate(N.y * 0.5 + 0.5));
    float3 color = mix(transmitted, skyReflection, fresnel * 0.78);
    float alpha = clamp(mat.optical.x + fresnel * 0.55, 0.12, 0.72);
    return float4(color, alpha);
}
