#include "Common.h"

struct GBufferVertexOut {
    float4 position [[position]];
    float3 worldPos;
    float3 prevWorldPos;
    float3 normal;
    float3 tangent;
    float2 texCoord;
};

inline float2 ndcToScreen(float2 ndc, float2 screenSize) {
    float2 uv = ndc * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    return uv * screenSize;
}

struct GBufferOut {
    float4 albedoMetallic [[color(0)]];
    float4 normalRoughness [[color(1)]];
    float4 emissiveAO      [[color(2)]];
    half2  motion          [[color(3)]];
};

vertex GBufferVertexOut gbuffer_vertex(
    uint vid [[vertex_id]],
    constant Vertex* vertices [[buffer(0)]],
    constant ObjectUniforms& obj [[buffer(1)]],
    constant FrameUniforms& frame [[buffer(2)]]
) {
    Vertex v = vertices[vid];
    GBufferVertexOut out;
    float4 worldPos = obj.modelMatrix * float4(v.position, 1.0);
    float4 prevWorldPos = obj.prevModelMatrix * float4(v.position, 1.0);
    out.position = frame.viewProjMatrix * worldPos;
    out.worldPos = worldPos.xyz;
    out.prevWorldPos = prevWorldPos.xyz;
    float3 N = normalize((obj.normalMatrix * float4(v.normal, 0.0)).xyz);
    out.normal = N;
    float3 reference = abs(v.normal.x) > 0.8 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 T = normalize((obj.normalMatrix * float4(reference, 0.0)).xyz);
    T = normalize(T - dot(T, N) * N);
    out.tangent = T;
    out.texCoord = v.texCoord;
    return out;
}

fragment GBufferOut gbuffer_fragment(
    GBufferVertexOut in [[stage_in]],
    constant MaterialData* materials [[buffer(0)]],
    constant ObjectUniforms& obj [[buffer(1)]],
    constant FrameUniforms& frame [[buffer(2)]],
    texture2d_array<float> albedoMaps [[texture(8)]],
    texture2d_array<float> normalMaps [[texture(9)]],
    texture2d_array<float> ormMaps [[texture(10)]],
    sampler texS [[sampler(2)]]
) {
    MaterialData mat = materials[obj.materialIndex];
    int slice = obj.materialIndex;
    float4 albedoSample = albedoMaps.sample(texS, in.texCoord, slice);
    float3 albedoTex = albedoSample.rgb;
    float3 normalTex = normalMaps.sample(texS, in.texCoord, slice).rgb;
    float3 orm = ormMaps.sample(texS, in.texCoord, slice).rgb;

    float traceMask = (slice == 0 || slice == 17) ? albedoSample.a : 0.0;
    float3 pcbBase = mat.albedo * albedoTex;
    float3 darkGold = float3(0.32, 0.19, 0.055);
    float3 albedo = mix(pcbBase, darkGold, traceMask);
    float3 N = normalize(in.normal);
    float3 T = normalize(in.tangent);
    float3 B = normalize(cross(N, T));
    float3 nmap = normalTex * 2.0 - 1.0;
    nmap.xy *= mat.optical.z;
    float3 Np = normalize(T * nmap.x + B * nmap.y + N * nmap.z);

    GBufferOut out;
    float metallic = mix(mat.metallic * orm.b, 0.78, traceMask);
    float roughness = clamp(mat.roughness * orm.g * mat.optical.w, 0.04, 1.0);
    roughness = mix(roughness, 0.34, traceMask);
    out.albedoMetallic = float4(albedo, metallic);
    out.normalRoughness = float4(Np * 0.5 + 0.5, roughness);
    out.emissiveAO = float4(mat.emissive, mat.ao * orm.r);

    float4 prevClip = frame.prevViewProjNoJitter * float4(in.prevWorldPos, 1.0);
    float4 currClip = frame.viewProjNoJitter * float4(in.worldPos, 1.0);
    float2 prevScreen = ndcToScreen(prevClip.xy / prevClip.w, frame.screenSize);
    float2 currScreen = ndcToScreen(currClip.xy / currClip.w, frame.screenSize);
    out.motion = half2((prevScreen - currScreen) / frame.screenSize);

    return out;
}
