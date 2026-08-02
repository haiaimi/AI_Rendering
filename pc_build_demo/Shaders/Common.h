#ifndef COMMON_H
#define COMMON_H

#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
    float4x4 viewMatrix;
    float4x4 projMatrix;
    float4x4 viewProjMatrix;           // jittered, for渲染
    float4x4 viewProjNoJitter;         // 无抖动, for运动向量
    float4x4 invViewProjNoJitter;      // 无抖动逆矩阵, for光追重建
    float4x4 invViewProjMatrix;
    float4x4 prevViewProjNoJitter;     // 上一帧无抖动 VP
    float4x4 lightViewProjMatrix;
    float3   cameraPos;
    float    time;
    float    _pad0;                    // Swift SIMD2 从 536 起对齐
    float2   screenSize;
    float2   displaySize;
    float    nearPlane;
    float    farPlane;
    float    shadowBias;
    float    _pad1;                    // Swift SIMD4 lightDir 从 576 起对齐
    float2   _pad2;
    float4   lightDir;
    int      enableGTAO;
    int      enableSSR;
    int      enableRayTracing;
    int      enableShadows;
    int      taaReset;
    int      debugShadowMode;
    int      enableSSGI;
};

struct ObjectUniforms {
    float4x4 modelMatrix;
    float4x4 prevModelMatrix;
    float4x4 normalMatrix;
    int      materialIndex;
    float3   _pad;
};

struct MaterialData {
    float3 albedo;
    float  metallic;
    float  roughness;
    float  ao;
    float3 emissive;
    float  _pad;
    float4 optical; // opacity, ior, normalScale, roughnessScale
};

struct Vertex {
    float3 position;
    float3 normal;
    float2 texCoord;
};

struct FullscreenOut {
    float4 position [[position]];
    float2 texCoord;
};

constant float PI = 3.14159265359;

inline float linearizeDepth(float depth, float near, float far) {
    return near * far / (far - depth * (far - near));
}

inline float3 reconstructWorldPos(float2 uv, float depth, float4x4 invViewProj) {
    float4 ndc = float4(uv * 2.0 - 1.0, depth, 1.0);
    ndc.y = -ndc.y;
    float4 world = invViewProj * ndc;
    return world.xyz / world.w;
}

inline float sampleShadowMap(
    float3 worldPos,
    float3 N,
    depth2d<float> shadowDepth,
    sampler shadowCompareSampler,
    constant FrameUniforms& frame
) {
    float4 lightClip = frame.lightViewProjMatrix * float4(worldPos, 1.0);
    float3 proj = lightClip.xyz / lightClip.w;

    if (proj.x < -1.0 || proj.x > 1.0 || proj.y < -1.0 || proj.y > 1.0 || proj.z < 0.0 || proj.z > 1.0)
        return 1.0;

    float2 uv = proj.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;

    float3 L = normalize(frame.lightDir.xyz);
    float bias = frame.shadowBias + 0.0012 * (1.0 - max(dot(N, L), 0.0));
    float compareDepth = proj.z - bias;

    float shadow = 0.0;
    float2 texel = 1.0 / float2(shadowDepth.get_width(), shadowDepth.get_height());
    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            shadow += shadowDepth.sample_compare(shadowCompareSampler, uv + float2(dx, dy) * texel, compareDepth);
        }
    }
    return shadow / 9.0;
}

#endif
