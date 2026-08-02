#include "Common.h"

constant constexpr sampler ssrLitSampler(
    coord::normalized, filter::linear, address::clamp_to_edge, mip_filter::linear);

inline float viewZ(float3 worldPos, float3 cameraPos) {
    return length(worldPos - cameraPos);
}

kernel void ssr_kernel(
    texture2d<float> depthTex [[texture(0)]],
    texture2d<float, access::read> normalTex [[texture(1)]],
    texture2d<float, access::read> albedoTex [[texture(2)]],
    texture2d<float> litTex [[texture(3)]],
    texture2d<float, access::write> outTex [[texture(4)]],
    constant FrameUniforms& frame [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= uint(frame.screenSize.x) || gid.y >= uint(frame.screenSize.y)) return;

    float2 uv = (float2(gid) + 0.5) / frame.screenSize;
    float depth = depthTex.read(gid).r;
    if (depth >= 1.0) {
        outTex.write(float4(0.0), gid);
        return;
    }

    float4 albedoMet = albedoTex.read(gid);
    float metallic = albedoMet.a;
    float4 normRough = normalTex.read(gid);
    float3 N = normalize(normRough.rgb * 2.0 - 1.0);
    float roughness = normRough.a;

    float reflStrength = mix(0.35, 1.0, metallic) * (1.0 - smoothstep(0.25, 0.85, roughness));
    if (reflStrength < 0.02) {
        outTex.write(float4(0.0), gid);
        return;
    }

    float3 worldPos = reconstructWorldPos(uv, depth, frame.invViewProjNoJitter);
    float3 V = normalize(frame.cameraPos - worldPos);
    float3 R = reflect(-V, N);

    float3 color = float3(0.0);
    float3 rayPos = worldPos + N * 0.015;
    float stepSize = 0.06;
    int maxSteps = 28;
    float hitWeight = 0.0;

    for (int i = 0; i < maxSteps; i++) {
        rayPos += R * stepSize;
        float4 clip = frame.viewProjNoJitter * float4(rayPos, 1.0);
        if (clip.w <= 0.0) break;
        clip.xyz /= clip.w;

        float2 sampleUV = clip.xy * 0.5 + 0.5;
        sampleUV.y = 1.0 - sampleUV.y;
        if (sampleUV.x < 0.0 || sampleUV.x > 1.0 || sampleUV.y < 0.0 || sampleUV.y > 1.0) break;

        float sampleDepth = depthTex.sample(ssrLitSampler, sampleUV).r;
        if (sampleDepth >= 1.0) {
            stepSize *= 1.04;
            continue;
        }

        float3 sampleWorld = reconstructWorldPos(sampleUV, sampleDepth, frame.invViewProjNoJitter);
        float sampleZ = viewZ(sampleWorld, frame.cameraPos);
        float rayZ = viewZ(rayPos, frame.cameraPos);

        if (rayZ > sampleZ && rayZ - sampleZ < stepSize * 2.5) {
            color = litTex.sample(ssrLitSampler, sampleUV).rgb;
            hitWeight = 1.0 - float(i) / float(maxSteps);
            break;
        }
        stepSize *= 1.04;
    }

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    color *= hitWeight * fresnel * reflStrength;
    outTex.write(float4(color, 1.0), gid);
}
