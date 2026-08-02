#include "Common.h"

kernel void ssgi_kernel(
    texture2d<float, access::read> sceneTex [[texture(0)]],
    texture2d<float, access::read> depthTex [[texture(1)]],
    texture2d<float, access::read> normalTex [[texture(2)]],
    texture2d<float, access::read> albedoTex [[texture(3)]],
    texture2d<float, access::read> gtaoTex [[texture(4)]],
    texture2d<float, access::write> outTex [[texture(5)]],
    constant FrameUniforms& frame [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint2 size = uint2(frame.screenSize);
    if (any(gid >= size)) return;
    float depth = depthTex.read(gid).r;
    float metallic = albedoTex.read(gid).a;
    if (depth >= 1.0 || metallic > 0.92 || !frame.enableSSGI) {
        outTex.write(0.0, gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5) / frame.screenSize;
    float3 worldPos = reconstructWorldPos(uv, depth, frame.invViewProjMatrix);
    float3 N = normalize(normalTex.read(gid).rgb * 2.0 - 1.0);
    float4 gtao = gtaoTex.read(gid);
    float3 bent = normalize(gtao.rgb * 2.0 - 1.0);
    float viewDepth = -(frame.viewMatrix * float4(worldPos, 1.0)).z;
    float pixelRadius = clamp(0.28 * frame.projMatrix[1][1] /
                              max(viewDepth, 0.05) * frame.screenSize.y * 0.5,
                              5.0, 72.0);

    float seed = fract(sin(dot(float2(gid), float2(41.73, 289.1))) * 43758.5453);
    float3 indirect = 0.0;
    float weightSum = 0.0;
    const int samples = 10;
    for (int i = 0; i < samples; ++i) {
        float angle = (float(i) + seed) * (2.0 * PI / float(samples));
        float radius = pixelRadius * (0.18 + 0.82 * float(i + 1) / float(samples));
        float2 sampleUV = uv + float2(cos(angle), sin(angle)) * radius / frame.screenSize;
        if (any(sampleUV <= 0.0) || any(sampleUV >= 1.0)) continue;
        uint2 p = min(uint2(sampleUV * frame.screenSize), size - 1);
        float sd = depthTex.read(p).r;
        if (sd >= 1.0) continue;
        float3 sampleWorld = reconstructWorldPos(sampleUV, sd, frame.invViewProjMatrix);
        float3 delta = sampleWorld - worldPos;
        float distanceToSample = length(delta);
        if (distanceToSample < 0.018 || distanceToSample > 0.42) continue;
        float3 dir = delta / distanceToSample;
        float3 sampleN = normalize(normalTex.read(p).rgb * 2.0 - 1.0);
        float receiver = saturate(dot(normalize(mix(N, bent, 0.55)), dir));
        float emitter = saturate(dot(sampleN, -dir));
        float falloff = 1.0 - smoothstep(0.04, 0.42, distanceToSample);
        float w = receiver * emitter * falloff;
        float3 radiance = min(sceneTex.read(p).rgb, float3(3.0));
        indirect += radiance * w;
        weightSum += w;
    }
    indirect = weightSum > 0.001 ? indirect / weightSum : 0.0;
    indirect *= (1.0 - metallic) * 0.24 * gtao.a;
    outTex.write(float4(indirect, saturate(weightSum / 2.0)), gid);
}

kernel void ssgi_blur_kernel(
    texture2d<float, access::read> inTex [[texture(0)]],
    texture2d<float, access::read> depthTex [[texture(1)]],
    texture2d<float, access::read> normalTex [[texture(2)]],
    texture2d<float, access::write> outTex [[texture(3)]],
    constant FrameUniforms& frame [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint2 size = uint2(frame.screenSize);
    if (any(gid >= size)) return;
    float depth = depthTex.read(gid).r;
    if (depth >= 1.0) {
        outTex.write(0.0, gid);
        return;
    }
    float linearDepth = linearizeDepth(depth, frame.nearPlane, frame.farPlane);
    float3 N = normalize(normalTex.read(gid).rgb * 2.0 - 1.0);
    float4 sum = 0.0;
    float wsum = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            int2 q = int2(gid) + int2(x, y);
            if (any(q < 0) || any(q >= int2(size))) continue;
            uint2 p = uint2(q);
            float d = depthTex.read(p).r;
            if (d >= 1.0) continue;
            float ld = linearizeDepth(d, frame.nearPlane, frame.farPlane);
            float3 sn = normalize(normalTex.read(p).rgb * 2.0 - 1.0);
            float spatial = exp(-float(x*x + y*y) / 5.0);
            float w = spatial * exp(-abs(ld - linearDepth) * 38.0) *
                      pow(saturate(dot(N, sn)), 10.0);
            sum += inTex.read(p) * w;
            wsum += w;
        }
    }
    outTex.write(sum / max(wsum, 0.001), gid);
}

fragment float4 ssgi_composite_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> sceneTex [[texture(0)]],
    texture2d<float> ssgiTex [[texture(1)]],
    texture2d<float> albedoTex [[texture(2)]],
    sampler s [[sampler(0)]]
) {
    float3 scene = sceneTex.sample(s, in.texCoord).rgb;
    float4 gi = ssgiTex.sample(s, in.texCoord);
    float4 albedoMetal = albedoTex.sample(s, in.texCoord);
    float3 bounce = gi.rgb * albedoMetal.rgb * (1.0 - albedoMetal.a);
    return float4(scene + bounce, 1.0);
}
