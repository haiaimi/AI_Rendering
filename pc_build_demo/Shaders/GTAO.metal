#include "Common.h"

// Horizon-based screen-space GTAO. RGB stores encoded world-space bent normal,
// alpha stores scalar sky visibility.
kernel void gtao_kernel(
    texture2d<float, access::read> depthTex [[texture(0)]],
    texture2d<float, access::read> normalTex [[texture(1)]],
    texture2d<float, access::write> outTex [[texture(2)]],
    constant FrameUniforms& frame [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= uint(frame.screenSize.x) || gid.y >= uint(frame.screenSize.y)) return;

    float2 uv = (float2(gid) + 0.5) / frame.screenSize;
    float depth = depthTex.read(gid).r;
    if (depth >= 1.0) {
        outTex.write(float4(1.0), gid);
        return;
    }

    float3 N = normalize(normalTex.read(gid).rgb * 2.0 - 1.0);
    float3 worldPos = reconstructWorldPos(uv, depth, frame.invViewProjMatrix);
    float3 viewPos = (frame.viewMatrix * float4(worldPos, 1.0)).xyz;

    const int directions = 8;
    const int steps = 5;
    const float worldRadius = 0.34;
    float projectedRadius = clamp(worldRadius * frame.projMatrix[1][1] /
                                  max(-viewPos.z, 0.05) * frame.screenSize.y * 0.5,
                                  5.0, 88.0);

    float noise = fract(sin(dot(float2(gid), float2(12.9898, 78.233))) * 43758.5453);
    float occlusion = 0.0;
    float3 bent = N;

    for (int d = 0; d < directions; ++d) {
        float angle = (float(d) + noise * 0.35) * (2.0 * PI / float(directions));
        float2 screenDir = float2(cos(angle), sin(angle));
        float horizon = 0.0;
        float3 horizonDir = N;

        for (int s = 1; s <= steps; ++s) {
            float stepScale = (float(s) * float(s)) / float(steps * steps);
            float2 sampleUV = uv + screenDir * projectedRadius * stepScale / frame.screenSize;
            if (any(sampleUV <= 0.0) || any(sampleUV >= 1.0)) continue;

            uint2 p = min(uint2(sampleUV * frame.screenSize), uint2(frame.screenSize) - 1);
            float sampleDepth = depthTex.read(p).r;
            if (sampleDepth >= 1.0) continue;
            float3 sampleWorld = reconstructWorldPos(sampleUV, sampleDepth, frame.invViewProjMatrix);
            float3 delta = sampleWorld - worldPos;
            float distanceToSample = length(delta);
            if (distanceToSample < 0.008 || distanceToSample > worldRadius) continue;

            float3 dir = delta / distanceToSample;
            float thicknessReject = smoothstep(0.015, 0.055, distanceToSample);
            float candidate = max(dot(N, dir) - 0.035, 0.0) *
                              (1.0 - smoothstep(worldRadius * 0.12, worldRadius, distanceToSample)) *
                              thicknessReject;
            if (candidate > horizon) {
                horizon = candidate;
                horizonDir = dir;
            }
        }
        float dirOcc = smoothstep(0.02, 0.62, horizon);
        occlusion += dirOcc;
        bent -= horizonDir * dirOcc * 0.72;
    }

    float ao = pow(saturate(1.0 - occlusion / float(directions)), 1.25);
    float3 bentNormal = normalize(mix(N, normalize(bent), 0.72));
    outTex.write(float4(bentNormal * 0.5 + 0.5, ao), gid);
}

// Linear-depth + normal aware bilateral blur.
kernel void gtao_blur_kernel(
    texture2d<float, access::read> inTex [[texture(0)]],
    texture2d<float, access::read> depthTex [[texture(1)]],
    texture2d<float, access::read> normalTex [[texture(2)]],
    texture2d<float, access::write> outTex [[texture(3)]],
    constant FrameUniforms& frame [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= uint(frame.screenSize.x) || gid.y >= uint(frame.screenSize.y)) return;

    float centerDepth = depthTex.read(gid).r;
    if (centerDepth >= 1.0) {
        outTex.write(float4(0.5, 1.0, 0.5, 1.0), gid);
        return;
    }
    float centerLinear = linearizeDepth(centerDepth, frame.nearPlane, frame.farPlane);
    float3 centerNormal = normalize(normalTex.read(gid).rgb * 2.0 - 1.0);
    float4 accum = 0.0;
    float wSum = 0.0;

    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            int2 off = int2(gid) + int2(dx, dy);
            if (off.x < 0 || off.y < 0 || off.x >= int(frame.screenSize.x) || off.y >= int(frame.screenSize.y)) continue;
            uint2 sampleGID = uint2(off);
            float d = depthTex.read(sampleGID).r;
            if (d >= 1.0) continue;
            float sampleLinear = linearizeDepth(d, frame.nearPlane, frame.farPlane);
            float3 sampleNormal = normalize(normalTex.read(sampleGID).rgb * 2.0 - 1.0);
            float spatial = exp(-float(dx*dx + dy*dy) / 5.0);
            float depthWeight = exp(-abs(sampleLinear - centerLinear) * 45.0);
            float normalWeight = pow(saturate(dot(centerNormal, sampleNormal)), 12.0);
            float w = spatial * depthWeight * normalWeight;
            accum += inTex.read(sampleGID) * w;
            wSum += w;
        }
    }
    float4 filtered = accum / max(wSum, 0.001);
    filtered.rgb = normalize(filtered.rgb * 2.0 - 1.0) * 0.5 + 0.5;
    outTex.write(filtered, gid);
}
