#include "Common.h"

// 原生分辨率 TAA（MetalFX 1:1 会触发 GPU 错误，用自定义时序抗锯齿替代）
fragment float4 taa_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> currentTex [[texture(0)]],
    texture2d<float> historyTex [[texture(1)]],
    texture2d<float> motionTex [[texture(2)]],
    texture2d<float> depthTex [[texture(3)]],
    constant FrameUniforms& frame [[buffer(0)]],
    sampler s [[sampler(0)]]
) {
    float2 uv = in.texCoord;
    float depth = depthTex.sample(s, uv).r;
    float3 current = currentTex.sample(s, uv).rgb;

    if (depth >= 1.0) {
        return float4(current, 1.0);
    }

    float2 velocityUV = motionTex.sample(s, uv).rg;
    float2 histUV = uv + velocityUV;
    float3 history = historyTex.sample(s, histUV).rgb;

    float2 texel = 1.0 / frame.screenSize;
    float3 minC = current;
    float3 maxC = current;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float3 n = currentTex.sample(s, uv + float2(x, y) * texel).rgb;
            minC = min(minC, n);
            maxC = max(maxC, n);
        }
    }
    history = clamp(history, minC, maxC);

    float blend = frame.taaReset ? 0.0 : 0.88;
    return float4(mix(current, history, blend), 1.0);
}
