#include "Common.h"

/// 将 depth32 shadow map 打包为可采样的 R32 纹理
kernel void pack_shadow_depth_kernel(
    depth2d<float, access::read> shadowDepth [[texture(0)]],
    texture2d<float, access::write> shadowPacked [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = shadowPacked.get_width();
    uint h = shadowPacked.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float d = shadowDepth.read(gid);
    shadowPacked.write(float4(d, d, d, 1.0), gid);
}

/// 全屏：直接显示 shadow map（深色=近，浅色=远/空）
fragment float4 debug_shadow_raw_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> shadowPacked [[texture(0)]],
    sampler s [[sampler(0)]]
) {
    float d = shadowPacked.sample(s, in.texCoord).r;
    float v = 1.0 - d;
    return float4(v, v, v, 1.0);
}

/// 全屏：按像素世界坐标投影到光源 UV 后采样 shadow 深度（红=视锥外）
fragment float4 debug_shadow_project_fragment(
    FullscreenOut in [[stage_in]],
    constant FrameUniforms& frame [[buffer(0)]],
    texture2d<float> gDepth [[texture(1)]],
    texture2d<float> shadowPacked [[texture(2)]],
    sampler s [[sampler(0)]]
) {
    float2 uv = in.texCoord;
    float depth = gDepth.sample(s, uv).r;
    if (depth >= 1.0) {
        return float4(0.15, 0.2, 0.35, 1.0);
    }
    float3 wp = reconstructWorldPos(uv, depth, frame.invViewProjMatrix);
    float4 lightClip = frame.lightViewProjMatrix * float4(wp, 1.0);
    float3 proj = lightClip.xyz / lightClip.w;
    if (proj.x < -1.0 || proj.x > 1.0 || proj.y < -1.0 || proj.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return float4(1.0, 0.15, 0.15, 1.0);
    }
    float2 suv = proj.xy * 0.5 + 0.5;
    suv.y = 1.0 - suv.y;
    float sm = shadowPacked.sample(s, suv).r;
    float compare = proj.z;
    float v = 1.0 - sm;
    float lit = (compare <= sm + 0.002) ? 1.0 : 0.0;
    return float4(v * 0.85, lit * 0.35, compare * 0.4, 1.0);
}

/// 全屏：阴影因子（白=受光，黑=阴影）
fragment float4 debug_shadow_factor_fragment(
    FullscreenOut in [[stage_in]],
    constant FrameUniforms& frame [[buffer(0)]],
    texture2d<float> gDepth [[texture(1)]],
    texture2d<float> gNormalRoughness [[texture(2)]],
    depth2d<float> shadowDepth [[texture(3)]],
    sampler s [[sampler(0)]],
    sampler shadowCompareSampler [[sampler(1)]]
) {
    float2 uv = in.texCoord;
    float depth = gDepth.sample(s, uv).r;
    if (depth >= 1.0) return float4(0.15, 0.2, 0.35, 1.0);
    float3 N = normalize(gNormalRoughness.sample(s, uv).rgb * 2.0 - 1.0);
    float3 wp = reconstructWorldPos(uv, depth, frame.invViewProjMatrix);
    float sh = frame.enableShadows
        ? sampleShadowMap(wp, N, shadowDepth, shadowCompareSampler, frame)
        : 1.0;
    return float4(sh, sh, sh, 1.0);
}

/// 场景 + 右下角 PiP 显示 shadow map
fragment float4 overlay_shadow_pip_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> sceneTex [[texture(0)]],
    texture2d<float> shadowPacked [[texture(1)]],
    sampler s [[sampler(0)]]
) {
    float4 color = sceneTex.sample(s, in.texCoord);
    float2 uv = in.texCoord;
    float2 pipMin = float2(0.58, 0.02);
    float2 pipMax = float2(0.98, 0.42);
    if (all(uv >= pipMin) && all(uv <= pipMax)) {
        float2 pipUV = (uv - pipMin) / (pipMax - pipMin);
        float d = shadowPacked.sample(s, pipUV).r;
        float v = 1.0 - d;
        color.rgb = float3(v, v, v);
        if (pipUV.x < 0.02 || pipUV.x > 0.98 || pipUV.y < 0.02 || pipUV.y > 0.98) {
            color.rgb = float3(1.0, 0.9, 0.2);
        }
    }
    float2 oUv = uv * 2.0 - 1.0;
    color.rgb *= 1.0 - dot(oUv, oUv) * 0.12;
    return color;
}
