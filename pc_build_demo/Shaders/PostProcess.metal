#include "Common.h"

// Composite RT results into final image
fragment float4 composite_rt_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> litTex [[texture(0)]],
    texture2d<float> rtReflTex [[texture(1)]],
    texture2d<float> rtAOTex [[texture(2)]],
    texture2d<float> depthTex [[texture(3)]],
    constant FrameUniforms& frame [[buffer(0)]],
    sampler s [[sampler(0)]]
) {
    float4 lit = litTex.sample(s, in.texCoord);
    if (!frame.enableRayTracing) return lit;

    float depth = depthTex.sample(s, in.texCoord).r;
    if (depth >= 1.0) return lit;

    float3 rtRefl = rtReflTex.sample(s, in.texCoord).rgb;

    // 反射叠加；RT AO 已由 GTAO 负责，避免二次乘算把画面压黑
    float3 color = lit.rgb + rtRefl;
    return float4(color, 1.0);
}

fragment float4 ssr_composite_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> litTex [[texture(0)]],
    texture2d<float> ssrTex [[texture(1)]],
    texture2d<float> gAlbedoMetallic [[texture(2)]],
    texture2d<float> normalTex [[texture(3)]],
    sampler s [[sampler(0)]]
) {
    float4 lit = litTex.sample(s, in.texCoord);
    float3 ssr = ssrTex.sample(s, in.texCoord).rgb;
    float metallic = gAlbedoMetallic.sample(s, in.texCoord).a;
    float roughness = normalTex.sample(s, in.texCoord).a;
    float mask = mix(0.5, 1.0, metallic) * (1.0 - roughness * 0.25);
    return float4(lit.rgb + ssr * mask, 1.0);
}
