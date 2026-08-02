#include "Common.h"

vertex FullscreenOut fullscreen_vertex(uint vid [[vertex_id]]) {
    float2 positions[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    float2 uvs[3] = { float2(0, 1), float2(2, 1), float2(0, -1) };
    FullscreenOut out;
    out.position = float4(positions[vid], 0, 1);
    out.texCoord = uvs[vid];
    return out;
}

fragment float4 copy_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> tex [[texture(0)]],
    sampler s [[sampler(0)]]
) {
    return tex.sample(s, in.texCoord);
}

// UI overlay: highlight selected component
fragment float4 overlay_fragment(
    FullscreenOut in [[stage_in]],
    texture2d<float> sceneTex [[texture(0)]],
    sampler s [[sampler(0)]]
) {
    float4 color = sceneTex.sample(s, in.texCoord);
    // Vignette
    float2 uv = in.texCoord * 2.0 - 1.0;
    float vig = 1.0 - dot(uv, uv) * 0.15;
    color.rgb *= vig;
    return color;
}
