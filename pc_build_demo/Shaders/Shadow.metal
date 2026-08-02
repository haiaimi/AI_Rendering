#include "Common.h"

vertex float4 shadow_vertex(
    uint vid [[vertex_id]],
    constant Vertex* vertices [[buffer(0)]],
    constant ObjectUniforms& obj [[buffer(1)]],
    constant FrameUniforms& frame [[buffer(2)]]
) {
    Vertex v = vertices[vid];
    float4 worldPos = obj.modelMatrix * float4(v.position, 1.0);
    float4 clip = frame.lightViewProjMatrix * worldPos;
    return clip;
}
