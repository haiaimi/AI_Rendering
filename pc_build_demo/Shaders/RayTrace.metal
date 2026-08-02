#include "Common.h"
#include <metal_raytracing>
using namespace metal::raytracing;

// Optional hardware ray tracing for reflections & soft shadows
inline float3 traceSky(float3 dir) {
    float t = dir.y * 0.5 + 0.5;
    return mix(float3(0.4, 0.45, 0.5), float3(0.15, 0.25, 0.45), t);
}

kernel void rt_reflections_kernel(
    texture2d<float, access::read> depthTex [[texture(0)]],
    texture2d<float, access::read> normalTex [[texture(1)]],
    texture2d<float, access::read> albedoTex [[texture(2)]],
    texture2d<float, access::write> outTex [[texture(3)]],
    constant FrameUniforms& frame [[buffer(0)]],
    primitive_acceleration_structure accel [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= uint(frame.screenSize.x) || gid.y >= uint(frame.screenSize.y)) return;

    if (!frame.enableRayTracing) {
        outTex.write(float4(0.0), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5) / frame.screenSize;
    float depth = depthTex.read(gid).r;
    if (depth >= 1.0) {
        outTex.write(float4(0.0), gid);
        return;
    }

    float3 N = normalize(normalTex.read(gid).rgb * 2.0 - 1.0);
    float roughness = normalTex.read(gid).a;
    float3 albedo = albedoTex.read(gid).rgb;

    float3 worldPos = reconstructWorldPos(uv, depth, frame.invViewProjNoJitter);
    float3 V = normalize(frame.cameraPos - worldPos);
    float3 R = reflect(-V, N);

    float3 jitter = float3(
        sin(float(gid.x) * 12.9898 + float(gid.y) * 78.233) * 43758.5453,
        cos(float(gid.x) * 93.989 + float(gid.y) * 67.345) * 23421.631,
        sin(float(gid.x + gid.y) * 45.164) * 12345.678
    );
    jitter = fract(jitter) * 2.0 - 1.0;
    R = normalize(mix(R, R + jitter * roughness * 0.3, roughness));

    ray r;
    r.origin = worldPos + N * 0.02;
    r.direction = R;
    r.min_distance = 0.001;
    r.max_distance = 100.0;

    intersector<> intersector;

    auto result = intersector.intersect(r, accel);

    float3 color = float3(0.0);
    if (result.type == intersection_type::none) {
        color = traceSky(R);
    } else {
        float t = result.distance;
        color = mix(albedo * 0.3, traceSky(R), smoothstep(0.0, 50.0, t));
    }

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    color *= fresnel * (1.0 - roughness * 0.8);
    outTex.write(float4(color, 1.0), gid);
}

kernel void rt_ao_kernel(
    texture2d<float, access::read> depthTex [[texture(0)]],
    texture2d<float, access::read> normalTex [[texture(1)]],
    texture2d<float, access::write> outTex [[texture(2)]],
    constant FrameUniforms& frame [[buffer(0)]],
    primitive_acceleration_structure accel [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= uint(frame.screenSize.x) || gid.y >= uint(frame.screenSize.y)) return;

    if (!frame.enableRayTracing) {
        outTex.write(float4(1.0), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5) / frame.screenSize;
    float depth = depthTex.read(gid).r;
    if (depth >= 1.0) {
        outTex.write(float4(1.0), gid);
        return;
    }

    float3 N = normalize(normalTex.read(gid).rgb * 2.0 - 1.0);
    float3 worldPos = reconstructWorldPos(uv, depth, frame.invViewProjNoJitter);

    float ao = 0.0;
    int samples = 8;
    intersector<> intersector;

    for (int i = 0; i < samples; i++) {
        float phi = float(i) / float(samples) * 2.0 * PI;
        float theta = acos(sqrt(float(i + 0.5) / float(samples)));
        float3 dir = float3(sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta));
        float3 up = abs(N.z) < 0.999 ? float3(0,0,1) : float3(1,0,0);
        float3 t = normalize(cross(up, N));
        float3 b = cross(N, t);
        dir = normalize(t * dir.x + b * dir.y + N * dir.z);

        ray r;
        r.origin = worldPos + N * 0.02;
        r.direction = dir;
        r.min_distance = 0.02;
        r.max_distance = 1.2;

        auto result = intersector.intersect(r, accel);
        if (result.type != intersection_type::none && result.distance > 0.05) {
            ao += 1.0;
        }
    }

    ao = 1.0 - ao / float(samples);
    outTex.write(float4(ao, ao, ao, 1.0), gid);
}
