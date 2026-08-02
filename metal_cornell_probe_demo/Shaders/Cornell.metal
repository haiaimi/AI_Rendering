#include <metal_stdlib>
using namespace metal;

struct GPUVertex {
    float3 position;
    float3 normal;
    float3 albedo;
    float3 emission;
};

struct ProbeSphereVertex {
    float3 position;
    float3 normal;
};

struct ProbeDebugInstance {
    float4 position;
    float4 sh0;
    float4 shX;
    float4 shY;
    float4 shZ;
    uint4 flags;
};

struct FrameUniforms {
    float4x4 viewProjection;
    float4 cameraAndMode;       // xyz camera; w = 0 naive / 1 offset / 2 MLP / 3 DDGI / 4 GIBS
    float4 probeMinExposure;    // xyz = probe min, w = exposure
    float4 cellSize;
    uint4 probeDimsAndSubN;     // xyz = probe dims, w = subN
    uint4 cellDimsAndFlags;     // xyz = cell dims, w = show probes
};

struct RasterOut {
    float4 position [[position]];
    float3 worldPosition;
    float3 normal;
    float3 albedo;
    float3 emission;
};

struct ProbeSphereOut {
    float4 position [[position]];
    float3 normal;
    float3 viewDirection;
    float3 sh0;
    float3 shX;
    float3 shY;
    float3 shZ;
    uint2 flags [[flat]];
};

struct PathTraceTriangle {
    float3 a;
    float3 b;
    float3 c;
    float3 normal;
    float3 albedo;
    float3 emission;
};

struct PathTraceUniforms {
    float4x4 inverseViewProjection;
    float4 cameraPosition;
    float4 lightRect;            // min xz, max xz
    float4 lightYAndEmissionR;   // y, emission rgb
    float4 outdoorDirectionAndCosRadius; // xyz photon direction, w disk cosine
    float4 outdoorIrradiance;    // rgb integrated directional irradiance
    uint4 resolutionSampleCount; // width, height, accumulated samples, triangles
};

struct PathHit {
    float distance;
    float3 position;
    float3 normal;
    float3 albedo;
    float3 emission;
    bool valid;
};

struct FullscreenOut {
    float4 position [[position]];
    float2 uv;
};

struct Surfel {
    float4 positionRadius;
    float4 normalConfidence;
    float4 irradianceSamples;
    float4 albedoVariance;
};

struct SurfelFrameUniforms {
    uint4 viewportTileMax;
    uint4 gridDimsCapacity;
    float4 gridMinCellSize;
    float4 radiusRaysFrame;
};

struct SurfelGBufferOut {
    half4 worldPosition [[color(0)]];
    half4 normalEmission [[color(1)]];
    half4 albedo [[color(2)]];
};

struct SurfelDebugOut {
    float4 position [[position]];
    float3 normal;
    float3 color;
    uint mode [[flat]];
};

constant constexpr sampler volumeSampler(coord::normalized,
                                           address::clamp_to_edge,
                                           filter::linear,
                                           mip_filter::none);

vertex RasterOut cornellVertex(uint vertexID [[vertex_id]],
                               const device GPUVertex *vertices [[buffer(0)]],
                               constant FrameUniforms &frame [[buffer(1)]]) {
    GPUVertex v = vertices[vertexID];
    RasterOut out;
    out.position = frame.viewProjection * float4(v.position, 1.0);
    out.worldPosition = v.position;
    out.normal = v.normal;
    out.albedo = v.albedo;
    out.emission = v.emission;
    return out;
}

fragment SurfelGBufferOut surfelGBufferFragment(
    RasterOut in [[stage_in]],
    constant FrameUniforms &frame [[buffer(1)]]) {
    SurfelGBufferOut out;
    float3 normal = normalize(in.normal);
    if (dot(normal, frame.cameraAndMode.xyz - in.worldPosition) < 0.0) {
        normal = -normal;
    }
    float emissive = dot(in.emission, in.emission) > 0.0 ? 1.0 : 0.0;
    out.worldPosition = half4(half3(in.worldPosition), half(1.0));
    out.normalEmission = half4(half3(normal), half(emissive));
    out.albedo = half4(half3(in.albedo), half(1.0));
    return out;
}

static bool surfelCellForPosition(float3 position,
                                  constant SurfelFrameUniforms &frame,
                                  thread uint3 &cell) {
    float3 gridPosition = (position - frame.gridMinCellSize.xyz) /
                          frame.gridMinCellSize.w;
    if (any(gridPosition < 0.0) ||
        any(gridPosition >= float3(frame.gridDimsCapacity.xyz))) return false;
    cell = uint3(floor(gridPosition));
    return true;
}

static uint surfelCellIndex(uint3 cell, uint3 dims) {
    return cell.x + dims.x * (cell.y + dims.y * cell.z);
}

static float3 sampleSurfelCache(
    float3 position, float3 normal,
    const device Surfel *surfels,
    device atomic_uint *surfelCounter,
    device atomic_uint *cellCounts,
    const device uint *cellIndices,
    constant SurfelFrameUniforms &frame,
    bool useLocalKernel,
    thread float &coverage) {
    uint3 cell;
    coverage = 0.0;
    if (!surfelCellForPosition(position, frame, cell)) return float3(0.0);
    uint liveCount = min(atomic_load_explicit(surfelCounter,
                         memory_order_relaxed), frame.viewportTileMax.w);
    uint3 dims = frame.gridDimsCapacity.xyz;
    uint capacity = frame.gridDimsCapacity.w;
    float3 accumulated = float3(0.0);
    float accumulatedWeight = 0.0;

    // The grid is only an acceleration structure. Gather candidates from the
    // query cell and its 26 world-space neighbors, then evaluate every surfel
    // against the actual pixel position and normal. No cell-average lighting
    // value is introduced, so crossing a cell boundary cannot create a step.
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 neighborSigned = int3(cell) + int3(x, y, z);
                if (any(neighborSigned < 0) ||
                    any(neighborSigned >= int3(dims))) continue;
                uint neighborIndex = surfelCellIndex(uint3(neighborSigned), dims);
                uint count = min(atomic_load_explicit(
                    cellCounts + neighborIndex, memory_order_relaxed), capacity);
                for (uint slot = 0u; slot < count; ++slot) {
                    uint surfelIndex = cellIndices[neighborIndex * capacity + slot];
                    if (surfelIndex >= liveCount) continue;
                    Surfel surfel = surfels[surfelIndex];
                    float3 rawNormal = surfel.normalConfidence.xyz;
                    // The filtered cache is empty on a surfel's spawn frame.
                    if (surfel.positionRadius.w <= 0.0 ||
                        surfel.irradianceSamples.w <= 0.0 ||
                        dot(rawNormal, rawNormal) < 0.25 ||
                        !all(isfinite(surfel.irradianceSamples.xyz))) continue;

                    float3 surfelNormal = normalize(rawNormal);
                    float3 delta = position - surfel.positionRadius.xyz;
                    float signedPlaneDistance = dot(delta, surfelNormal);
                    float tangentDistance = length(
                        delta - surfelNormal * signedPlaneDistance);
                    float radius = max(surfel.positionRadius.w, 0.001);
                    float support = radius * (useLocalKernel ? 1.15 : 1.35);
                    float radialWeight = 1.0 - smoothstep(
                        radius * 0.45, support, tangentDistance);
                    float normalDot = dot(normal, surfelNormal);
                    float normalWeight = smoothstep(
                        useLocalKernel ? 0.52 : 0.35,
                        useLocalKernel ? 0.94 : 0.86, normalDot);
                    float planeWeight = 1.0 - smoothstep(
                        max(radius * 0.10, 0.003),
                        max(radius * 0.58, 0.012),
                        abs(signedPlaneDistance));
                    float relation = saturate(
                        radialWeight * normalWeight * planeWeight);
                    float weight = relation * relation;
                    accumulated += surfel.irradianceSamples.xyz * weight;
                    accumulatedWeight += weight;
                    coverage = 1.0 - (1.0 - coverage) * (1.0 - relation);
                }
            }
        }
    }
    return accumulatedWeight > 1e-6
        ? accumulated / accumulatedWeight
        : float3(0.0);
}

static float3 sampleProbeIrradiance(
    float3 worldPosition,
    float3 normal,
    texture3d<half, access::sample> sh0,
    texture3d<half, access::sample> shX,
    texture3d<half, access::sample> shY,
    texture3d<half, access::sample> shZ,
    constant FrameUniforms &frame
) {
    float3 probeMin = frame.probeMinExposure.xyz;
    float3 spacing = frame.cellSize.xyz;
    float3 dims = float3(frame.probeDimsAndSubN.xyz);
    float3 grid = (worldPosition - probeMin) / spacing;
    grid = clamp(grid, float3(0.0), dims - 1.0);
    float3 uvw = (grid + 0.5) / dims;

    float3 c0 = float3(sh0.sample(volumeSampler, uvw).xyz);
    float3 cx = float3(shX.sample(volumeSampler, uvw).xyz);
    float3 cy = float3(shY.sample(volumeSampler, uvw).xyz);
    float3 cz = float3(shZ.sample(volumeSampler, uvw).xyz);

    constexpr float y0 = 0.2820947918;
    constexpr float y1 = 0.4886025119;
    constexpr float l0Kernel = M_PI_F;
    constexpr float l1Kernel = 2.0 * M_PI_F / 3.0;
    float3 irradiance = c0 * (y0 * l0Kernel);
    irradiance += (cx * normal.x + cy * normal.y + cz * normal.z)
                * (y1 * l1Kernel);
    return max(irradiance, float3(0.0));
}

static float2 octahedralEncode(float3 direction) {
    direction /= max(abs(direction.x) + abs(direction.y) + abs(direction.z),
                     1e-6);
    float2 encoded = direction.xy;
    if (direction.z < 0.0) {
        float2 old = encoded;
        encoded.x = (1.0 - abs(old.y)) * (old.x >= 0.0 ? 1.0 : -1.0);
        encoded.y = (1.0 - abs(old.x)) * (old.y >= 0.0 ? 1.0 : -1.0);
    }
    return encoded * 0.5 + 0.5;
}

static float3 evaluateProbeIrradiance(
    float3 uvw, float3 normal,
    texture3d<half, access::sample> sh0,
    texture3d<half, access::sample> shX,
    texture3d<half, access::sample> shY,
    texture3d<half, access::sample> shZ
) {
    float3 c0 = float3(sh0.sample(volumeSampler, uvw).xyz);
    float3 cx = float3(shX.sample(volumeSampler, uvw).xyz);
    float3 cy = float3(shY.sample(volumeSampler, uvw).xyz);
    float3 cz = float3(shZ.sample(volumeSampler, uvw).xyz);
    constexpr float y0 = 0.2820947918;
    constexpr float y1 = 0.4886025119;
    constexpr float l0Kernel = M_PI_F;
    constexpr float l1Kernel = 2.0 * M_PI_F / 3.0;
    return max(c0 * (y0 * l0Kernel) +
               (cx * normal.x + cy * normal.y + cz * normal.z) *
               (y1 * l1Kernel), float3(0.0));
}

static float3 sampleDDGIIrradiance(
    float3 worldPosition, float3 normal,
    texture3d<half, access::sample> sh0,
    texture3d<half, access::sample> shX,
    texture3d<half, access::sample> shY,
    texture3d<half, access::sample> shZ,
    texture2d_array<half, access::sample> depthMoments,
    constant FrameUniforms &frame
) {
    uint3 dims = frame.probeDimsAndSubN.xyz;
    float3 dimsF = float3(dims);
    float3 grid = clamp((worldPosition - frame.probeMinExposure.xyz) /
                        frame.cellSize.xyz,
                        float3(0.0), dimsF - 1.0001);
    uint3 base = min(uint3(floor(grid)), dims - 2u);
    float3 local = clamp(grid - float3(base), float3(0.0), float3(1.0));
    float3 accumulated = float3(0.0);
    float accumulatedWeight = 0.0;

    for (uint corner = 0u; corner < 8u; ++corner) {
        uint3 bit = uint3(corner & 1u, (corner >> 1u) & 1u,
                          (corner >> 2u) & 1u);
        uint3 probeCoord = base + bit;
        float3 axisWeight = mix(1.0 - local, local, float3(bit));
        float trilinearWeight = axisWeight.x * axisWeight.y * axisWeight.z;
        if (trilinearWeight <= 1e-6) continue;

        float3 probePosition = frame.probeMinExposure.xyz +
                               float3(probeCoord) * frame.cellSize.xyz;
        float3 probeToPoint = worldPosition - probePosition;
        float distanceToProbe = length(probeToPoint);
        if (distanceToProbe <= 1e-5) distanceToProbe = 1e-5;
        float3 probeRay = probeToPoint / distanceToProbe;
        float2 octUV = clamp(octahedralEncode(probeRay),
                             float2(0.001), float2(0.999));
        uint probeIndex = probeCoord.x + dims.x *
                          (probeCoord.y + dims.y * probeCoord.z);
        float2 moments = float2(
            depthMoments.sample(volumeSampler, octUV, probeIndex).xy);
        // Invalid probes have a cleared depth slice and must not contribute to
        // either radiance or the normalization denominator.
        if (moments.y <= 0.0) continue;

        float biasedDistance = max(distanceToProbe - 0.05, 0.0);
        float visibility = 1.0;
        if (biasedDistance > moments.x) {
            float variance = max(moments.y - moments.x * moments.x, 0.0005);
            float delta = biasedDistance - moments.x;
            visibility = variance / (variance + delta * delta);
            // VSM-style light-bleeding reduction. Keep a tiny floor so the
            // eight-probe transition stays stable under RG16F quantization.
            visibility = max(visibility * visibility, 0.03);
        }

        // Prefer probes on the same side of the surface. This is the standard
        // DDGI wrap-shading-normal term and complements the depth test at thin
        // walls where both probes can be close to the query point.
        float normalWeight = clamp((dot(normal, -probeRay) + 1.0) * 0.5,
                                   0.0, 1.0);
        normalWeight = max(normalWeight * normalWeight, 0.02);
        float weight = trilinearWeight * visibility * normalWeight;

        float3 probeUVW = (float3(probeCoord) + 0.5) / dimsF;
        accumulated += evaluateProbeIrradiance(
            probeUVW, normal, sh0, shX, shY, shZ) * weight;
        accumulatedWeight += weight;
    }

    return accumulatedWeight > 1e-6
        ? accumulated / accumulatedWeight
        : float3(0.0);
}

fragment float4 cornellFragment(
    RasterOut in [[stage_in]],
    constant FrameUniforms &frame [[buffer(1)]],
    texture3d<half, access::sample> sh0 [[texture(0)]],
    texture3d<half, access::sample> shX [[texture(1)]],
    texture3d<half, access::sample> shY [[texture(2)]],
    texture3d<half, access::sample> shZ [[texture(3)]],
    texture3d<half, access::sample> analyticOffset [[texture(4)]],
    texture3d<half, access::sample> mlpOffset [[texture(5)]],
    texture2d_array<half, access::sample> ddgiDepthMoments [[texture(6)]],
    const device Surfel *surfels [[buffer(3)]],
    device atomic_uint *surfelCounter [[buffer(4)]],
    device atomic_uint *surfelCellCounts [[buffer(5)]],
    const device uint *surfelCellIndices [[buffer(6)]],
    constant SurfelFrameUniforms &surfelFrame [[buffer(7)]]
) {
    float3 n = normalize(in.normal);
    // The Cornell walls are rendered double-sided. Flip the shading normal
    // when the camera orbits outside so the sample point moves to the wall's
    // exterior and exercises the outside probe layer.
    if (dot(n, frame.cameraAndMode.xyz - in.worldPosition) < 0.0) n = -n;
    if (dot(in.emission, in.emission) > 0.0) {
        float3 e = in.emission * frame.probeMinExposure.w;
        return float4(e / (1.0 + e), 1.0);
    }

    float3 p = in.worldPosition + n * 0.0025;
    uint mode = uint(frame.cameraAndMode.w + 0.5);
    if (mode == 1u || mode == 2u) {
        float3 cellCoord = (p - frame.probeMinExposure.xyz) / frame.cellSize.xyz;
        float3 cellDims = float3(frame.cellDimsAndFlags.xyz);
        float3 cell = clamp(floor(cellCoord), float3(0.0), cellDims - 1.0);
        float3 local = clamp(cellCoord - cell, float3(0.0), float3(1.0));
        float subN = float(frame.probeDimsAndSubN.w);
        float3 atlasDims = cellDims * subN;
        float3 atlasTexel = cell * subN + local * (subN - 1.0) + 0.5;
        float3 atlasUVW = atlasTexel / atlasDims;
        float3 normalizedOffset = mode == 1u
            ? float3(analyticOffset.sample(volumeSampler, atlasUVW).xyz)
            : float3(mlpOffset.sample(volumeSampler, atlasUVW).xyz);
        p += normalizedOffset * frame.cellSize.xyz;
    }

    float3 irradiance;
    if (mode == 3u) {
        irradiance = sampleDDGIIrradiance(
            p, n, sh0, shX, shY, shZ, ddgiDepthMoments, frame);
    } else if (mode == 4u) {
        float surfelCoverage = 0.0;
        float3 surfelIrradiance = sampleSurfelCache(
            p, n, surfels, surfelCounter, surfelCellCounts,
            surfelCellIndices, surfelFrame, true, surfelCoverage);
        // Use the probes only for the genuinely uncovered remainder. This is
        // continuous across both coverage gaps and world-cell boundaries.
        float3 probeFallback = sampleProbeIrradiance(
            p, n, sh0, shX, shY, shZ, frame);
        float cacheWeight = smoothstep(0.04, 0.42, surfelCoverage);
        irradiance = mix(probeFallback, surfelIrradiance, cacheWeight);
    } else {
        irradiance = sampleProbeIrradiance(p, n, sh0, shX, shY, shZ, frame);
    }
    float3 color = in.albedo * irradiance * (1.0 / M_PI_F);
    color *= frame.probeMinExposure.w;
    color = color / (1.0 + color);
    color = pow(max(color, float3(0.0)), float3(1.0 / 2.2));
    return float4(color, 1.0);
}

vertex ProbeSphereOut probeSphereVertex(
    uint vertexID [[vertex_id]], uint instanceID [[instance_id]],
    const device ProbeSphereVertex *vertices [[buffer(0)]],
    const device ProbeDebugInstance *instances [[buffer(1)]],
    constant FrameUniforms &frame [[buffer(2)]]) {
    ProbeSphereVertex sphereVertex = vertices[vertexID];
    ProbeDebugInstance instance = instances[instanceID];
    float radius = max(frame.cellSize.w, 0.01);
    float3 worldPosition = instance.position.xyz + sphereVertex.position * radius;
    ProbeSphereOut out;
    out.position = frame.viewProjection * float4(worldPosition, 1.0);
    out.normal = sphereVertex.normal;
    out.viewDirection = normalize(frame.cameraAndMode.xyz - worldPosition);
    out.sh0 = instance.sh0.xyz;
    out.shX = instance.shX.xyz;
    out.shY = instance.shY.xyz;
    out.shZ = instance.shZ.xyz;
    out.flags = instance.flags.xy;
    return out;
}

fragment float4 probeSphereFragment(ProbeSphereOut in [[stage_in]],
                                    constant FrameUniforms &frame [[buffer(2)]]) {
    float3 n = normalize(in.normal);
    float3 color;
    if (in.flags.x != 0u) {
        color = float3(1.0, 0.03, 0.78) * (0.55 + 0.45 * max(n.y, 0.0));
    } else {
        constexpr float y0 = 0.2820947918;
        constexpr float y1 = 0.4886025119;
        // The sphere normal is the queried direction, so the surface displays
        // the actual directional L1 radiance stored by this probe.
        color = in.sh0 * y0
              + (in.shX * n.x + in.shY * n.y + in.shZ * n.z) * y1;
        color = max(color, float3(0.0)) * frame.probeMinExposure.w;
        color = color / (1.0 + color);
        color = pow(max(color, float3(0.0)), float3(1.0 / 2.2));
    }
    float rim = pow(1.0 - max(dot(n, normalize(in.viewDirection)), 0.0), 3.0);
    float3 rimColor = in.flags.y != 0u ? float3(0.02, 0.82, 1.0)
                                       : float3(0.08);
    color = mix(color, rimColor, rim * 0.78);
    return float4(color, 1.0);
}

static uint pcgHash(uint value) {
    uint state = value * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static float randomFloat(thread uint &state) {
    state = pcgHash(state);
    return float(state) * (1.0 / 4294967296.0);
}

static PathHit pathClosestHit(float3 origin, float3 direction,
                              const device PathTraceTriangle *triangles,
                              uint triangleCount, float maxDistance) {
    PathHit best;
    best.valid = false;
    best.distance = maxDistance;
    for (uint i = 0; i < triangleCount; ++i) {
        PathTraceTriangle tri = triangles[i];
        float3 e1 = tri.b - tri.a;
        float3 e2 = tri.c - tri.a;
        float3 p = cross(direction, e2);
        float determinant = dot(e1, p);
        if (abs(determinant) < 1e-7) continue;
        float inverse = 1.0 / determinant;
        float3 tvec = origin - tri.a;
        float u = dot(tvec, p) * inverse;
        if (u < 0.0 || u > 1.0) continue;
        float3 q = cross(tvec, e1);
        float v = dot(direction, q) * inverse;
        if (v < 0.0 || u + v > 1.0) continue;
        float distance = dot(e2, q) * inverse;
        if (distance > 0.0005 && distance < best.distance) {
            best.valid = true;
            best.distance = distance;
            best.position = origin + direction * distance;
            best.normal = tri.normal;
            best.albedo = tri.albedo;
            best.emission = tri.emission;
        }
    }
    return best;
}

static bool pathOccluded(float3 origin, float3 target,
                         const device PathTraceTriangle *triangles,
                         uint triangleCount) {
    float3 delta = target - origin;
    float distance = length(delta);
    if (distance < 0.003) return false;
    return pathClosestHit(origin, delta / distance, triangles, triangleCount,
                          distance - 0.002).valid;
}

static float3 cosineHemisphere(float3 normal, thread uint &rng) {
    float u1 = randomFloat(rng);
    float u2 = randomFloat(rng);
    float r = sqrt(u1);
    float phi = 2.0 * M_PI_F * u2;
    float3 local = float3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
    float3 helper = abs(normal.y) < 0.95 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 tangent = normalize(cross(helper, normal));
    float3 bitangent = cross(normal, tangent);
    return normalize(tangent * local.x + bitangent * local.y + normal * local.z);
}

kernel void buildSurfelCoverage(
    uint2 pixel [[thread_position_in_grid]],
    texture2d<half, access::read> worldPositionTexture [[texture(0)]],
    texture2d<half, access::read> normalTexture [[texture(1)]],
    texture2d<half, access::write> coverageTexture [[texture(2)]],
    const device Surfel *surfels [[buffer(0)]],
    device atomic_uint *surfelCounter [[buffer(1)]],
    device atomic_uint *cellCounts [[buffer(2)]],
    const device uint *cellIndices [[buffer(3)]],
    constant SurfelFrameUniforms &frame [[buffer(4)]]) {
    if (pixel.x >= frame.viewportTileMax.x ||
        pixel.y >= frame.viewportTileMax.y) return;
    float4 positionSample = float4(worldPositionTexture.read(pixel));
    float4 normalSample = float4(normalTexture.read(pixel));
    if (positionSample.w <= 0.0 || normalSample.w > 0.5) {
        coverageTexture.write(half4(1.0), pixel);
        return;
    }

    uint3 cell;
    if (!surfelCellForPosition(positionSample.xyz, frame, cell)) {
        coverageTexture.write(half4(1.0), pixel);
        return;
    }
    uint liveCount = min(atomic_load_explicit(
        surfelCounter, memory_order_relaxed), frame.viewportTileMax.w);
    uint3 dims = frame.gridDimsCapacity.xyz;
    uint capacity = frame.gridDimsCapacity.w;
    float3 queryNormal = normalize(normalSample.xyz);
    float coverage = 0.0;
    // Coverage uses the same current+neighbor cell candidate search as the
    // runtime shading query. Each ID lives in exactly one primary cell.
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 neighborSigned = int3(cell) + int3(x, y, z);
                if (any(neighborSigned < 0) ||
                    any(neighborSigned >= int3(dims))) continue;
                uint neighborIndex = surfelCellIndex(uint3(neighborSigned), dims);
                uint count = min(atomic_load_explicit(
                    cellCounts + neighborIndex, memory_order_relaxed), capacity);
                for (uint slot = 0u; slot < count; ++slot) {
                    uint surfelIndex = cellIndices[
                        neighborIndex * capacity + slot];
                    if (surfelIndex >= liveCount) continue;
                    Surfel surfel = surfels[surfelIndex];
                    float3 rawNormal = surfel.normalConfidence.xyz;
                    float radius = surfel.positionRadius.w;
                    if (radius <= 0.0 || dot(rawNormal, rawNormal) < 0.25) continue;
                    float3 surfelNormal = normalize(rawNormal);
                    float3 delta = positionSample.xyz - surfel.positionRadius.xyz;
                    float signedPlaneDistance = dot(delta, surfelNormal);
                    float tangentDistance = length(
                        delta - surfelNormal * signedPlaneDistance);
                    float radialCoverage = 1.0 - smoothstep(
                        radius * 0.58, radius * 1.08, tangentDistance);
                    float normalCoverage = smoothstep(
                        0.52, 0.94, dot(queryNormal, surfelNormal));
                    float planeCoverage = 1.0 - smoothstep(
                        max(radius * 0.10, 0.003),
                        max(radius * 0.58, 0.012), abs(signedPlaneDistance));
                    float contribution = saturate(
                        radialCoverage * normalCoverage * planeCoverage);
                    coverage = 1.0 - (1.0 - coverage) * (1.0 - contribution);
                }
            }
        }
    }
    coverageTexture.write(half4(half(coverage)), pixel);
}

kernel void spawnSurfelsFromGBuffer(
    uint2 tile [[thread_position_in_grid]],
    texture2d<half, access::read> worldPositionTexture [[texture(0)]],
    texture2d<half, access::read> normalTexture [[texture(1)]],
    texture2d<half, access::read> albedoTexture [[texture(2)]],
    texture2d<half, access::read> coverageTexture [[texture(3)]],
    device atomic_uint *surfelCounter [[buffer(0)]],
    device Surfel *surfels [[buffer(1)]],
    device atomic_uint *cellCounts [[buffer(2)]],
    device uint *cellIndices [[buffer(3)]],
    constant SurfelFrameUniforms &frame [[buffer(4)]]) {
    uint tileSize = frame.viewportTileMax.z;
    uint tileCountX = (frame.viewportTileMax.x + tileSize - 1u) / tileSize;
    uint rng = pcgHash(tile.x + tile.y * tileCountX +
                       uint(frame.radiusRaysFrame.w) * 9781u + 0x9E3779B9u);
    // A randomized coverage threshold makes different tiles participate on
    // different iterations.  Negative thresholds skip work immediately;
    // positive thresholds progressively reject already-covered tiles.
    float randomizedThreshold = randomFloat(rng) * 2.30 - 1.40;
    if (randomizedThreshold <= 0.0) return;

    uint sampleCount = tileSize * tileSize;
    uint start = pcgHash(rng ^ 0xA511E9B3u) & (sampleCount - 1u);
    uint stride = (pcgHash(rng ^ 0x63D83595u) & (sampleCount - 1u)) | 1u;
    float lowestCoverage = 2.0;
    uint2 pixel = uint2(0u);
    bool found = false;
    // Random cyclic traversal gives unbiased tie-breaking when a tile starts
    // completely uncovered, while still selecting its true minimum.
    for (uint sample = 0u; sample < sampleCount; ++sample) {
        uint localIndex = (start + sample * stride) & (sampleCount - 1u);
        uint2 local = uint2(localIndex % tileSize, localIndex / tileSize);
        uint2 candidate = tile * tileSize + local;
        if (candidate.x >= frame.viewportTileMax.x ||
            candidate.y >= frame.viewportTileMax.y) continue;
        float candidateCoverage = float(coverageTexture.read(candidate).x);
        if (candidateCoverage < lowestCoverage) {
            lowestCoverage = candidateCoverage;
            pixel = candidate;
            found = true;
        }
    }
    if (!found || lowestCoverage >= randomizedThreshold) return;

    float4 positionSample = float4(worldPositionTexture.read(pixel));
    float4 normalSample = float4(normalTexture.read(pixel));
    if (positionSample.w <= 0.0 || normalSample.w > 0.5) return;

    float3 position = positionSample.xyz;
    float3 normal = normalize(normalSample.xyz);
    uint3 baseCell;
    if (!surfelCellForPosition(position, frame, baseCell)) return;

    uint2 radiusOffset = uint2(1u, 0u);
    uint2 rightPixel = min(pixel + radiusOffset,
                           frame.viewportTileMax.xy - 1u);
    uint2 downPixel = min(pixel + radiusOffset.yx,
                          frame.viewportTileMax.xy - 1u);
    float4 rightSample = float4(worldPositionTexture.read(rightPixel));
    float4 downSample = float4(worldPositionTexture.read(downPixel));
    float footprint = 0.0;
    float4 rightNormal = float4(normalTexture.read(rightPixel));
    float4 downNormal = float4(normalTexture.read(downPixel));
    if (rightSample.w > 0.0 && dot(normal, normalize(rightNormal.xyz)) > 0.75)
        footprint = max(footprint, length(rightSample.xyz - position));
    if (downSample.w > 0.0 && dot(normal, normalize(downNormal.xyz)) > 0.75)
        footprint = max(footprint, length(downSample.xyz - position));
    float radiusJitter = mix(0.82, 1.16, randomFloat(rng));
    float radius = clamp(footprint * float(tileSize) * 0.78 * radiusJitter,
                         frame.radiusRaysFrame.x,
                         min(frame.radiusRaysFrame.y,
                             frame.gridMinCellSize.w * 0.95));

    uint surfelIndex = atomic_fetch_add_explicit(
        surfelCounter, 1u, memory_order_relaxed);
    if (surfelIndex >= frame.viewportTileMax.w) return;
    Surfel surfel;
    surfel.positionRadius = float4(position + normal * 0.002, radius);
    surfel.normalConfidence = float4(normal, radius * 2.0);
    surfel.irradianceSamples = float4(0.0);
    surfel.albedoVariance = float4(float3(albedoTexture.read(pixel).xyz), 1.0);
    surfels[surfelIndex] = surfel;

    uint capacity = frame.gridDimsCapacity.w;
    // The uniform world-space grid owns compact ID lists only. A surfel ID is
    // stored in its center cell once; pixel queries explicitly gather the
    // neighboring cells and evaluate position/normal/radius continuously.
    uint cellIndex = surfelCellIndex(baseCell, frame.gridDimsCapacity.xyz);
    uint slot = atomic_fetch_add_explicit(
        cellCounts + cellIndex, 1u, memory_order_relaxed);
    if (slot < capacity) {
        cellIndices[cellIndex * capacity + slot] = surfelIndex;
    }
}

static float3 surfelDirectIrradiance(
    float3 position, float3 normal, thread uint &rng,
    const device PathTraceTriangle *triangles, uint triangleCount,
    constant PathTraceUniforms &frame) {
    float4 rect = frame.lightRect;
    float3 lightPosition = float3(
        mix(rect.x, rect.z, randomFloat(rng)),
        frame.lightYAndEmissionR.x - 0.0005,
        mix(rect.y, rect.w, randomFloat(rng)));
    float3 delta = lightPosition - position;
    float distanceSquared = max(dot(delta, delta), 1e-6);
    float3 wi = delta * rsqrt(distanceSquared);
    float surfaceCos = max(dot(normal, wi), 0.0);
    float lightCos = max(dot(float3(0, -1, 0), -wi), 0.0);
    float3 irradiance = float3(0.0);
    if (surfaceCos > 0.0 && lightCos > 0.0 &&
        !pathOccluded(position + normal * 0.0015, lightPosition,
                      triangles, triangleCount)) {
        float area = (rect.z - rect.x) * (rect.w - rect.y);
        irradiance += frame.lightYAndEmissionR.yzw *
                      (surfaceCos * lightCos * area / distanceSquared);
    }
    float3 outdoorWi = -normalize(frame.outdoorDirectionAndCosRadius.xyz);
    float outdoorCos = max(dot(normal, outdoorWi), 0.0);
    if (outdoorCos > 0.0 &&
        !pathClosestHit(position + normal * 0.0015, outdoorWi,
                        triangles, triangleCount, 100.0).valid) {
        irradiance += frame.outdoorIrradiance.xyz * outdoorCos;
    }
    return irradiance;
}

kernel void traceSurfelIrradiance(
    uint surfelIndex [[thread_position_in_grid]],
    device Surfel *surfels [[buffer(0)]],
    const device Surfel *previousFilteredSurfels [[buffer(1)]],
    device atomic_uint *surfelCounter [[buffer(2)]],
    device atomic_uint *cellCounts [[buffer(3)]],
    const device uint *cellIndices [[buffer(4)]],
    const device PathTraceTriangle *triangles [[buffer(5)]],
    constant PathTraceUniforms &pathFrame [[buffer(6)]],
    constant SurfelFrameUniforms &surfelFrame [[buffer(7)]]) {
    uint liveCount = min(atomic_load_explicit(
        surfelCounter, memory_order_relaxed), surfelFrame.viewportTileMax.w);
    if (surfelIndex >= liveCount) return;
    Surfel surfel = surfels[surfelIndex];
    float3 position = surfel.positionRadius.xyz;
    float3 normal = normalize(surfel.normalConfidence.xyz);
    uint triangleCount = pathFrame.resolutionSampleCount.w;
    uint frameIndex = uint(surfelFrame.radiusRaysFrame.w);
    uint rng = pcgHash(surfelIndex * 9781u + frameIndex * 6271u + 91u);
    uint rayCount = max(uint(surfelFrame.radiusRaysFrame.z), 1u);

    float3 estimate = surfelDirectIrradiance(
        position, normal, rng, triangles, triangleCount, pathFrame);
    float3 bounceIrradiance = float3(0.0);
    float nearDepthSum = 0.0;
    float nearDepthCount = 0.0;
    for (uint ray = 0u; ray < rayCount; ++ray) {
        float3 direction = cosineHemisphere(normal, rng);
        PathHit hit = pathClosestHit(position + normal * 0.0015, direction,
                                     triangles, triangleCount, 100.0);
        if (!hit.valid) continue;
        if (hit.distance < surfel.positionRadius.w * 2.0) {
            nearDepthSum += hit.distance;
            nearDepthCount += 1.0;
        }
        float3 outgoingRadiance;
        if (dot(hit.emission, hit.emission) > 0.0) {
            outgoingRadiance = hit.emission;
        } else {
            if (dot(hit.normal, -direction) < 0.0) hit.normal = -hit.normal;
            float3 hitIrradiance = surfelDirectIrradiance(
                hit.position, hit.normal, rng, triangles, triangleCount, pathFrame);
            float previousCoverage = 0.0;
            hitIrradiance += sampleSurfelCache(
                hit.position + hit.normal * 0.002, hit.normal,
                previousFilteredSurfels, surfelCounter, cellCounts,
                cellIndices, surfelFrame, true, previousCoverage);
            outgoingRadiance = hit.albedo * hitIrradiance * (1.0 / M_PI_F);
        }
        // Cosine-weighted sampling: Li*cos/pdf = Li*pi.
        bounceIrradiance += outgoingRadiance * M_PI_F;
    }
    estimate += bounceIrradiance / float(rayCount);

    float previousSamples = surfel.irradianceSamples.w;
    float blend = previousSamples < 1.0 ? 1.0
        : max(0.012, float(rayCount) / (previousSamples + float(rayCount)));
    float3 previous = surfel.irradianceSamples.xyz;
    float3 filtered = mix(previous, estimate, blend);
    float3 residual = estimate - filtered;
    float varianceSample = dot(residual, residual) * (1.0 / 3.0);
    surfel.irradianceSamples = float4(
        filtered, min(previousSamples + float(rayCount), 4096.0));
    surfel.albedoVariance.w = mix(surfel.albedoVariance.w,
                                  varianceSample, 0.2);
    surfel.normalConfidence.w = nearDepthCount > 0.0
        ? nearDepthSum / nearDepthCount
        : surfel.positionRadius.w * 2.0;
    surfels[surfelIndex] = surfel;
}

kernel void filterSurfelIrradiance(
    uint surfelIndex [[thread_position_in_grid]],
    const device Surfel *surfels [[buffer(0)]],
    device Surfel *filteredSurfels [[buffer(1)]],
    device atomic_uint *surfelCounter [[buffer(2)]],
    device atomic_uint *cellCounts [[buffer(3)]],
    const device uint *cellIndices [[buffer(4)]],
    constant SurfelFrameUniforms &frame [[buffer(5)]]) {
    uint liveCount = min(atomic_load_explicit(
        surfelCounter, memory_order_relaxed), frame.viewportTileMax.w);
    if (surfelIndex >= liveCount) return;
    Surfel surfel = surfels[surfelIndex];
    float coverage = 0.0;
    float3 shared = sampleSurfelCache(
        surfel.positionRadius.xyz + surfel.normalConfidence.xyz * 0.002,
        normalize(surfel.normalConfidence.xyz), surfels, surfelCounter,
        cellCounts, cellIndices, frame, false, coverage);
    // One-way, variance-guided sharing. Keep this deliberately conservative:
    // the raw temporal history remains untouched and high-frequency shadows
    // must survive in the filtered cache used by pixel queries.
    float sharing = clamp(sqrt(max(surfel.albedoVariance.w, 0.0)) * 0.30,
                          0.05, 0.32);
    if (coverage > 0.05) {
        surfel.irradianceSamples.xyz = mix(
            surfel.irradianceSamples.xyz, shared, sharing);
    }
    filteredSurfels[surfelIndex] = surfel;
}

vertex SurfelDebugOut surfelDebugVertex(
    uint vertexID [[vertex_id]], uint instanceID [[instance_id]],
    const device ProbeSphereVertex *vertices [[buffer(0)]],
    const device Surfel *surfels [[buffer(1)]],
    constant uint &debugMode [[buffer(2)]],
    constant FrameUniforms &frame [[buffer(3)]],
    constant SurfelFrameUniforms &surfelFrame [[buffer(4)]]) {
    SurfelDebugOut out;
    ProbeSphereVertex sphere = vertices[vertexID];
    Surfel surfel = surfels[instanceID];
    float debugRadius = clamp(surfel.positionRadius.w * 0.34, 0.018, 0.050);
    float3 world = surfel.positionRadius.xyz + sphere.position * debugRadius;
    out.position = frame.viewProjection * float4(world, 1.0);
    out.normal = sphere.normal;
    out.mode = debugMode;
    if (debugMode == 2u) {
        uint3 cell;
        if (surfelCellForPosition(surfel.positionRadius.xyz, surfelFrame, cell)) {
            uint cellIndex = surfelCellIndex(cell, surfelFrame.gridDimsCapacity.xyz);
            uint hash = pcgHash(cellIndex * 747796405u + 2891336453u);
            out.color = 0.22 + 0.78 * float3(
                float(hash & 255u), float((hash >> 8u) & 255u),
                float((hash >> 16u) & 255u)) * (1.0 / 255.0);
        } else {
            out.color = float3(1.0, 0.0, 1.0);
        }
    } else {
        out.color = surfel.irradianceSamples.xyz;
    }
    return out;
}

fragment float4 surfelDebugFragment(SurfelDebugOut in [[stage_in]]) {
    float lighting = 0.35 + 0.65 * max(normalize(in.normal).y, 0.0);
    float3 color = max(in.color, float3(0.0)) * lighting;
    if (in.mode != 2u) {
        color *= 0.95;
        color = color / (1.0 + color);
        color = pow(max(color, float3(0.0)), float3(1.0 / 2.2));
    }
    return float4(color, 1.0);
}

kernel void pathTraceKernel(
    uint2 gid [[thread_position_in_grid]],
    texture2d<float, access::read_write> accumulation [[texture(0)]],
    texture2d<float, access::write> output [[texture(1)]],
    const device PathTraceTriangle *triangles [[buffer(0)]],
    constant PathTraceUniforms &frame [[buffer(1)]]) {
    uint width = frame.resolutionSampleCount.x;
    uint height = frame.resolutionSampleCount.y;
    if (gid.x >= width || gid.y >= height) return;
    uint sampleIndex = frame.resolutionSampleCount.z;
    uint triangleCount = frame.resolutionSampleCount.w;
    uint rng = pcgHash(gid.x + gid.y * width + sampleIndex * 9781u + 17u);

    float2 jitter = float2(randomFloat(rng), randomFloat(rng));
    float2 uv = (float2(gid) + jitter) / float2(width, height);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 farPoint = frame.inverseViewProjection * float4(ndc, 1.0, 1.0);
    float3 origin = frame.cameraPosition.xyz;
    float3 direction = normalize(farPoint.xyz / farPoint.w - origin);

    float3 radiance = float3(0.0);
    float3 throughput = float3(1.0);
    constexpr uint maxBounces = 5u;
    for (uint bounce = 0; bounce < maxBounces; ++bounce) {
        PathHit hit = pathClosestHit(origin, direction, triangles, triangleCount, 100.0);
        if (!hit.valid) {
            // The directional key has a finite visible disk for primary rays.
            // Normalize radiance so its integral matches outdoorIrradiance.
            float3 outdoorDirection = normalize(
                frame.outdoorDirectionAndCosRadius.xyz);
            float cosRadius = frame.outdoorDirectionAndCosRadius.w;
            if (bounce == 0u && dot(direction, -outdoorDirection) >= cosRadius) {
                float projectedSolidAngle = M_PI_F * max(1.0 - cosRadius * cosRadius,
                                                         1e-4);
                radiance += throughput * frame.outdoorIrradiance.xyz
                          / projectedSolidAngle;
            }
            break;
        }
        if (dot(hit.emission, hit.emission) > 0.0) {
            // Directly visible emitter. Secondary emitter paths are handled by NEE.
            if (bounce == 0u) radiance += throughput * hit.emission;
            break;
        }
        if (dot(hit.normal, -direction) < 0.0) hit.normal = -hit.normal;

        float4 rect = frame.lightRect;
        float3 lightPosition = float3(
            mix(rect.x, rect.z, randomFloat(rng)),
            frame.lightYAndEmissionR.x - 0.0005,
            mix(rect.y, rect.w, randomFloat(rng)));
        float3 delta = lightPosition - hit.position;
        float distanceSquared = max(dot(delta, delta), 1e-6);
        float distance = sqrt(distanceSquared);
        float3 wi = delta / distance;
        float surfaceCos = max(dot(hit.normal, wi), 0.0);
        float lightCos = max(dot(float3(0, -1, 0), -wi), 0.0);
        if (surfaceCos > 0.0 && lightCos > 0.0 &&
            !pathOccluded(hit.position + hit.normal * 0.0015, lightPosition,
                          triangles, triangleCount)) {
            float area = (rect.z - rect.x) * (rect.w - rect.y);
            float geometry = surfaceCos * lightCos * area / distanceSquared;
            float3 lightEmission = frame.lightYAndEmissionR.yzw;
            radiance += throughput * hit.albedo * lightEmission
                      * (geometry / M_PI_F);
        }

        // Outdoor key NEE. Rays point back toward the source at z < -1;
        // the closed back wall therefore shadows all interior samples.
        float3 outdoorWi = -normalize(frame.outdoorDirectionAndCosRadius.xyz);
        float outdoorCos = max(dot(hit.normal, outdoorWi), 0.0);
        if (outdoorCos > 0.0 &&
            !pathClosestHit(hit.position + hit.normal * 0.0015, outdoorWi,
                            triangles, triangleCount, 100.0).valid) {
            radiance += throughput * hit.albedo * frame.outdoorIrradiance.xyz
                      * (outdoorCos / M_PI_F);
        }

        direction = cosineHemisphere(hit.normal, rng);
        origin = hit.position + hit.normal * 0.0015;
        throughput *= hit.albedo;
        if (bounce >= 2u) {
            float survival = clamp(max(throughput.x, max(throughput.y, throughput.z)),
                                   0.1, 0.95);
            if (randomFloat(rng) > survival) break;
            throughput /= survival;
        }
    }

    float4 previous = sampleIndex == 0u ? float4(0.0) : accumulation.read(gid);
    float4 sum = previous + float4(radiance, 1.0);
    accumulation.write(sum, gid);
    float3 color = sum.xyz / max(sum.w, 1.0);
    color *= 0.95;
    color = color / (1.0 + color);
    color = pow(max(color, float3(0.0)), float3(1.0 / 2.2));
    output.write(float4(color, 1.0), gid);
}

vertex FullscreenOut pathTracePresentVertex(uint vertexID [[vertex_id]]) {
    const float2 positions[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    float2 p = positions[vertexID];
    FullscreenOut out;
    out.position = float4(p, 0, 1);
    out.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fragment float4 pathTracePresentFragment(FullscreenOut in [[stage_in]],
                                         texture2d<half, access::sample> image [[texture(0)]]) {
    return float4(image.sample(volumeSampler, in.uv));
}
