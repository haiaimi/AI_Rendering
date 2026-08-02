import Foundation
import simd

struct ProbeGrid {
    // Cornell room is [-1,1] x [0,2] x [-1,1]. Keep one complete probe
    // layer outside every closed wall so inside/outside light leaking can be
    // inspected directly. The open front (+z) is covered as well.
    let minimum = SIMD3<Float>(-1.25, -0.25, -1.25)
    let maximum = SIMD3<Float>(1.25, 2.25, 1.25)
    let dimensions = SIMD3<Int32>(8, 8, 8)
    let subN: Int32 = 5

    var cellDimensions: SIMD3<Int32> { dimensions &- 1 }
    var spacing: SIMD3<Float> {
        (maximum - minimum) /
        SIMD3<Float>(Float(dimensions.x - 1),
                     Float(dimensions.y - 1),
                     Float(dimensions.z - 1))
    }
    var probeCount: Int { Int(dimensions.x * dimensions.y * dimensions.z) }
    var atlasDimensions: SIMD3<Int32> { cellDimensions &* subN }

    func probeIndex(_ x: Int32, _ y: Int32, _ z: Int32) -> Int {
        Int(x + dimensions.x * (y + dimensions.y * z))
    }

    func probePosition(_ x: Int32, _ y: Int32, _ z: Int32) -> SIMD3<Float> {
        minimum + SIMD3<Float>(Float(x), Float(y), Float(z)) * spacing
    }
}

struct ProbeDebugInstance {
    var position: SIMD4<Float>
    var sh0: SIMD4<Float>
    var shX: SIMD4<Float>
    var shY: SIMD4<Float>
    var shZ: SIMD4<Float>
    // x = invalid/inside solid, y = outside Cornell room.
    var flags: SIMD4<UInt32>
}

struct OffsetDataset {
    var positions: [SIMD3<Float>]
    var targets: [SIMD3<Float>]
    // Maximum target jump to the six atlas neighbours. This ranks sharp
    // visibility transitions that ordinary uniform MSE tends to ignore.
    var discontinuityScores: [Float]
    var packedSnorm: [Int8]
    var atlasDimensions: SIMD3<Int32>
    var activeFraction: Float
}

struct DDGIDepthData {
    // One octahedral RG16F slice per probe: R = E[d], G = E[d²].
    var moments: [SIMD2<Float>]
    var resolution: Int
    var maxDistance: Float

    var gpuBytes: Int {
        moments.count * 2 * MemoryLayout<Float16>.size
    }
}

struct BakedProbeData {
    // Coefficient order: L0, L1-x, L1-y, L1-z. Alpha is unused.
    var coefficients: [[SIMD4<Float>]]
    var valid: [Bool]
    var debugInstances: [ProbeDebugInstance]
    var offsets: OffsetDataset
    var ddgiDepth: DDGIDepthData
}

private struct DemoRNG {
    var state: UInt64

    mutating func nextUInt() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    mutating func nextFloat() -> Float {
        Float(nextUInt() >> 40) / Float(1 << 24)
    }
}

private struct RayHit {
    var distance: Float
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
    var albedo: SIMD3<Float>
    var emission: SIMD3<Float>
}

final class ProbeBaker {
    let scene: CornellScene
    let grid: ProbeGrid

    init(scene: CornellScene, grid: ProbeGrid) {
        self.scene = scene
        self.grid = grid
    }

    func bake(raysPerProbe: Int = 384, bounceDepth: Int = 2) -> BakedProbeData {
        print("[Bake] \(grid.dimensions.x)x\(grid.dimensions.y)x\(grid.dimensions.z) " +
              "probes, \(raysPerProbe) rays/probe, \(bounceDepth) diffuse bounces")
        let count = grid.probeCount
        var coeffs = Array(repeating: Array(repeating: SIMD4<Float>(repeating: 0),
                                            count: count), count: 4)
        var valid = Array(repeating: true, count: count)
        let y0: Float = 0.2820947918
        let y1: Float = 0.4886025119
        let goldenAngle: Float = 2.3999632297
        let scale = 4 * Float.pi / Float(raysPerProbe)

        for z in 0..<grid.dimensions.z {
            for y in 0..<grid.dimensions.y {
                for x in 0..<grid.dimensions.x {
                    let index = grid.probeIndex(x, y, z)
                    let position = grid.probePosition(x, y, z)
                    if scene.solidBoxes.contains(where: { $0.contains(position) }) {
                        valid[index] = false
                        continue
                    }
                    var rng = DemoRNG(state: UInt64(index + 1) &* 0xD1B54A32D192ED03)
                    let phase = rng.nextFloat() * 2 * Float.pi
                    var sums = Array(repeating: SIMD3<Float>(repeating: 0), count: 4)
                    for sample in 0..<raysPerProbe {
                        let fy = 1 - 2 * (Float(sample) + 0.5) / Float(raysPerProbe)
                        let radial = sqrt(max(0, 1 - fy * fy))
                        let phi = goldenAngle * Float(sample) + phase
                        let direction = SIMD3<Float>(cos(phi) * radial,
                                                     fy,
                                                     sin(phi) * radial)
                        let radiance = traceRadiance(
                            origin: position, direction: direction,
                            depth: bounceDepth, allowOutdoorDisk: true,
                            rng: &rng)
                        sums[0] += radiance * y0
                        sums[1] += radiance * (y1 * direction.x)
                        sums[2] += radiance * (y1 * direction.y)
                        sums[3] += radiance * (y1 * direction.z)
                    }
                    for c in 0..<4 {
                        let v = sums[c] * scale
                        coeffs[c][index] = SIMD4<Float>(v.x, v.y, v.z, 0)
                    }
                }
            }
            print("[Bake] probe slice \(z + 1)/\(grid.dimensions.z)")
        }

        var debugInstances: [ProbeDebugInstance] = []
        debugInstances.reserveCapacity(count)
        var outsideCount = 0
        var outsideL0Energy: Float = 0
        for z in 0..<grid.dimensions.z {
            for y in 0..<grid.dimensions.y {
                for x in 0..<grid.dimensions.x {
                    let i = grid.probeIndex(x, y, z)
                    let p = grid.probePosition(x, y, z)
                    let outsideRoom = p.x < -1 || p.x > 1 ||
                                      p.y < 0 || p.y > 2 ||
                                      p.z < -1 || p.z > 1
                    if outsideRoom {
                        outsideCount += 1
                        let c0 = coeffs[0][i]
                        outsideL0Energy += c0.x + c0.y + c0.z
                    }
                    debugInstances.append(ProbeDebugInstance(
                        position: SIMD4<Float>(p.x, p.y, p.z, 1),
                        sh0: coeffs[0][i], shX: coeffs[1][i],
                        shY: coeffs[2][i], shZ: coeffs[3][i],
                        flags: SIMD4<UInt32>(valid[i] ? 0 : 1,
                                             outsideRoom ? 1 : 0, 0, 0)))
                }
            }
        }
        print(String(format: "[Bake] outside probes %d, average L0 RGB sum %.5f",
                     outsideCount,
                     outsideL0Energy / Float(max(outsideCount, 1))))
        let ddgiDepth = bakeDDGIDepthMoments(validProbes: valid)
        let offsets = buildOffsetDataset(validProbes: valid)
        print(String(format: "[Offset] atlas %dx%dx%d, active texels %.1f%%",
                     offsets.atlasDimensions.x, offsets.atlasDimensions.y,
                     offsets.atlasDimensions.z, offsets.activeFraction * 100))
        return BakedProbeData(coefficients: coeffs, valid: valid,
                              debugInstances: debugInstances, offsets: offsets,
                              ddgiDepth: ddgiDepth)
    }

    private func bakeDDGIDepthMoments(
        validProbes: [Bool], resolution: Int = 12,
        samplesPerTexel: Int = 4, maxDistance: Float = 8
    ) -> DDGIDepthData {
        precondition(samplesPerTexel == 4)
        let texelsPerProbe = resolution * resolution
        var moments = Array(repeating: SIMD2<Float>(repeating: 0),
                            count: grid.probeCount * texelsPerProbe)
        let subpixelOffsets: [SIMD2<Float>] = [
            SIMD2<Float>(0.25, 0.25), SIMD2<Float>(0.75, 0.25),
            SIMD2<Float>(0.25, 0.75), SIMD2<Float>(0.75, 0.75)
        ]

        for z in 0..<grid.dimensions.z {
            for y in 0..<grid.dimensions.y {
                for x in 0..<grid.dimensions.x {
                    let probeIndex = grid.probeIndex(x, y, z)
                    if !validProbes[probeIndex] { continue }
                    let origin = grid.probePosition(x, y, z)
                    let sliceBase = probeIndex * texelsPerProbe
                    for ty in 0..<resolution {
                        for tx in 0..<resolution {
                            var mean: Float = 0
                            var meanSquared: Float = 0
                            for offset in subpixelOffsets {
                                let uv = (SIMD2<Float>(Float(tx), Float(ty)) + offset) /
                                         Float(resolution)
                                let direction = octahedralDecode(uv * 2 - 1)
                                let distance = closestHit(
                                    origin: origin, direction: direction,
                                    maximumDistance: maxDistance)?.distance ?? maxDistance
                                mean += distance
                                meanSquared += distance * distance
                            }
                            let inverseSamples = 1 / Float(samplesPerTexel)
                            moments[sliceBase + tx + resolution * ty] = SIMD2<Float>(
                                mean * inverseSamples, meanSquared * inverseSamples)
                        }
                    }
                }
            }
            print("[DDGI] depth-moment slice \(z + 1)/\(grid.dimensions.z)")
        }

        // Variance shadow maps require prefilterable moments. A compact 3×3
        // tent filter removes oct-texel projection facets while preserving the
        // mean/second-moment pair used by Chebyshev at runtime.
        var filtered = moments
        let kernel = [1 as Float, 2, 1]
        for probeIndex in 0..<grid.probeCount where validProbes[probeIndex] {
            let sliceBase = probeIndex * texelsPerProbe
            for ty in 0..<resolution {
                for tx in 0..<resolution {
                    var sum = SIMD2<Float>(repeating: 0)
                    var weightSum: Float = 0
                    for ky in -1...1 {
                        for kx in -1...1 {
                            let sx = min(max(tx + kx, 0), resolution - 1)
                            let sy = min(max(ty + ky, 0), resolution - 1)
                            let weight = kernel[kx + 1] * kernel[ky + 1]
                            sum += moments[sliceBase + sx + resolution * sy] * weight
                            weightSum += weight
                        }
                    }
                    filtered[sliceBase + tx + resolution * ty] = sum / weightSum
                }
            }
        }
        moments = filtered

        let result = DDGIDepthData(moments: moments, resolution: resolution,
                                   maxDistance: maxDistance)
        print(String(format:
            "[DDGI] %d probes × %dx%d oct depth, 4 rays/texel + tent filter, RG16F %.1f KiB",
            grid.probeCount, resolution, resolution,
            Float(result.gpuBytes) / 1024))
        return result
    }

    private func octahedralDecode(_ encoded: SIMD2<Float>) -> SIMD3<Float> {
        var direction = SIMD3<Float>(encoded.x, encoded.y,
                                     1 - abs(encoded.x) - abs(encoded.y))
        if direction.z < 0 {
            let oldX = direction.x
            let oldY = direction.y
            direction.x = (1 - abs(oldY)) * (oldX >= 0 ? 1 : -1)
            direction.y = (1 - abs(oldX)) * (oldY >= 0 ? 1 : -1)
        }
        return simd_normalize(direction)
    }

    private func traceRadiance(
        origin: SIMD3<Float>, direction: SIMD3<Float>, depth: Int,
        allowOutdoorDisk: Bool,
        rng: inout DemoRNG
    ) -> SIMD3<Float> {
        guard var hit = closestHit(origin: origin, direction: direction,
                                   maximumDistance: 100) else {
            let outdoor = scene.outdoorLight
            let insideDisk = simd_dot(direction, outdoor.sourceDirection) >=
                             cos(outdoor.angularRadius)
            return allowOutdoorDisk && insideDisk
                ? outdoor.diskRadiance
                : SIMD3<Float>(repeating: 0)
        }
        if simd_dot(hit.emission, hit.emission) > 0 {
            return hit.emission
        }
        if simd_dot(hit.normal, -direction) < 0 { hit.normal = -hit.normal }
        let direct = sampleAreaLight(at: hit, rng: &rng) +
                     sampleOutdoorLight(at: hit)
        if depth <= 0 { return direct }

        let bounceDirection = cosineHemisphere(normal: hit.normal, rng: &rng)
        let bounced = traceRadiance(origin: hit.position + hit.normal * 0.0015,
                                    direction: bounceDirection,
                                    depth: depth - 1,
                                    allowOutdoorDisk: false, rng: &rng)
        return direct + hit.albedo * bounced
    }

    private func sampleOutdoorLight(at hit: RayHit) -> SIMD3<Float> {
        let outdoor = scene.outdoorLight
        let wi = outdoor.sourceDirection
        let surfaceCos = max(simd_dot(hit.normal, wi), 0)
        if surfaceCos <= 0 { return SIMD3<Float>(repeating: 0) }
        let shadowOrigin = hit.position + hit.normal * 0.0015
        if closestHit(origin: shadowOrigin, direction: wi,
                      maximumDistance: 100) != nil {
            return SIMD3<Float>(repeating: 0)
        }
        return hit.albedo * outdoor.irradiance * (surfaceCos / Float.pi)
    }

    private func sampleAreaLight(at hit: RayHit, rng: inout DemoRNG) -> SIMD3<Float> {
        let light = scene.light
        let lx = light.minimum.x + (light.maximum.x - light.minimum.x) * rng.nextFloat()
        let lz = light.minimum.y + (light.maximum.y - light.minimum.y) * rng.nextFloat()
        let lightPosition = SIMD3<Float>(lx, light.y - 0.0005, lz)
        let delta = lightPosition - hit.position
        let distanceSquared = max(simd_length_squared(delta), 1e-6)
        let distance = sqrt(distanceSquared)
        let wi = delta / distance
        let surfaceCos = max(simd_dot(hit.normal, wi), 0)
        let lightCos = max(simd_dot(SIMD3<Float>(0, -1, 0), -wi), 0)
        if surfaceCos <= 0 || lightCos <= 0 { return SIMD3<Float>(repeating: 0) }
        if isOccluded(origin: hit.position + hit.normal * 0.0015,
                      target: lightPosition) {
            return SIMD3<Float>(repeating: 0)
        }
        let geometry = surfaceCos * lightCos * light.area / distanceSquared
        return hit.albedo * light.emission * (geometry / Float.pi)
    }

    private func cosineHemisphere(normal n: SIMD3<Float>,
                                  rng: inout DemoRNG) -> SIMD3<Float> {
        let u1 = rng.nextFloat()
        let u2 = rng.nextFloat()
        let r = sqrt(u1)
        let phi = 2 * Float.pi * u2
        let local = SIMD3<Float>(r * cos(phi), r * sin(phi), sqrt(max(0, 1 - u1)))
        let helper = abs(n.y) < 0.95 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
        let tangent = simd_normalize(simd_cross(helper, n))
        let bitangent = simd_cross(n, tangent)
        return simd_normalize(tangent * local.x + bitangent * local.y + n * local.z)
    }

    private func closestHit(origin: SIMD3<Float>, direction: SIMD3<Float>,
                            maximumDistance: Float) -> RayHit? {
        var bestDistance = maximumDistance
        var best: RayHit?
        for triangle in scene.triangles {
            let e1 = triangle.b - triangle.a
            let e2 = triangle.c - triangle.a
            let p = simd_cross(direction, e2)
            let determinant = simd_dot(e1, p)
            if abs(determinant) < 1e-7 { continue }
            let inverse = 1 / determinant
            let tvec = origin - triangle.a
            let u = simd_dot(tvec, p) * inverse
            if u < 0 || u > 1 { continue }
            let q = simd_cross(tvec, e1)
            let v = simd_dot(direction, q) * inverse
            if v < 0 || u + v > 1 { continue }
            let distance = simd_dot(e2, q) * inverse
            if distance > 0.0005 && distance < bestDistance {
                bestDistance = distance
                best = RayHit(distance: distance,
                              position: origin + direction * distance,
                              normal: triangle.normal,
                              albedo: triangle.albedo,
                              emission: triangle.emission)
            }
        }
        return best
    }

    private func isOccluded(origin: SIMD3<Float>, target: SIMD3<Float>) -> Bool {
        let delta = target - origin
        let distance = simd_length(delta)
        if distance < 0.002 { return false }
        return closestHit(origin: origin, direction: delta / distance,
                          maximumDistance: distance - 0.002) != nil
    }

    private func buildOffsetDataset(validProbes: [Bool]) -> OffsetDataset {
        let atlas = grid.atlasDimensions
        let texelCount = Int(atlas.x * atlas.y * atlas.z)
        var positions = Array(repeating: SIMD3<Float>(repeating: 0), count: texelCount)
        var targets = Array(repeating: SIMD3<Float>(repeating: 0), count: texelCount)
        var packed = Array(repeating: Int8(0), count: texelCount * 4)
        var activeCount = 0
        let cellDims = grid.cellDimensions
        let subN = grid.subN

        func atlasIndex(_ x: Int32, _ y: Int32, _ z: Int32) -> Int {
            Int(x + atlas.x * (y + atlas.y * z))
        }

        for cz in 0..<cellDims.z {
            for cy in 0..<cellDims.y {
                for cx in 0..<cellDims.x {
                    for sz in 0..<subN {
                        for sy in 0..<subN {
                            for sx in 0..<subN {
                                let local = SIMD3<Float>(Float(sx), Float(sy), Float(sz)) /
                                    Float(subN - 1)
                                let cell = SIMD3<Float>(Float(cx), Float(cy), Float(cz))
                                let p = grid.minimum + (cell + local) * grid.spacing
                                let ax = cx * subN + sx
                                let ay = cy * subN + sy
                                let az = cz * subN + sz
                                let outputIndex = atlasIndex(ax, ay, az)
                                positions[outputIndex] = (p - grid.minimum) /
                                    (grid.maximum - grid.minimum)

                                var weightedTarget = SIMD3<Float>(repeating: 0)
                                var visibleWeight: Float = 0
                                for corner in 0..<8 {
                                    let bx = Int32(corner & 1)
                                    let by = Int32((corner >> 1) & 1)
                                    let bz = Int32((corner >> 2) & 1)
                                    let wx = bx == 0 ? 1 - local.x : local.x
                                    let wy = by == 0 ? 1 - local.y : local.y
                                    let wz = bz == 0 ? 1 - local.z : local.z
                                    let weight = wx * wy * wz
                                    if weight <= 0 { continue }
                                    let probeIndex = grid.probeIndex(cx + bx, cy + by, cz + bz)
                                    if !validProbes[probeIndex] { continue }
                                    let probePosition = grid.probePosition(cx + bx, cy + by, cz + bz)
                                    if isOccluded(origin: p, target: probePosition) { continue }
                                    weightedTarget += probePosition * weight
                                    visibleWeight += weight
                                }

                                var normalizedOffset = SIMD3<Float>(repeating: 0)
                                if visibleWeight > 1e-6 {
                                    let target = weightedTarget / visibleWeight
                                    normalizedOffset = (target - p) / grid.spacing
                                    normalizedOffset = simd_clamp(
                                        normalizedOffset,
                                        SIMD3<Float>(repeating: -1),
                                        SIMD3<Float>(repeating: 1))
                                }
                                targets[outputIndex] = normalizedOffset
                                if simd_length_squared(normalizedOffset) > 1e-5 {
                                    activeCount += 1
                                }
                                let base = outputIndex * 4
                                packed[base + 0] = quantizeSnorm(normalizedOffset.x)
                                packed[base + 1] = quantizeSnorm(normalizedOffset.y)
                                packed[base + 2] = quantizeSnorm(normalizedOffset.z)
                                packed[base + 3] = 0
                            }
                        }
                    }
                }
            }
        }
        var discontinuityScores = Array(repeating: Float(0), count: texelCount)
        let neighbourOffsets = [
            SIMD3<Int32>(-1, 0, 0), SIMD3<Int32>(1, 0, 0),
            SIMD3<Int32>(0, -1, 0), SIMD3<Int32>(0, 1, 0),
            SIMD3<Int32>(0, 0, -1), SIMD3<Int32>(0, 0, 1)
        ]
        var discontinuityCount = 0
        for z in 0..<atlas.z {
            for y in 0..<atlas.y {
                for x in 0..<atlas.x {
                    let index = atlasIndex(x, y, z)
                    var maximumJump: Float = 0
                    for delta in neighbourOffsets {
                        let neighbour = SIMD3<Int32>(x, y, z) &+ delta
                        if neighbour.x < 0 || neighbour.y < 0 || neighbour.z < 0 ||
                           neighbour.x >= atlas.x || neighbour.y >= atlas.y ||
                           neighbour.z >= atlas.z { continue }
                        let neighbourIndex = atlasIndex(
                            neighbour.x, neighbour.y, neighbour.z)
                        maximumJump = max(maximumJump, simd_length(
                            targets[index] - targets[neighbourIndex]))
                    }
                    discontinuityScores[index] = maximumJump
                    if maximumJump > 0.10 { discontinuityCount += 1 }
                }
            }
        }
        print(String(format:
            "[Offset] %d high-gradient texels (six-neighbour jump > 0.10)",
            discontinuityCount))
        return OffsetDataset(positions: positions, targets: targets,
                             discontinuityScores: discontinuityScores,
                             packedSnorm: packed, atlasDimensions: atlas,
                             activeFraction: Float(activeCount) / Float(texelCount))
    }
}

func quantizeSnorm(_ value: Float) -> Int8 {
    let q = Int(round(max(-1, min(1, value)) * 127))
    return Int8(clamping: q)
}
