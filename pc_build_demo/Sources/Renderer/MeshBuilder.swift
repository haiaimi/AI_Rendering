import Metal
import simd

/// 可合并的网格构建器，用于拼装复杂模型
struct MeshBuilder {
    private(set) var vertices: [Vertex] = []
    private(set) var indices: [UInt16] = []

    mutating func addBoxClean(center: float3, size: float3, uvScale: float2 = float2(1, 1)) {
        let hx = size.x / 2, hy = size.y / 2, hz = size.z / 2
        let c = center
        let faceData: [(float3, [float3])] = [
            (float3(0,0,1),  [float3(-hx,-hy, hz), float3(hx,-hy, hz), float3(hx,hy,hz), float3(-hx,hy,hz)]),
            (float3(0,0,-1), [float3(hx,-hy,-hz), float3(-hx,-hy,-hz), float3(-hx,hy,-hz), float3(hx,hy,-hz)]),
            (float3(0,1,0),  [float3(-hx,hy,hz), float3(hx,hy,hz), float3(hx,hy,-hz), float3(-hx,hy,-hz)]),
            (float3(0,-1,0), [float3(-hx,-hy,-hz), float3(hx,-hy,-hz), float3(hx,-hy,hz), float3(-hx,-hy,hz)]),
            (float3(1,0,0),  [float3(hx,-hy,hz), float3(hx,-hy,-hz), float3(hx,hy,-hz), float3(hx,hy,hz)]),
            (float3(-1,0,0), [float3(-hx,-hy,-hz), float3(-hx,-hy,hz), float3(-hx,hy,hz), float3(-hx,hy,-hz)]),
        ]
        let uvs: [float2] = [float2(0,1), float2(1,1), float2(1,0), float2(0,0)]
        for (n, corners) in faceData {
            let b = UInt16(vertices.count)
            for (i, p) in corners.enumerated() {
                vertices.append(Vertex(position: p + c, normal: n, texCoord: uvs[i] * uvScale))
            }
            indices += [b, b+1, b+2, b, b+2, b+3]
        }
    }

    /// 具有真实平面倒角的盒体；主表面、12 条斜边和 8 个角均有独立法线。
    mutating func addBeveledBox(center c: float3, size: float3, bevel requestedBevel: Float,
                                uvScale: float2 = float2(1, 1)) {
        let h = size * 0.5
        let b = min(max(requestedBevel, 0.0001), min(h.x, min(h.y, h.z)) * 0.45)
        let ix = h.x - b, iy = h.y - b, iz = h.z - b

        func p(_ x: Float, _ y: Float, _ z: Float) -> float3 { c + float3(x, y, z) }
        func signed(_ magnitude: Float, _ sign: Float) -> Float { magnitude * sign }

        // 六个内缩主表面。
        addQuad(a: p(-ix,-iy, h.z), b: p( ix,-iy, h.z), c: p( ix, iy, h.z), d: p(-ix, iy, h.z), normal: float3(0,0,1))
        addQuad(a: p( ix,-iy,-h.z), b: p(-ix,-iy,-h.z), c: p(-ix, iy,-h.z), d: p( ix, iy,-h.z), normal: float3(0,0,-1))
        addQuad(a: p(-ix, h.y, iz), b: p( ix, h.y, iz), c: p( ix, h.y,-iz), d: p(-ix, h.y,-iz), normal: float3(0,1,0))
        addQuad(a: p(-ix,-h.y,-iz), b: p( ix,-h.y,-iz), c: p( ix,-h.y, iz), d: p(-ix,-h.y, iz), normal: float3(0,-1,0))
        addQuad(a: p( h.x,-iy, iz), b: p( h.x,-iy,-iz), c: p( h.x, iy,-iz), d: p( h.x, iy, iz), normal: float3(1,0,0))
        addQuad(a: p(-h.x,-iy,-iz), b: p(-h.x,-iy, iz), c: p(-h.x, iy, iz), d: p(-h.x, iy,-iz), normal: float3(-1,0,0))

        // 沿 X、Y、Z 的 12 条倒角带。
        for sy in [-1 as Float, 1] {
            for sz in [-1 as Float, 1] {
                let n = normalize(float3(0, sy, sz))
                addQuad(a: p(-ix, signed(h.y,sy), signed(iz,sz)),
                        b: p( ix, signed(h.y,sy), signed(iz,sz)),
                        c: p( ix, signed(iy,sy), signed(h.z,sz)),
                        d: p(-ix, signed(iy,sy), signed(h.z,sz)), normal: n)
            }
        }
        for sx in [-1 as Float, 1] {
            for sz in [-1 as Float, 1] {
                let n = normalize(float3(sx, 0, sz))
                addQuad(a: p(signed(h.x,sx), -iy, signed(iz,sz)),
                        b: p(signed(ix,sx), -iy, signed(h.z,sz)),
                        c: p(signed(ix,sx),  iy, signed(h.z,sz)),
                        d: p(signed(h.x,sx),  iy, signed(iz,sz)), normal: n)
            }
        }
        for sx in [-1 as Float, 1] {
            for sy in [-1 as Float, 1] {
                let n = normalize(float3(sx, sy, 0))
                addQuad(a: p(signed(h.x,sx), signed(iy,sy), -iz),
                        b: p(signed(ix,sx), signed(h.y,sy), -iz),
                        c: p(signed(ix,sx), signed(h.y,sy),  iz),
                        d: p(signed(h.x,sx), signed(iy,sy),  iz), normal: n)
            }
        }

        // 三角角帽。
        for sx in [-1 as Float, 1] {
            for sy in [-1 as Float, 1] {
                for sz in [-1 as Float, 1] {
                    let n = normalize(float3(sx, sy, sz))
                    let base = UInt16(vertices.count)
                    vertices += [
                        Vertex(position: p(signed(h.x,sx), signed(iy,sy), signed(iz,sz)), normal: n, texCoord: .zero),
                        Vertex(position: p(signed(ix,sx), signed(h.y,sy), signed(iz,sz)), normal: n, texCoord: float2(1,0)),
                        Vertex(position: p(signed(ix,sx), signed(iy,sy), signed(h.z,sz)), normal: n, texCoord: float2(0.5,1)),
                    ]
                    indices += [base, base+1, base+2]
                }
            }
        }
    }

    mutating func addQuad(a: float3, b: float3, c: float3, d: float3, normal: float3) {
        let base = UInt16(vertices.count)
        let pts = [a, b, c, d]
        let uvs: [float2] = [float2(0,0), float2(1,0), float2(1,1), float2(0,1)]
        for i in 0..<4 {
            vertices.append(Vertex(position: pts[i], normal: normal, texCoord: uvs[i]))
        }
        indices += [base, base+1, base+2, base, base+2, base+3]
    }

    mutating func addCylinder(center: float3, radius: Float, height: Float, segments: Int = 20,
                              axis: float3 = float3(0, 1, 0)) {
        let halfH = height / 2
        let up = normalize(axis)
        let right = abs(up.y) < 0.99 ? normalize(cross(float3(0, 1, 0), up)) : float3(1, 0, 0)
        let forward = cross(up, right)

        for i in 0..<segments {
            let a0 = Float(i) / Float(segments) * 2 * .pi
            let a1 = Float(i + 1) / Float(segments) * 2 * .pi
            let d0 = right * cos(a0) + forward * sin(a0)
            let d1 = right * cos(a1) + forward * sin(a1)
            let p0b = center - up * halfH + d0 * radius
            let p1b = center - up * halfH + d1 * radius
            let p1t = center + up * halfH + d1 * radius
            let p0t = center + up * halfH + d0 * radius
            let base = UInt16(vertices.count)
            vertices += [
                Vertex(position: p0b, normal: d0, texCoord: float2(0, 1)),
                Vertex(position: p1b, normal: d1, texCoord: float2(1, 1)),
                Vertex(position: p1t, normal: d1, texCoord: float2(1, 0)),
                Vertex(position: p0t, normal: d0, texCoord: float2(0, 0)),
            ]
            indices += [base, base+1, base+2, base, base+2, base+3]
        }
    }

    mutating func addCylinderCapped(center: float3, radius: Float, height: Float,
                                    segments: Int = 20, axis: float3 = float3(0, 1, 0)) {
        addCylinder(center: center, radius: radius, height: height, segments: segments, axis: axis)
        let up = normalize(axis)
        let right = abs(up.y) < 0.99 ? normalize(cross(float3(0, 1, 0), up)) : float3(1, 0, 0)
        let forward = cross(up, right)
        for side in [-1 as Float, 1] {
            let capNormal = up * side
            let capCenter = center + up * (height * 0.5 * side)
            for i in 0..<segments {
                let a0 = Float(i) / Float(segments) * 2 * .pi
                let a1 = Float(i + 1) / Float(segments) * 2 * .pi
                let p0 = capCenter + (right * cos(a0) + forward * sin(a0)) * radius
                let p1 = capCenter + (right * cos(a1) + forward * sin(a1)) * radius
                let base = UInt16(vertices.count)
                vertices += [
                    Vertex(position: capCenter, normal: capNormal, texCoord: float2(0.5, 0.5)),
                    Vertex(position: side > 0 ? p0 : p1, normal: capNormal, texCoord: float2(0, 0)),
                    Vertex(position: side > 0 ? p1 : p0, normal: capNormal, texCoord: float2(1, 0)),
                ]
                indices += [base, base + 1, base + 2]
            }
        }
    }

    mutating func addSlotFrame(center: float3, length: Float, width: Float,
                               height: Float, wall: Float) {
        addBoxClean(center: center + float3(0, width * 0.5 - wall * 0.5, 0),
                    size: float3(length, wall, height))
        addBoxClean(center: center - float3(0, width * 0.5 - wall * 0.5, 0),
                    size: float3(length, wall, height))
        addBoxClean(center: center - float3(length * 0.5 - wall * 0.5, 0, 0),
                    size: float3(wall, width, height))
        addBoxClean(center: center + float3(length * 0.5 - wall * 0.5, 0, 0),
                    size: float3(wall, width, height))
    }

    /// 三次 Bezier 曲线管，用于电源线和数据线。
    mutating func addBezierTube(p0: float3, p1: float3, p2: float3, p3: float3,
                                radius: Float, segments: Int = 24, radialSegments: Int = 8) {
        let start = vertices.count
        for i in 0...segments {
            let t = Float(i) / Float(segments)
            let u = 1 - t
            let centerA = p0 * (u * u * u)
            let centerB = p1 * (3 * u * u * t)
            let centerC = p2 * (3 * u * t * t)
            let centerD = p3 * (t * t * t)
            let center = centerA + centerB + centerC + centerD
            let tangentA = (p1 - p0) * (3 * u * u)
            let tangentB = (p2 - p1) * (6 * u * t)
            let tangentC = (p3 - p2) * (3 * t * t)
            let tangent = normalize(tangentA + tangentB + tangentC)
            let reference = abs(tangent.y) < 0.92 ? float3(0,1,0) : float3(1,0,0)
            let right = normalize(cross(reference, tangent))
            let up = normalize(cross(tangent, right))
            for j in 0..<radialSegments {
                let angle = Float(j) / Float(radialSegments) * 2 * .pi
                let radial = right * Float(cos(angle)) + up * Float(sin(angle))
                let normal = normalize(radial)
                vertices.append(Vertex(position: center + normal * radius, normal: normal,
                                       texCoord: float2(t * 6, Float(j) / Float(radialSegments))))
            }
        }
        for i in 0..<segments {
            for j in 0..<radialSegments {
                let next = (j + 1) % radialSegments
                let a = UInt16(start + i * radialSegments + j)
                let b = UInt16(start + i * radialSegments + next)
                let c = UInt16(start + (i + 1) * radialSegments + next)
                let d = UInt16(start + (i + 1) * radialSegments + j)
                indices += [a,b,c, a,c,d]
            }
        }
    }

    mutating func addTorus(center: float3, majorR: Float, minorR: Float,
                           segs: Int = 24, tubeSegs: Int = 12,
                           axis: float3 = float3(0, 1, 0)) {
        let up = normalize(axis)
        let right = abs(up.y) < 0.99 ? normalize(cross(float3(0, 1, 0), up)) : float3(1, 0, 0)
        let forward = normalize(cross(up, right))
        for i in 0..<segs {
            let u0 = Float(i) / Float(segs) * 2 * .pi
            let u1 = Float(i + 1) / Float(segs) * 2 * .pi
            for j in 0..<tubeSegs {
                let v0 = Float(j) / Float(tubeSegs) * 2 * .pi
                let v1 = Float(j + 1) / Float(tubeSegs) * 2 * .pi
                let pts = [ (u0,v0), (u1,v0), (u1,v1), (u0,v1) ]
                let base = UInt16(vertices.count)
                for (u, v) in pts {
                    let cu = cos(u), su = sin(u), cv = cos(v), sv = sin(v)
                    let radial = right * cu + forward * su
                    let ring = radial * majorR
                    let normal = normalize(radial * cv + up * sv)
                    let pos = center + ring + normal * minorR
                    vertices.append(Vertex(position: pos, normal: normal, texCoord: float2(u / .pi, v / .pi)))
                }
                indices += [base, base+1, base+2, base, base+2, base+3]
            }
        }
    }

    mutating func addFinStack(origin: float3, count: Int, spacing: Float, finSize: float3) {
        for i in 0..<count {
            let off = float3(0, Float(i) * spacing, 0)
            addBoxClean(center: origin + off + float3(0, finSize.y / 2, 0), size: finSize)
        }
    }

    func build(device: MTLDevice) -> Mesh {
        precondition(vertices.count <= Int(UInt16.max),
                     "MeshBuilder exceeded UInt16 vertex limit; split the mesh into parts")
        return Mesh(device: device, vertices: vertices, indices: indices)
    }
}
