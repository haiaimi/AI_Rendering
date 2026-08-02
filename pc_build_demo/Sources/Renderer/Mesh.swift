import Metal
import simd

struct Vertex {
    var position: float3
    var normal: float3
    var texCoord: float2
}

struct DrawObject {
    var mesh: Mesh
    var transform: float4x4
    var materialIndex: Int
    var name: String
    var selected: Bool = false
    var buildStep: BuildStep? = nil
    var installTransform: float4x4 = matrix_identity_float4x4
    var stagingTransform: float4x4 = matrix_identity_float4x4
    var stagingRotation: float4x4 = matrix_identity_float4x4
    var isStatic: Bool = false
    var prevTransform: float4x4 = matrix_identity_float4x4
    var parentIndex: Int? = nil
    var localInstall: float4x4 = matrix_identity_float4x4
    var localStaging: float4x4 = matrix_identity_float4x4
    /// 是否写入 Shadow Map（地板等只接收、不投射）
    var castsShadow: Bool = true
    var isTransparent: Bool = false
}

final class Mesh {
    let vertexBuffer: MTLBuffer
    let indexBuffer: MTLBuffer?
    let indexCount: Int
    let vertexCount: Int
    let useIndexed: Bool
    let boundsMin: float3
    let boundsMax: float3

    init(device: MTLDevice, vertices: [Vertex], indices: [UInt16]? = nil) {
        vertexCount = vertices.count
        boundsMin = vertices.reduce(float3(repeating: .greatestFiniteMagnitude)) {
            simd_min($0, $1.position)
        }
        boundsMax = vertices.reduce(float3(repeating: -.greatestFiniteMagnitude)) {
            simd_max($0, $1.position)
        }
        vertexBuffer = device.makeBuffer(
            bytes: vertices, length: MemoryLayout<Vertex>.stride * vertices.count
        )!
        if let indices = indices, !indices.isEmpty {
            indexCount = indices.count
            indexBuffer = device.makeBuffer(
                bytes: indices, length: MemoryLayout<UInt16>.stride * indices.count
            )
            useIndexed = true
        } else {
            indexCount = vertices.count
            indexBuffer = nil
            useIndexed = false
        }
    }

    // MARK: - Procedural primitives

    static func box(device: MTLDevice, size: float3) -> Mesh {
        let hx = size.x / 2, hy = size.y / 2, hz = size.z / 2
        let verts: [Vertex] = [
            // Front
            Vertex(position: float3(-hx,-hy, hz), normal: float3(0,0,1), texCoord: float2(0,1)),
            Vertex(position: float3( hx,-hy, hz), normal: float3(0,0,1), texCoord: float2(1,1)),
            Vertex(position: float3( hx, hy, hz), normal: float3(0,0,1), texCoord: float2(1,0)),
            Vertex(position: float3(-hx, hy, hz), normal: float3(0,0,1), texCoord: float2(0,0)),
            // Back
            Vertex(position: float3( hx,-hy,-hz), normal: float3(0,0,-1), texCoord: float2(0,1)),
            Vertex(position: float3(-hx,-hy,-hz), normal: float3(0,0,-1), texCoord: float2(1,1)),
            Vertex(position: float3(-hx, hy,-hz), normal: float3(0,0,-1), texCoord: float2(1,0)),
            Vertex(position: float3( hx, hy,-hz), normal: float3(0,0,-1), texCoord: float2(0,0)),
            // Top
            Vertex(position: float3(-hx, hy, hz), normal: float3(0,1,0), texCoord: float2(0,1)),
            Vertex(position: float3( hx, hy, hz), normal: float3(0,1,0), texCoord: float2(1,1)),
            Vertex(position: float3( hx, hy,-hz), normal: float3(0,1,0), texCoord: float2(1,0)),
            Vertex(position: float3(-hx, hy,-hz), normal: float3(0,1,0), texCoord: float2(0,0)),
            // Bottom
            Vertex(position: float3(-hx,-hy,-hz), normal: float3(0,-1,0), texCoord: float2(0,1)),
            Vertex(position: float3( hx,-hy,-hz), normal: float3(0,-1,0), texCoord: float2(1,1)),
            Vertex(position: float3( hx,-hy, hz), normal: float3(0,-1,0), texCoord: float2(1,0)),
            Vertex(position: float3(-hx,-hy, hz), normal: float3(0,-1,0), texCoord: float2(0,0)),
            // Right
            Vertex(position: float3( hx,-hy, hz), normal: float3(1,0,0), texCoord: float2(0,1)),
            Vertex(position: float3( hx,-hy,-hz), normal: float3(1,0,0), texCoord: float2(1,1)),
            Vertex(position: float3( hx, hy,-hz), normal: float3(1,0,0), texCoord: float2(1,0)),
            Vertex(position: float3( hx, hy, hz), normal: float3(1,0,0), texCoord: float2(0,0)),
            // Left
            Vertex(position: float3(-hx,-hy,-hz), normal: float3(-1,0,0), texCoord: float2(0,1)),
            Vertex(position: float3(-hx,-hy, hz), normal: float3(-1,0,0), texCoord: float2(1,1)),
            Vertex(position: float3(-hx, hy, hz), normal: float3(-1,0,0), texCoord: float2(1,0)),
            Vertex(position: float3(-hx, hy,-hz), normal: float3(-1,0,0), texCoord: float2(0,0)),
        ]
        let indices: [UInt16] = (0..<6).flatMap { face -> [UInt16] in
            let b = UInt16(face * 4)
            return [b, b+1, b+2, b, b+2, b+3]
        }
        return Mesh(device: device, vertices: verts, indices: indices)
    }

    static func plane(device: MTLDevice, width: Float, depth: Float) -> Mesh {
        let hw = width / 2, hd = depth / 2
        let verts: [Vertex] = [
            Vertex(position: float3(-hw, 0, -hd), normal: float3(0,1,0), texCoord: float2(0,0)),
            Vertex(position: float3( hw, 0, -hd), normal: float3(0,1,0), texCoord: float2(1,0)),
            Vertex(position: float3( hw, 0,  hd), normal: float3(0,1,0), texCoord: float2(1,1)),
            Vertex(position: float3(-hw, 0,  hd), normal: float3(0,1,0), texCoord: float2(0,1)),
        ]
        return Mesh(device: device, vertices: verts, indices: [0,1,2, 0,2,3])
    }

    static func cylinder(device: MTLDevice, radius: Float, height: Float, segments: Int = 16) -> Mesh {
        var verts: [Vertex] = []
        var indices: [UInt16] = []
        let halfH = height / 2

        for i in 0..<segments {
            let a0 = Float(i) / Float(segments) * 2 * .pi
            let a1 = Float(i + 1) / Float(segments) * 2 * .pi
            let x0 = cos(a0) * radius, z0 = sin(a0) * radius
            let x1 = cos(a1) * radius, z1 = sin(a1) * radius
            let n0 = normalize(float3(x0, 0, z0))
            let n1 = normalize(float3(x1, 0, z1))
            let base = UInt16(verts.count)
            verts += [
                Vertex(position: float3(x0, -halfH, z0), normal: n0, texCoord: float2(0,1)),
                Vertex(position: float3(x1, -halfH, z1), normal: n1, texCoord: float2(1,1)),
                Vertex(position: float3(x1,  halfH, z1), normal: n1, texCoord: float2(1,0)),
                Vertex(position: float3(x0,  halfH, z0), normal: n0, texCoord: float2(0,0)),
            ]
            indices += [base, base+1, base+2, base, base+2, base+3]
        }
        return Mesh(device: device, vertices: verts, indices: indices)
    }
}
