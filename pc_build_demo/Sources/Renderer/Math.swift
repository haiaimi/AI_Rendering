import simd

typealias float4x4 = simd_float4x4
typealias float3x3 = simd_float3x3
typealias float3 = SIMD3<Float>
typealias float4 = SIMD4<Float>
typealias float2 = SIMD2<Float>

struct Math {
    static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> float4x4 {
        let y = 1 / tan(fovY * 0.5)
        let x = y / aspect
        return float4x4(columns: (
            float4(x, 0, 0, 0),
            float4(0, y, 0, 0),
            float4(0, 0, far / (near - far), -1),
            float4(0, 0, near * far / (near - far), 0)
        ))
    }

    static func lookAt(eye: float3, center: float3, up: float3) -> float4x4 {
        let f = normalize(center - eye)
        let s = normalize(cross(f, up))
        let u = cross(s, f)
        return float4x4(columns: (
            float4(s.x, u.x, -f.x, 0),
            float4(s.y, u.y, -f.y, 0),
            float4(s.z, u.z, -f.z, 0),
            float4(-dot(s, eye), -dot(u, eye), dot(f, eye), 1)
        ))
    }

    static func translation(_ t: float3) -> float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = float4(t, 1)
        return m
    }

    static func scale(_ s: float3) -> float4x4 {
        float4x4(columns: (
            float4(s.x, 0, 0, 0),
            float4(0, s.y, 0, 0),
            float4(0, 0, s.z, 0),
            float4(0, 0, 0, 1)
        ))
    }

    static func rotationY(_ angle: Float) -> float4x4 {
        let c = cos(angle), s = sin(angle)
        return float4x4(columns: (
            float4(c, 0, s, 0),
            float4(0, 1, 0, 0),
            float4(-s, 0, c, 0),
            float4(0, 0, 0, 1)
        ))
    }

    static func rotationX(_ angle: Float) -> float4x4 {
        let c = cos(angle), s = sin(angle)
        return float4x4(columns: (
            float4(1, 0, 0, 0),
            float4(0, c, -s, 0),
            float4(0, s, c, 0),
            float4(0, 0, 0, 1)
        ))
    }

    static func rotationZ(_ angle: Float) -> float4x4 {
        let c = cos(angle), s = sin(angle)
        return float4x4(columns: (
            float4(c, -s, 0, 0),
            float4(s, c, 0, 0),
            float4(0, 0, 1, 0),
            float4(0, 0, 0, 1)
        ))
    }

    static func transform(translation t: float3 = .zero, rotation: float4x4 = matrix_identity_float4x4,
                          scale s: float3 = float3(1, 1, 1)) -> float4x4 {
        translation(t) * rotation * scale(s)
    }

    static func lerp(_ a: float3, _ b: float3, _ t: Float) -> float3 { a + (b - a) * t }

    static func smoothstep(_ t: Float) -> Float {
        let x = max(0, min(1, t))
        return x * x * (3 - 2 * x)
    }

    static func easeOutCubic(_ t: Float) -> Float {
        let x = max(0, min(1, t))
        return 1 - pow(1 - x, 3)
    }

    static func easeInOutCubic(_ t: Float) -> Float {
        let x = max(0, min(1, t))
        return x < 0.5 ? 4 * x * x * x : 1 - pow(-2 * x + 2, 3) / 2
    }

    static func decomposeTranslation(_ m: float4x4) -> float3 {
        float3(m.columns.3.x, m.columns.3.y, m.columns.3.z)
    }

    static func lerpTransform(_ a: float4x4, _ b: float4x4, _ t: Float) -> float4x4 {
        let ta = decomposeTranslation(a)
        let tb = decomposeTranslation(b)
        let pos = lerp(ta, tb, t)
        // Blend rotation via quaternion slerp approximation for small angles
        let rotA = float3x3(columns: (
            float3(a.columns.0.x, a.columns.0.y, a.columns.0.z),
            float3(a.columns.1.x, a.columns.1.y, a.columns.1.z),
            float3(a.columns.2.x, a.columns.2.y, a.columns.2.z)
        ))
        let rotB = float3x3(columns: (
            float3(b.columns.0.x, b.columns.0.y, b.columns.0.z),
            float3(b.columns.1.x, b.columns.1.y, b.columns.1.z),
            float3(b.columns.2.x, b.columns.2.y, b.columns.2.z)
        ))
        let rot = rotA + (rotB - rotA) * t
        return float4x4(columns: (
            float4(rot.columns.0, 0),
            float4(rot.columns.1, 0),
            float4(rot.columns.2, 0),
            float4(pos, 1)
        ))
    }

    /// 正交投影：view 空间沿 -Z 看向场景，深度映射到 [0, 1]（与 lookAt + Metal 深度一致）
    static func orthographic(left: Float, right: Float, bottom: Float, top: Float,
                             near: Float, far: Float) -> float4x4 {
        float4x4(columns: (
            float4(2 / (right - left), 0, 0, 0),
            float4(0, 2 / (top - bottom), 0, 0),
            float4(0, 0, 1 / (near - far), 0),
            float4(-(right + left) / (right - left),
                   -(top + bottom) / (top - bottom),
                   near / (near - far), 1)
        ))
    }

    /// Halton 低差异序列用于 TAA / MetalFX 抖动
    static func halton(index: Int, base: Int) -> Float {
        var f: Float = 1, r: Float = 0, i = index
        while i > 0 {
            f /= Float(base)
            r += f * Float(i % base)
            i /= base
        }
        return r
    }

    static func jitterOffset(frame: Int, size: float2) -> float2 {
        let i = frame % 16
        let x = (halton(index: i + 1, base: 2) - 0.5) / size.x
        let y = (halton(index: i + 1, base: 3) - 0.5) / size.y
        return float2(x * 2, y * 2)
    }

    static func applyJitter(to proj: float4x4, jitter: float2) -> float4x4 {
        var m = proj
        m.columns.2.x += jitter.x
        m.columns.2.y += jitter.y
        return m
    }

    static func normalMatrix(from m: float4x4) -> float4x4 {
        let upper = float3x3(columns: (
            float3(m.columns.0.x, m.columns.0.y, m.columns.0.z),
            float3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
            float3(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        ))
        let inv = upper.inverse
        return float4x4(columns: (
            float4(inv.columns.0, 0),
            float4(inv.columns.1, 0),
            float4(inv.columns.2, 0),
            float4(0, 0, 0, 1)
        ))
    }
}
