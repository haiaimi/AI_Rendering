import simd

final class Camera {
    /// 对准机箱前方装机台
    var target = float3(0.18, 0.30, -0.36)
    var yaw: Float = -0.28
    var pitch: Float = -0.16
    var distance: Float = 1.05
    var fov: Float = .pi / 4
    var near: Float = 0.01
    var far: Float = 50
    var position = float3(0, 0.8, 3.5)
    var userControlled = false

    func viewMatrix() -> float4x4 {
        let offset = float3(
            distance * cos(pitch) * sin(yaw),
            distance * sin(pitch) + 0.22,
            distance * cos(pitch) * cos(yaw)
        )
        position = target + offset
        return Math.lookAt(eye: position, center: target, up: float3(0, 1, 0))
    }

    func projMatrix(aspect: Float) -> float4x4 {
        Math.perspective(fovY: fov, aspect: aspect, near: near, far: far)
    }

    func orbit(deltaX: Float, deltaY: Float) {
        userControlled = true
        yaw += deltaX * 0.01
        pitch = max(-0.8, min(0.8, pitch + deltaY * 0.01))
    }

    func zoom(_ delta: Float) {
        userControlled = true
        distance = max(0.65, min(2.5, distance + delta))
    }

    func autoOrbit(deltaTime: Float) {
        guard !userControlled else { return }
        yaw += deltaTime * 0.08
    }

    func resetOrbit() {
        userControlled = false
        target = float3(0.18, 0.30, -0.36)
        yaw = -0.28
        pitch = -0.16
        distance = 1.05
    }
}
