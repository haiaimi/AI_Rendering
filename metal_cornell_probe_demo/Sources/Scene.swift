import Foundation
import simd

struct GPUVertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
    var albedo: SIMD3<Float>
    var emission: SIMD3<Float>
}

struct ProbeSphereVertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
}

enum ProbeSphereMesh {
    static func make(latitudeBands: Int = 10,
                     longitudeBands: Int = 16) -> [ProbeSphereVertex] {
        func point(latitude: Int, longitude: Int) -> SIMD3<Float> {
            let theta = Float.pi * Float(latitude) / Float(latitudeBands)
            let phi = 2 * Float.pi * Float(longitude) / Float(longitudeBands)
            return SIMD3<Float>(sin(theta) * cos(phi),
                                cos(theta),
                                sin(theta) * sin(phi))
        }
        var result: [ProbeSphereVertex] = []
        result.reserveCapacity(latitudeBands * longitudeBands * 6)
        for latitude in 0..<latitudeBands {
            for longitude in 0..<longitudeBands {
                let p00 = point(latitude: latitude, longitude: longitude)
                let p10 = point(latitude: latitude + 1, longitude: longitude)
                let p01 = point(latitude: latitude, longitude: longitude + 1)
                let p11 = point(latitude: latitude + 1, longitude: longitude + 1)
                for p in [p00, p10, p11, p00, p11, p01] {
                    result.append(ProbeSphereVertex(position: p, normal: p))
                }
            }
        }
        return result
    }
}

struct BakeTriangle {
    var a: SIMD3<Float>
    var b: SIMD3<Float>
    var c: SIMD3<Float>
    var normal: SIMD3<Float>
    var albedo: SIMD3<Float>
    var emission: SIMD3<Float>
}

struct SolidBox {
    var minimum: SIMD3<Float>
    var maximum: SIMD3<Float>

    func contains(_ p: SIMD3<Float>, margin: Float = 0.001) -> Bool {
        all(p .> minimum + SIMD3<Float>(repeating: margin)) &&
        all(p .< maximum - SIMD3<Float>(repeating: margin))
    }
}

struct AreaLight {
    var minimum: SIMD2<Float> // x, z
    var maximum: SIMD2<Float>
    var y: Float
    var emission: SIMD3<Float>

    var area: Float {
        (maximum.x - minimum.x) * (maximum.y - minimum.y)
    }
}

struct DirectionalLight {
    // Direction in which photons travel. The source direction seen from a
    // shaded point is therefore -direction.
    var direction: SIMD3<Float>
    var irradiance: SIMD3<Float>
    var angularRadius: Float

    var sourceDirection: SIMD3<Float> { -direction }

    // Give the otherwise delta directional light a small visible disk for
    // primary probe/camera rays. Its integrated irradiance remains unchanged.
    var diskRadiance: SIMD3<Float> {
        let projectedSolidAngle = Float.pi * max(1 - cos(angularRadius) * cos(angularRadius),
                                                 1e-4)
        return irradiance / projectedSolidAngle
    }
}

struct CornellScene {
    var vertices: [GPUVertex] = []
    var triangles: [BakeTriangle] = []
    var solidBoxes: [SolidBox] = []
    var light: AreaLight
    var outdoorLight: DirectionalLight

    static func make(outdoorLightEnabled: Bool = false) -> CornellScene {
        let white = SIMD3<Float>(0.73, 0.73, 0.70)
        let red = SIMD3<Float>(0.63, 0.055, 0.045)
        let green = SIMD3<Float>(0.055, 0.45, 0.075)
        let black = SIMD3<Float>(repeating: 0)
        let light = AreaLight(
            minimum: SIMD2<Float>(-0.38, -0.38),
            maximum: SIMD2<Float>(0.38, 0.30),
            y: 1.992,
            emission: SIMD3<Float>(17.0, 15.5, 12.5)
        )
        // A cool outdoor key starts behind the closed back wall (z < -1) and
        // travels toward +z with a slight downward tilt. The solid back wall
        // should light on its exterior side while shielding the room interior.
        let outdoorLight = DirectionalLight(
            direction: simd_normalize(SIMD3<Float>(0.08, -0.16, 1.0)),
            irradiance: outdoorLightEnabled
                ? SIMD3<Float>(7.0, 7.8, 9.5)
                : SIMD3<Float>(repeating: 0),
            angularRadius: 14 * Float.pi / 180
        )
        var scene = CornellScene(light: light, outdoorLight: outdoorLight)

        // Room: front (z=1) is open toward the camera.
        scene.addQuad(
            SIMD3<Float>(-1, 0, 1), SIMD3<Float>(1, 0, 1),
            SIMD3<Float>(1, 0, -1), SIMD3<Float>(-1, 0, -1),
            normal: SIMD3<Float>(0, 1, 0), albedo: white, emission: black)
        scene.addQuad(
            SIMD3<Float>(-1, 2, -1), SIMD3<Float>(1, 2, -1),
            SIMD3<Float>(1, 2, 1), SIMD3<Float>(-1, 2, 1),
            normal: SIMD3<Float>(0, -1, 0), albedo: white, emission: black)
        scene.addQuad(
            SIMD3<Float>(-1, 0, -1), SIMD3<Float>(1, 0, -1),
            SIMD3<Float>(1, 2, -1), SIMD3<Float>(-1, 2, -1),
            normal: SIMD3<Float>(0, 0, 1), albedo: white, emission: black)
        scene.addQuad(
            SIMD3<Float>(-1, 0, -1), SIMD3<Float>(-1, 2, -1),
            SIMD3<Float>(-1, 2, 1), SIMD3<Float>(-1, 0, 1),
            normal: SIMD3<Float>(1, 0, 0), albedo: red, emission: black)
        scene.addQuad(
            SIMD3<Float>(1, 0, 1), SIMD3<Float>(1, 2, 1),
            SIMD3<Float>(1, 2, -1), SIMD3<Float>(1, 0, -1),
            normal: SIMD3<Float>(-1, 0, 0), albedo: green, emission: black)

        scene.addQuad(
            SIMD3<Float>(light.minimum.x, light.y, light.minimum.y),
            SIMD3<Float>(light.maximum.x, light.y, light.minimum.y),
            SIMD3<Float>(light.maximum.x, light.y, light.maximum.y),
            SIMD3<Float>(light.minimum.x, light.y, light.maximum.y),
            normal: SIMD3<Float>(0, -1, 0),
            albedo: SIMD3<Float>(repeating: 1), emission: light.emission)

        // Axis-aligned Cornell blocks deliberately intersect some probes. Those
        // invalid dark probes make the interpolation leak easy to inspect.
        scene.addBox(
            minimum: SIMD3<Float>(-0.78, 0.0, -0.10),
            maximum: SIMD3<Float>(-0.08, 0.62, 0.60),
            albedo: white)
        scene.addBox(
            minimum: SIMD3<Float>(0.12, 0.0, -0.72),
            maximum: SIMD3<Float>(0.72, 1.22, 0.05),
            albedo: SIMD3<Float>(0.70, 0.69, 0.64))
        return scene
    }

    private mutating func addTriangle(
        _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>,
        normal: SIMD3<Float>, albedo: SIMD3<Float>, emission: SIMD3<Float>
    ) {
        vertices.append(GPUVertex(position: a, normal: normal,
                                  albedo: albedo, emission: emission))
        vertices.append(GPUVertex(position: b, normal: normal,
                                  albedo: albedo, emission: emission))
        vertices.append(GPUVertex(position: c, normal: normal,
                                  albedo: albedo, emission: emission))
        triangles.append(BakeTriangle(a: a, b: b, c: c, normal: normal,
                                      albedo: albedo, emission: emission))
    }

    private mutating func addQuad(
        _ a: SIMD3<Float>, _ b: SIMD3<Float>,
        _ c: SIMD3<Float>, _ d: SIMD3<Float>,
        normal: SIMD3<Float>, albedo: SIMD3<Float>, emission: SIMD3<Float>
    ) {
        addTriangle(a, b, c, normal: normal, albedo: albedo, emission: emission)
        addTriangle(a, c, d, normal: normal, albedo: albedo, emission: emission)
    }

    private mutating func addBox(
        minimum mn: SIMD3<Float>, maximum mx: SIMD3<Float>, albedo: SIMD3<Float>
    ) {
        solidBoxes.append(SolidBox(minimum: mn, maximum: mx))
        let e = SIMD3<Float>(repeating: 0)
        addQuad(SIMD3<Float>(mn.x, mn.y, mx.z), SIMD3<Float>(mx.x, mn.y, mx.z),
                SIMD3<Float>(mx.x, mn.y, mn.z), SIMD3<Float>(mn.x, mn.y, mn.z),
                normal: SIMD3<Float>(0, -1, 0), albedo: albedo, emission: e)
        addQuad(SIMD3<Float>(mn.x, mx.y, mn.z), SIMD3<Float>(mx.x, mx.y, mn.z),
                SIMD3<Float>(mx.x, mx.y, mx.z), SIMD3<Float>(mn.x, mx.y, mx.z),
                normal: SIMD3<Float>(0, 1, 0), albedo: albedo, emission: e)
        addQuad(SIMD3<Float>(mn.x, mn.y, mn.z), SIMD3<Float>(mx.x, mn.y, mn.z),
                SIMD3<Float>(mx.x, mx.y, mn.z), SIMD3<Float>(mn.x, mx.y, mn.z),
                normal: SIMD3<Float>(0, 0, -1), albedo: albedo, emission: e)
        addQuad(SIMD3<Float>(mx.x, mn.y, mx.z), SIMD3<Float>(mn.x, mn.y, mx.z),
                SIMD3<Float>(mn.x, mx.y, mx.z), SIMD3<Float>(mx.x, mx.y, mx.z),
                normal: SIMD3<Float>(0, 0, 1), albedo: albedo, emission: e)
        addQuad(SIMD3<Float>(mn.x, mn.y, mx.z), SIMD3<Float>(mn.x, mn.y, mn.z),
                SIMD3<Float>(mn.x, mx.y, mn.z), SIMD3<Float>(mn.x, mx.y, mx.z),
                normal: SIMD3<Float>(-1, 0, 0), albedo: albedo, emission: e)
        addQuad(SIMD3<Float>(mx.x, mn.y, mn.z), SIMD3<Float>(mx.x, mn.y, mx.z),
                SIMD3<Float>(mx.x, mx.y, mx.z), SIMD3<Float>(mx.x, mx.y, mn.z),
                normal: SIMD3<Float>(1, 0, 0), albedo: albedo, emission: e)
    }
}
