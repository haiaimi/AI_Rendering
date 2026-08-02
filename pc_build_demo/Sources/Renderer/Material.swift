import simd

struct Material: Equatable {
    var albedo: float3
    var metallic: Float
    var roughness: Float
    var ao: Float
    var emissive: float3
    var opacity: Float = 1.0
    var ior: Float = 1.5
    var normalScale: Float = 1.0
    var roughnessScale: Float = 1.0

    static let motherboard = Material(
        albedo: float3(0.022, 0.026, 0.032), metallic: 0.0, roughness: 0.70, ao: 1.0,
        emissive: .zero, normalScale: 0.42
    )
    static let cpu = Material(
        albedo: float3(0.75, 0.75, 0.78), metallic: 0.95, roughness: 0.25, ao: 1.0, emissive: .zero
    )
    static let gpu = Material(
        albedo: float3(0.08, 0.08, 0.1), metallic: 0.6, roughness: 0.35, ao: 1.0, emissive: .zero
    )
    static let gpuAccent = Material(
        albedo: float3(0.9, 0.15, 0.05), metallic: 0.3, roughness: 0.4, ao: 1.0,
        emissive: float3(0.3, 0.05, 0.0)
    )
    static let ram = Material(
        albedo: float3(0.02, 0.02, 0.05), metallic: 0.8, roughness: 0.2, ao: 1.0, emissive: .zero
    )
    static let ramStick = Material(
        albedo: float3(0.15, 0.02, 0.02), metallic: 0.1, roughness: 0.5, ao: 1.0, emissive: .zero
    )
    static let psu = Material(
        albedo: float3(0.12, 0.12, 0.13), metallic: 0.7, roughness: 0.5, ao: 1.0, emissive: .zero
    )
    static let caseMetal = Material(
        albedo: float3(0.82, 0.84, 0.87), metallic: 1.0, roughness: 0.48, ao: 1.0,
        emissive: .zero, normalScale: 0.22, roughnessScale: 1.0
    )
    static let caseGlass = Material(
        albedo: float3(0.045, 0.060, 0.082), metallic: 0.0, roughness: 0.11, ao: 1.0,
        emissive: .zero, opacity: 0.38, ior: 1.52, normalScale: 0.06
    )
    static let cooler = Material(
        albedo: float3(0.3, 0.3, 0.32), metallic: 0.85, roughness: 0.3, ao: 1.0, emissive: .zero
    )
    static let ssd = Material(
        albedo: float3(0.05, 0.05, 0.06), metallic: 0.9, roughness: 0.15, ao: 1.0, emissive: .zero
    )
    static let fan = Material(
        albedo: float3(0.1, 0.1, 0.12), metallic: 0.2, roughness: 0.6, ao: 1.0, emissive: .zero
    )
    static let rgb = Material(
        albedo: float3(0.025, 0.10, 1.0), metallic: 0.0, roughness: 0.22, ao: 1.0,
        emissive: float3(0.10, 0.65, 11.0)
    )
    static let floor = Material(
        albedo: float3(0.55, 0.57, 0.60), metallic: 0.15, roughness: 0.72, ao: 1.0, emissive: .zero
    )
    static let connector = Material(
        albedo: float3(0.035, 0.038, 0.045), metallic: 0.05, roughness: 0.46, ao: 1.0, emissive: .zero
    )
    static let heatsink = Material(
        albedo: float3(0.12, 0.13, 0.15), metallic: 0.92, roughness: 0.34, ao: 1.0, emissive: .zero
    )
    static let capacitor = Material(
        albedo: float3(0.055, 0.07, 0.09), metallic: 0.55, roughness: 0.38, ao: 1.0, emissive: .zero
    )
    static let pcbDark = Material(
        albedo: float3(0.018, 0.022, 0.028), metallic: 0.0, roughness: 0.70, ao: 1.0, emissive: .zero
    )
    static let cable = Material(
        albedo: float3(0.018, 0.020, 0.024), metallic: 0.0, roughness: 0.78, ao: 1.0,
        emissive: .zero, normalScale: 0.35
    )
    static let ledStrip = Material(
        albedo: float3(0.025, 0.10, 1.0), metallic: 0.0, roughness: 0.18, ao: 1.0,
        emissive: float3(0.10, 0.75, 12.0), normalScale: 0.0
    )
    static let backMetal = Material(
        albedo: float3(0.105, 0.115, 0.13), metallic: 0.94, roughness: 0.62, ao: 1.0,
        emissive: .zero, normalScale: 0.24
    )

    func gpuData() -> (albedo: SIMD4<Float>, props: SIMD4<Float>, emissive: SIMD4<Float>) {
        (
            SIMD4(albedo, metallic),
            SIMD4(roughness, ao, 0, 0),
            SIMD4(emissive, 0)
        )
    }
}
