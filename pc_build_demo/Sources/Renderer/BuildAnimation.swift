import simd

/// 装机步骤
enum BuildStep: Int, CaseIterable {
    case showcaseCase = 0
    case prepareMotherboard
    case installCPU
    case installCooler
    case installRAM1
    case installRAM2
    case installGPU
    case installSSD
    case installMotherboard
    case complete

    var label: String {
        switch self {
        case .showcaseCase: return "展示机箱"
        case .prepareMotherboard: return "主板就位（机箱前）"
        case .installCPU: return "安装 CPU"
        case .installCooler: return "安装散热器"
        case .installRAM1: return "安装内存条 1"
        case .installRAM2: return "安装内存条 2"
        case .installGPU: return "安装显卡"
        case .installSSD: return "安装 SSD"
        case .installMotherboard: return "主板装入机箱"
        case .complete: return "装机完成"
        }
    }
}

/// 机箱前方组装 → 最后入箱
final class BuildAnimator {
    var isPlaying = true
    var elapsed: Float = 0
    var totalDuration: Float = 15.0
    var currentStep: BuildStep = .showcaseCase
    var stepProgress: Float = 0
    var onStepChange: ((BuildStep) -> Void)?

    private let timeline: [(BuildStep, Float, Float)] = [
        (.showcaseCase,          0.0,  0.8),
        (.prepareMotherboard,    0.8,  0.6),
        (.installCPU,            1.4,  1.3),
        (.installCooler,         2.7,  1.2),
        (.installRAM1,           3.9,  1.0),
        (.installRAM2,           4.9,  1.0),
        (.installGPU,            5.9,  1.8),
        (.installSSD,            7.7,  1.3),
        (.installMotherboard,    9.0,  2.5),
        (.complete,             11.5,  3.0),
    ]

    func update(deltaTime: Float) {
        guard isPlaying else { return }
        elapsed += deltaTime
        if elapsed >= totalDuration {
            elapsed = 0
            currentStep = .showcaseCase
        }

        var found = BuildStep.showcaseCase
        var progress: Float = 0
        for (step, start, dur) in timeline {
            if elapsed >= start && elapsed < start + dur {
                found = step
                progress = (elapsed - start) / dur
                break
            }
            if elapsed >= start + dur { found = step; progress = 1 }
        }

        if found != currentStep {
            currentStep = found
            onStepChange?(found)
        }
        stepProgress = Math.easeInOutCubic(progress)
    }

    func restart() {
        elapsed = 0
        currentStep = .showcaseCase
        stepProgress = 0
        isPlaying = true
        onStepChange?(.showcaseCase)
    }

    func togglePlay() { isPlaying.toggle() }

    func transform(
        for step: BuildStep,
        install: float4x4,
        staging: float4x4,
        stagingRot: float4x4 = matrix_identity_float4x4
    ) -> float4x4 {
        let stagingFull = staging * stagingRot

        guard let entry = timeline.first(where: { $0.0 == step }) else { return install }
        let start = entry.1
        let end = start + entry.2

        if elapsed < start { return stagingFull }
        if elapsed >= end { return install }

        let t = Math.easeInOutCubic((elapsed - start) / entry.2)

        switch step {
        case .prepareMotherboard:
            return Math.lerpTransform(stagingFull, install, t)
        case .installMotherboard:
            return Math.lerpTransform(stagingFull, install, t)
        case .installCPU:
            return install * Math.translation(float3(0, 0.12 * (1 - t), 0))
        case .installCooler:
            return install * Math.translation(float3(0, 0.10 * (1 - t), 0))
        case .installRAM1, .installRAM2:
            let angle = (1 - t) * 0.4
            return install * Math.rotationX(-angle) * Math.translation(float3(0.05 * (1 - t), 0.05 * (1 - t), 0))
        case .installGPU:
            return install * Math.translation(float3(0, 0, 0.22 * (1 - t)))
        case .installSSD:
            return install * Math.translation(float3(0.07 * (1 - t), 0, 0))
        default:
            return Math.lerpTransform(stagingFull, install, t)
        }
    }

    func isInstalled(_ step: BuildStep) -> Bool {
        guard let entry = timeline.first(where: { $0.0 == step }) else { return true }
        return elapsed >= entry.1 + entry.2
    }

    func isPending(_ step: BuildStep) -> Bool {
        guard let entry = timeline.first(where: { $0.0 == step }) else { return false }
        return elapsed < entry.1
    }
}
