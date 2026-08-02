import Metal
import simd

/// PC 装机场景：机箱正前方组装主板 → 最后装入机箱
final class PCScene {
    var objects: [DrawObject] = []
    let materials: [Material]
    let animator = BuildAnimator()
    var selectedIndex: Int = -1
    private(set) var needsRTRefit = false
    private var totalVertices = 0
    private(set) var motherboardIndex: Int = 0

    // 机箱内主板安装位
    private let boardZ: Float = 0.176
    private let boardY: Float = 0.255
    private var caseBasis: float4x4 {
        Math.translation(float3(0, boardY, boardZ)) * Math.rotationY(.pi)
    }

    /// 机箱侧透玻璃正前方组装位（组件面朝机箱，装入时方向一致）
    private let assemblyOrigin = float3(0.18, 0.30, -0.42)
    private var assemblyBasis: float4x4 {
        Math.translation(assemblyOrigin) * Math.rotationY(.pi) * Math.rotationX(-0.12)
    }
    private var assemblyHoverBasis: float4x4 {
        assemblyBasis * Math.translation(float3(0, 0.08, 0))
    }

    init(device: MTLDevice) {
        materials = [
            .motherboard, .cpu, .gpu, .gpuAccent, .ram, .ramStick,
            .psu, .caseMetal, .caseGlass, .cooler, .ssd, .fan, .rgb,
            .floor, .connector, .heatsink, .capacitor, .pcbDark, .cable, .ledStrip,
            .backMetal,
        ]
        buildScene(device: device)
        motherboardIndex = objects.firstIndex(where: { $0.name == "主板" }) ?? 0
        totalVertices = objects.reduce(0) { $0 + $1.mesh.vertexCount }
        print("场景: \(objects.count) 物体, \(totalVertices) 顶点")
        for i in objects.indices { objects[i].prevTransform = objects[i].transform }
        setupAnimator()
        updateAnimation()
    }

    private func setupAnimator() {
        animator.onStepChange = { step in print("▶ \(step.label)") }
    }

    private func buildScene(device: MTLDevice) {
        let caseMeshes = PCModels.pcCase(device: device)
        let caseMats = [7, 7, 20, 7, 7, 7, 8, 8, 7]
        let caseNames = ["底板", "风扇网孔顶板", "深灰磨砂背板", "左玻璃细框", "右玻璃细框", "镂空电源仓",
                         "右侧深色玻璃", "左侧深色玻璃", "脚垫"]
        for (i, mesh) in caseMeshes.enumerated() {
            let transparent = caseMats[min(i, caseMats.count - 1)] == 8
            objects.append(DrawObject(
                mesh: mesh, transform: matrix_identity_float4x4,
                materialIndex: caseMats[min(i, caseMats.count - 1)],
                name: caseNames[min(i, caseNames.count - 1)],
                isStatic: true, castsShadow: !transparent, isTransparent: transparent
            ))
        }

        let fans = PCModels.caseFans(device: device)
        objects.append(DrawObject(
            mesh: fans.body, transform: matrix_identity_float4x4,
            materialIndex: 11, name: "机箱散热风扇", isStatic: true
        ))
        objects.append(DrawObject(
            mesh: fans.glow, transform: matrix_identity_float4x4,
            materialIndex: 12, name: "风扇自发光环", isStatic: true,
            castsShadow: false
        ))
        objects.append(DrawObject(
            mesh: PCModels.caseLEDStrip(device: device),
            transform: matrix_identity_float4x4,
            materialIndex: 19, name: "机箱LED灯带", isStatic: true,
            castsShadow: false
        ))

        objects.append(DrawObject(
            mesh: PCModels.psu(device: device),
            transform: Math.translation(float3(0.08, 0.06, 0.10)),
            materialIndex: 6, name: "模组化电源", isStatic: true
        ))
        objects.append(DrawObject(
            mesh: PCModels.powerCables(device: device),
            transform: matrix_identity_float4x4,
            materialIndex: 18, name: "编织电源线", isStatic: true,
            castsShadow: false
        ))

        // 地面
        objects.append(DrawObject(
            mesh: PCModels.floor(device: device),
            transform: matrix_identity_float4x4,
            materialIndex: 13, name: "地板", isStatic: true,
            castsShadow: false
        ))

        // 主板：开局在机箱前方
        objects.append(DrawObject(
            mesh: PCModels.motherboard(device: device), transform: assemblyHoverBasis,
            materialIndex: 0, name: "主板",
            buildStep: .prepareMotherboard,
            installTransform: caseBasis,
            stagingTransform: assemblyHoverBasis
        ))

        let mb = objects.count - 1
        let boardDetailParts: [(Mesh, Int, String)] = [
            (PCModels.motherboardConnectors(device: device), 14, "主板连接器"),
            (PCModels.motherboardHeatsinks(device: device), 15, "主板散热装甲"),
            (PCModels.motherboardPower(device: device), 16, "主板供电模组"),
        ]
        for (mesh, material, name) in boardDetailParts {
            objects.append(DrawObject(
                mesh: mesh, transform: assemblyHoverBasis,
                materialIndex: material, name: name,
                parentIndex: mb, localInstall: matrix_identity_float4x4,
                localStaging: matrix_identity_float4x4
            ))
        }

        addBoardPart(device: device, mesh: PCModels.cpu(device: device), mat: 1, name: "CPU",
                     mb: mb, step: .installCPU,
                     local: Math.translation(float3(-0.05, 0.06, 0.004)),
                     staging: Math.translation(float3(-0.05, 0.06, -0.14)))

        addBoardPart(device: device, mesh: PCModels.cpuCooler(device: device), mat: 9, name: "CPU散热器",
                     mb: mb, step: .installCooler,
                     local: Math.translation(float3(-0.05, 0.06, 0.028)),
                     staging: Math.translation(float3(-0.05, 0.06, -0.18)))

        let ramSlots: [Float] = [0.044, 0.056]
        for (i, slotX) in ramSlots.enumerated() {
            let step: BuildStep = i == 0 ? .installRAM1 : .installRAM2
            addBoardPart(device: device, mesh: PCModels.ramStick(device: device), mat: 5,
                         name: "内存\(i + 1)", mb: mb, step: step,
                         local: Math.translation(float3(slotX, 0.06, 0.022)) * Math.rotationX(-.pi / 2),
                         staging: Math.translation(float3(slotX, 0.06, -0.16)) * Math.rotationX(-0.5))
        }

        addBoardPart(device: device, mesh: PCModels.gpu(device: device), mat: 2, name: "显卡",
                     mb: mb, step: .installGPU,
                     // GPU 原始网格位于 XZ 平面；不再绕 X 旋转，使其与 XY 主板垂直。
                     local: Math.translation(float3(-0.02, -0.04, 0.067)),
                     staging: Math.translation(float3(-0.02, -0.04, -0.35)))

        addBoardPart(device: device, mesh: PCModels.ssd(device: device), mat: 10, name: "NVMe SSD",
                     mb: mb, step: .installSSD,
                     local: Math.translation(float3(0.08, -0.02, 0.006)) * Math.rotationX(-.pi / 2),
                     staging: Math.translation(float3(0.18, -0.02, 0.006)) * Math.rotationX(-.pi / 2))
    }

    private func addBoardPart(
        device: MTLDevice, mesh: Mesh, mat: Int, name: String,
        mb: Int, step: BuildStep, local: float4x4, staging: float4x4
    ) {
        objects.append(DrawObject(
            mesh: mesh, transform: assemblyHoverBasis * staging,
            materialIndex: mat, name: name,
            buildStep: step,
            parentIndex: mb,
            localInstall: local,
            localStaging: staging
        ))
    }

    func update(deltaTime: Float) {
        animator.update(deltaTime: deltaTime)
        updateAnimation()
    }

    private func motherboardTransform() -> float4x4 {
        switch animator.currentStep {
        case .showcaseCase, .prepareMotherboard:
            if animator.currentStep == .prepareMotherboard {
                return animator.transform(
                    for: .prepareMotherboard, install: assemblyBasis, staging: assemblyHoverBasis)
            }
            return assemblyHoverBasis
        case .installCPU, .installCooler, .installRAM1, .installRAM2, .installGPU, .installSSD:
            return assemblyBasis
        case .installMotherboard:
            return animator.transform(
                for: .installMotherboard, install: caseBasis, staging: assemblyBasis)
        case .complete:
            return animator.isInstalled(.installMotherboard) ? caseBasis : assemblyBasis
        }
    }

    private func updateAnimation() {
        var changed = false
        let oldMb = objects[motherboardIndex].transform
        objects[motherboardIndex].transform = motherboardTransform()
        if objects[motherboardIndex].transform != oldMb { changed = true }
        let mbXform = objects[motherboardIndex].transform

        for i in objects.indices {
            guard objects[i].parentIndex != nil else { continue }
            guard let step = objects[i].buildStep else {
                let newXform = mbXform * objects[i].localInstall
                if objects[i].transform != newXform { changed = true }
                objects[i].transform = newXform
                continue
            }
            let local = animator.transform(
                for: step,
                install: objects[i].localInstall,
                staging: objects[i].localStaging
            )
            let newXform = mbXform * local
            if objects[i].transform != newXform { changed = true }
            objects[i].transform = newXform
        }
        needsRTRefit = changed
    }

    func forceRTRefit() { needsRTRefit = true }

    func commitPreviousTransforms() {
        for i in objects.indices { objects[i].prevTransform = objects[i].transform }
    }

    func restartAnimation() { animator.restart(); needsRTRefit = true; updateAnimation(); commitPreviousTransforms() }
    func toggleAnimation() { animator.togglePlay() }
    var currentStepLabel: String { animator.currentStep.label }

    func selectNext() {
        let animatables = objects.indices.filter { objects[$0].buildStep != nil || objects[$0].parentIndex != nil }
        guard !animatables.isEmpty else { return }
        if selectedIndex < 0 { selectedIndex = animatables[0] }
        else if let pos = animatables.firstIndex(of: selectedIndex) {
            selectedIndex = animatables[(pos + 1) % animatables.count]
        }
        for i in objects.indices { objects[i].selected = (i == selectedIndex) }
    }

    func selectPrevious() {
        let animatables = objects.indices.filter { objects[$0].buildStep != nil || objects[$0].parentIndex != nil }
        guard !animatables.isEmpty else { return }
        if selectedIndex < 0 { selectedIndex = animatables.last! }
        else if let pos = animatables.firstIndex(of: selectedIndex) {
            selectedIndex = animatables[(pos - 1 + animatables.count) % animatables.count]
        }
        for i in objects.indices { objects[i].selected = (i == selectedIndex) }
    }

    var selectedName: String {
        guard selectedIndex >= 0, selectedIndex < objects.count else { return "无" }
        return objects[selectedIndex].name
    }
}
