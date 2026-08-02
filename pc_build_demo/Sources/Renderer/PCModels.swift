import Metal
import simd

/// 高精度程序化 PC 组件模型
enum PCModels {

    // MARK: - 机箱

    static func pcCase(device: MTLDevice) -> [Mesh] {
        var meshes: [Mesh] = []
        let w: Float = 0.44, h: Float = 0.46, d: Float = 0.38
        let t: Float = 0.012

        var floor = MeshBuilder()
        floor.addBeveledBox(center: float3(0, t/2, 0), size: float3(w, t, d), bevel: 0.0025)
        for (x, z) in [(-0.16, -0.18), (0.16, -0.18), (-0.16, 0.18), (0.16, 0.18)] {
            floor.addCylinder(center: float3(Float(x), t + 0.003, Float(z)), radius: 0.004, height: 0.006, segments: 12)
        }
        meshes.append(floor.build(device: device))

        var top = MeshBuilder()
        let topY = h - t/2
        let fanHoleMinZ: Float = -0.112
        let fanHoleMaxZ: Float = 0.002
        let frontBandDepth = fanHoleMinZ + d/2
        let rearBandDepth = d/2 - fanHoleMaxZ
        // 两个 110mm 风扇开孔；顶板由孔洞周围的实体板块组成。
        top.addBeveledBox(center: float3(0, topY, (-d/2 + fanHoleMinZ) * 0.5),
                          size: float3(w, t, frontBandDepth), bevel: 0.0025)
        top.addBeveledBox(center: float3(0, topY, (fanHoleMaxZ + d/2) * 0.5),
                          size: float3(w, t, rearBandDepth), bevel: 0.0025)
        top.addBeveledBox(center: float3(-0.175, topY, -0.055),
                          size: float3(0.09, t, 0.114), bevel: 0.0025)
        top.addBeveledBox(center: float3(0, topY, -0.055),
                          size: float3(0.04, t, 0.114), bevel: 0.0025)
        top.addBeveledBox(center: float3(0.175, topY, -0.055),
                          size: float3(0.09, t, 0.114), bevel: 0.0025)

        // 每个开孔覆盖双向细网格，位置与顶部双风扇中心严格对应。
        for fanX in [-0.075 as Float, 0.075] {
            for i in -3...3 {
                let offset = Float(i) * 0.015
                top.addBeveledBox(center: float3(fanX + offset, h - 0.002, -0.055),
                                  size: float3(0.0028, 0.003, 0.108), bevel: 0.0006)
                top.addBeveledBox(center: float3(fanX, h - 0.002, -0.055 + offset),
                                  size: float3(0.108, 0.003, 0.0028), bevel: 0.0006)
            }
        }
        meshes.append(top.build(device: device))

        var back = MeshBuilder()
        back.addBeveledBox(center: float3(0, h/2, d/2 - t/2), size: float3(w, h, t), bevel: 0.0025)
        meshes.append(back.build(device: device))

        // 双侧玻璃使用完全对称的细铝合金框。
        let frameT: Float = 0.007
        let frameBorder: Float = 0.010
        var leftFrame = MeshBuilder()
        let leftX = -w/2 + frameT/2
        leftFrame.addBeveledBox(center: float3(leftX, frameBorder/2, 0),
                                size: float3(frameT, frameBorder, d), bevel: 0.0014)
        leftFrame.addBeveledBox(center: float3(leftX, h-frameBorder/2, 0),
                                size: float3(frameT, frameBorder, d), bevel: 0.0014)
        leftFrame.addBeveledBox(center: float3(leftX, h/2, -d/2+frameBorder/2),
                                size: float3(frameT, h, frameBorder), bevel: 0.0014)
        leftFrame.addBeveledBox(center: float3(leftX, h/2, d/2-frameBorder/2),
                                size: float3(frameT, h, frameBorder), bevel: 0.0014)
        meshes.append(leftFrame.build(device: device))

        var rightFrame = MeshBuilder()
        let rightX = w/2 - frameT/2
        rightFrame.addBeveledBox(center: float3(rightX, frameBorder/2, 0),
                                 size: float3(frameT, frameBorder, d), bevel: 0.0014)
        rightFrame.addBeveledBox(center: float3(rightX, h-frameBorder/2, 0),
                                 size: float3(frameT, frameBorder, d), bevel: 0.0014)
        rightFrame.addBeveledBox(center: float3(rightX, h/2, -d/2+frameBorder/2),
                                 size: float3(frameT, h, frameBorder), bevel: 0.0014)
        rightFrame.addBeveledBox(center: float3(rightX, h/2, d/2-frameBorder/2),
                                 size: float3(frameT, h, frameBorder), bevel: 0.0014)
        meshes.append(rightFrame.build(device: device))

        var shroud = MeshBuilder()
        // 镂空 PSU 仓顶盖：外框 + 纵向肋条，保留大面积通风孔。
        let shelfY: Float = 0.118
        let shelfW = w - 0.02
        let shelfD = d - 0.04
        shroud.addBeveledBox(center: float3(0, shelfY, -shelfD/2 + 0.008),
                             size: float3(shelfW, 0.008, 0.016), bevel: 0.0016)
        shroud.addBeveledBox(center: float3(0, shelfY, shelfD/2 - 0.008),
                             size: float3(shelfW, 0.008, 0.016), bevel: 0.0016)
        shroud.addBeveledBox(center: float3(-shelfW/2 + 0.008, shelfY, 0),
                             size: float3(0.016, 0.008, shelfD), bevel: 0.0016)
        shroud.addBeveledBox(center: float3(shelfW/2 - 0.008, shelfY, 0),
                             size: float3(0.016, 0.008, shelfD), bevel: 0.0016)
        for i in 0..<7 {
            let x = -0.15 + Float(i) * 0.05
            shroud.addBeveledBox(center: float3(x, shelfY, 0),
                                 size: float3(0.008, 0.007, shelfD - 0.032), bevel: 0.0012)
        }
        // 前缘折弯挡板，形成真实的 L 型电源仓并遮住线材出口。
        shroud.addBeveledBox(center: float3(0, 0.058, -d/2 + 0.022),
                             size: float3(w - 0.02, 0.112, 0.006), bevel: 0.0012)
        meshes.append(shroud.build(device: device))

        var glass = MeshBuilder()
        glass.addBeveledBox(center: float3(w/2 - 0.003, h/2, 0), size: float3(0.004, h - 0.04, d - 0.04), bevel: 0.0008)
        meshes.append(glass.build(device: device))

        var leftGlass = MeshBuilder()
        leftGlass.addBeveledBox(center: float3(-w/2 + 0.003, h/2, 0), size: float3(0.004, h - 0.04, d - 0.04), bevel: 0.0008)
        meshes.append(leftGlass.build(device: device))

        var feet = MeshBuilder()
        for (x, z) in [(-0.18, -0.2), (0.18, -0.2), (-0.18, 0.2), (0.18, 0.2)] {
            feet.addCylinder(center: float3(Float(x), 0.008, Float(z)), radius: 0.014, height: 0.016, segments: 24)
            feet.addCylinder(center: float3(Float(x), 0.001, Float(z)), radius: 0.018, height: 0.004, segments: 24)
        }
        meshes.append(feet.build(device: device))

        return meshes
    }

    // MARK: - 机箱散热风扇

    private static func addCaseFan(center: float3, axis: float3,
                                   body: inout MeshBuilder, glow: inout MeshBuilder) {
        let up = normalize(axis)
        let right = abs(up.y) < 0.99 ? normalize(cross(float3(0, 1, 0), up)) : float3(1, 0, 0)
        let forward = normalize(cross(up, right))
        func ringPoint(_ radius: Float, _ angle: Float, _ offset: Float = 0) -> float3 {
            center + right * (cos(angle) * radius) + forward * (sin(angle) * radius) + up * offset
        }

        body.addTorus(center: center, majorR: 0.050, minorR: 0.0045,
                      segs: 32, tubeSegs: 8, axis: up)
        body.addCylinderCapped(center: center, radius: 0.010, height: 0.010,
                               segments: 20, axis: up)

        // 七片后掠扇叶，前后各有正确法线。
        for i in 0..<7 {
            let a = Float(i) / 7 * 2 * .pi
            let p0 = ringPoint(0.010, a - 0.18, 0.001)
            let p1 = ringPoint(0.040, a + 0.08, 0.001)
            let p2 = ringPoint(0.037, a + 0.42, 0.001)
            let p3 = ringPoint(0.013, a + 0.20, 0.001)
            body.addQuad(a: p0, b: p1, c: p2, d: p3, normal: up)
            body.addQuad(a: p3 - up * 0.002, b: p2 - up * 0.002,
                         c: p1 - up * 0.002, d: p0 - up * 0.002, normal: -up)
        }

        // 四角减震固定座。
        for sx in [-1 as Float, 1] {
            for sy in [-1 as Float, 1] {
                let mount = center + right * (sx * 0.045) + forward * (sy * 0.045)
                body.addCylinderCapped(center: mount, radius: 0.0045, height: 0.009,
                                       segments: 12, axis: up)
            }
        }

        // 独立 emissive mesh，避免整个风扇叶片发光。
        glow.addTorus(center: center + up * 0.003, majorR: 0.0465, minorR: 0.0022,
                      segs: 40, tubeSegs: 8, axis: up)
        glow.addTorus(center: center + up * 0.003, majorR: 0.0125, minorR: 0.0012,
                      segs: 28, tubeSegs: 6, axis: up)
    }

    static func caseFans(device: MTLDevice) -> (body: Mesh, glow: Mesh) {
        var body = MeshBuilder()
        var glow = MeshBuilder()

        // +X 右侧：气流方向朝机箱内部（-X），三联进风。
        for y in [0.105 as Float, 0.225, 0.345] {
            addCaseFan(center: float3(0.207, y, -0.055), axis: float3(-1, 0, 0),
                       body: &body, glow: &glow)
        }
        // 顶部：气流方向向上（+Y），双联出风。
        for x in [-0.075 as Float, 0.075] {
            addCaseFan(center: float3(x, 0.442, -0.055), axis: float3(0, 1, 0),
                       body: &body, glow: &glow)
        }
        return (body.build(device: device), glow.build(device: device))
    }

    static func caseLEDStrip(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        // 顶部连续 U 型灯带。
        b.addBeveledBox(center: float3(0, 0.431, 0.165),
                        size: float3(0.38, 0.004, 0.006), bevel: 0.0014)
        b.addBeveledBox(center: float3(-0.19, 0.431, 0.020),
                        size: float3(0.006, 0.004, 0.290), bevel: 0.0014)
        b.addBeveledBox(center: float3(0.19, 0.431, 0.020),
                        size: float3(0.006, 0.004, 0.290), bevel: 0.0014)
        // 下部灯带位于镂空电源仓上方，与顶部灯带对称。
        b.addBeveledBox(center: float3(0, 0.127, 0.165),
                        size: float3(0.38, 0.004, 0.006), bevel: 0.0014)
        b.addBeveledBox(center: float3(-0.19, 0.127, 0.020),
                        size: float3(0.006, 0.004, 0.290), bevel: 0.0014)
        b.addBeveledBox(center: float3(0.19, 0.127, 0.020),
                        size: float3(0.006, 0.004, 0.290), bevel: 0.0014)
        return b.build(device: device)
    }

    // MARK: - 主板

    static func motherboard(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        let bw: Float = 0.30, bh: Float = 0.24, bt: Float = 0.0025

        b.addBeveledBox(center: .zero, size: float3(bw, bh, bt), bevel: 0.00045)
        // ATX 安装孔的深色垫圈提供明确比例与轮廓。
        for (x, y) in [(-0.13 as Float, -0.10 as Float), (0, -0.10), (0.13, -0.10),
                       (-0.13, 0), (0.13, 0), (-0.13, 0.10), (0, 0.10), (0.13, 0.10)] {
            b.addCylinderCapped(center: float3(x, y, 0.0018), radius: 0.0042,
                                height: 0.0012, segments: 12, axis: float3(0, 0, 1))
        }

        return b.build(device: device)
    }

    /// 主板塑料插槽、插座与 I/O 连接器。
    static func motherboardConnectors(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        let z: Float = 0.004
        b.addSlotFrame(center: float3(-0.05, 0.06, z), length: 0.064, width: 0.064,
                       height: 0.006, wall: 0.005)
        b.addBoxClean(center: float3(-0.018, 0.06, z + 0.004), size: float3(0.003, 0.072, 0.003))
        b.addBoxClean(center: float3(-0.015, 0.094, z + 0.006), size: float3(0.026, 0.003, 0.003))

        for i in 0..<4 {
            let x = 0.038 + Float(i) * 0.012
            b.addSlotFrame(center: float3(x, 0.06, z), length: 0.008, width: 0.132,
                           height: 0.006, wall: 0.0015)
            b.addBoxClean(center: float3(x, -0.008, z + 0.003), size: float3(0.012, 0.008, 0.009))
            b.addBoxClean(center: float3(x, 0.128, z + 0.003), size: float3(0.012, 0.008, 0.009))
        }

        b.addSlotFrame(center: float3(-0.02, -0.04, z), length: 0.15, width: 0.012,
                       height: 0.007, wall: 0.002)
        b.addBoxClean(center: float3(0.059, -0.04, z + 0.003), size: float3(0.014, 0.018, 0.009))
        b.addSlotFrame(center: float3(0.09, 0.012, z), length: 0.07, width: 0.010,
                       height: 0.006, wall: 0.0015)

        // 24-pin、CPU 8-pin、SATA 与风扇针脚。
        b.addBoxClean(center: float3(0.135, 0.055, z + 0.005), size: float3(0.018, 0.052, 0.012))
        b.addBoxClean(center: float3(-0.115, 0.108, z + 0.005), size: float3(0.035, 0.016, 0.012))
        for i in 0..<4 {
            b.addBoxClean(center: float3(0.13, -0.075 + Float(i) * 0.013, z + 0.004),
                          size: float3(0.026, 0.009, 0.008))
        }
        for i in 0..<8 {
            b.addBoxClean(center: float3(-0.07 + Float(i) * 0.005, -0.105, z + 0.004),
                          size: float3(0.0018, 0.006, 0.008))
        }

        // 后置 I/O：USB、网口、视频和音频接口采用不同轮廓。
        b.addBoxClean(center: float3(-0.139, 0.09, z + 0.012), size: float3(0.018, 0.035, 0.025))
        b.addBoxClean(center: float3(-0.139, 0.055, z + 0.010), size: float3(0.018, 0.022, 0.020))
        b.addBoxClean(center: float3(-0.139, 0.025, z + 0.008), size: float3(0.018, 0.030, 0.016))
        for i in 0..<3 {
            b.addCylinderCapped(center: float3(-0.139, -0.005 - Float(i) * 0.014, z + 0.006),
                                radius: 0.004, height: 0.018, segments: 12, axis: float3(1, 0, 0))
        }
        return b.build(device: device)
    }

    static func motherboardHeatsinks(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        let z: Float = 0.006
        b.addBeveledBox(center: float3(-0.10, 0.105, z), size: float3(0.075, 0.025, 0.012), bevel: 0.0018)
        b.addBeveledBox(center: float3(-0.132, 0.055, z), size: float3(0.026, 0.070, 0.012), bevel: 0.0018)
        for i in 0..<7 {
            b.addBoxClean(center: float3(-0.13 + Float(i) * 0.010, 0.105, z + 0.008),
                          size: float3(0.003, 0.025, 0.008))
        }
        b.addBeveledBox(center: float3(0.080, -0.020, z), size: float3(0.092, 0.026, 0.010), bevel: 0.0016)
        b.addBeveledBox(center: float3(0.066, -0.070, z + 0.002), size: float3(0.052, 0.052, 0.014), bevel: 0.002)
        for i in 0..<5 {
            b.addBoxClean(center: float3(0.048 + Float(i) * 0.009, -0.070, z + 0.011),
                          size: float3(0.003, 0.048, 0.007))
        }
        return b.build(device: device)
    }

    static func motherboardPower(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        let z: Float = 0.006
        // 有语义的 VRM 相组：电感 + 电容，而不是均匀圆点阵列。
        for i in 0..<6 {
            let x = -0.105 + Float(i) * 0.016
            b.addBoxClean(center: float3(x, 0.080, z), size: float3(0.011, 0.011, 0.010))
            b.addCylinderCapped(center: float3(x, 0.063, z), radius: 0.0035,
                                height: 0.011, segments: 12, axis: float3(0, 0, 1))
        }
        for i in 0..<5 {
            b.addCylinderCapped(center: float3(-0.105 + Float(i) * 0.018, -0.087, z),
                                radius: 0.0038, height: 0.012, segments: 12,
                                axis: float3(0, 0, 1))
        }
        return b.build(device: device)
    }

    // MARK: - CPU

    static func cpu(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        b.addBeveledBox(center: float3(0, 0, 0.002), size: float3(0.042, 0.042, 0.0035), bevel: 0.0007)
        b.addBeveledBox(center: .zero, size: float3(0.045, 0.045, 0.002), bevel: 0.0004)
        b.addBoxClean(center: float3(0, 0, -0.0015), size: float3(0.041, 0.041, 0.001))
        for i in 0..<9 {
            for j in 0..<9 {
                let x = -0.018 + Float(i) * 0.0045
                let y = -0.018 + Float(j) * 0.0045
                b.addBoxClean(center: float3(x, y, -0.0025), size: float3(0.0018, 0.0018, 0.0012))
            }
        }
        // 角标三角
        b.addBoxClean(center: float3(-0.018, 0.018, 0.003), size: float3(0.006, 0.006, 0.001))
        return b.build(device: device)
    }

    // MARK: - CPU 散热器

    static func cpuCooler(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        b.addBeveledBox(center: float3(0, 0, 0), size: float3(0.052, 0.052, 0.005), bevel: 0.001)
        for i in 0..<4 {
            let x = -0.018 + Float(i) * 0.012
            b.addCylinder(center: float3(x, 0, 0.028), radius: 0.005, height: 0.055, segments: 16, axis: float3(0, 0, 1))
        }
        b.addFinStack(origin: float3(-0.028, -0.022, 0.045), count: 18, spacing: 0.0022,
                      finSize: float3(0.056, 0.0012, 0.042))
        b.addCylinder(center: float3(0, 0, 0.072), radius: 0.048, height: 0.014, segments: 24)
        b.addCylinder(center: float3(0, 0, 0.081), radius: 0.01, height: 0.005, segments: 12)
        for i in 0..<7 {
            let a = Float(i) / 9 * 2 * .pi
            let x = cos(a) * 0.028, y = sin(a) * 0.028
            b.addBoxClean(center: float3(x, y, 0.082), size: float3(0.032, 0.007, 0.002))
        }
        for i in 0..<4 {
            let x = -0.022 + Float(i) * 0.015
            b.addCylinder(center: float3(x, 0.024, 0.01), radius: 0.003, height: 0.012, segments: 10)
        }
        return b.build(device: device)
    }

    // MARK: - 内存

    static func ramStick(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        let h: Float = 0.042
        b.addBeveledBox(center: .zero, size: float3(0.005, h, 0.132), bevel: 0.0007)
        b.addBeveledBox(center: float3(-0.007, 0, 0), size: float3(0.004, h - 0.004, 0.128), bevel: 0.00065)
        b.addBeveledBox(center: float3(0.007, 0, 0), size: float3(0.004, h - 0.004, 0.128), bevel: 0.00065)
        b.addBeveledBox(center: float3(0, h/2 - 0.002, 0), size: float3(0.016, 0.005, 0.125), bevel: 0.0008)
        for i in 0..<16 {
            let z = -0.058 + Float(i) * 0.0075
            b.addBoxClean(center: float3(0, -h/2 + 0.006, z), size: float3(0.014, 0.01, 0.0025))
        }
        for i in 0..<5 {
            for j in 0..<2 {
                let z = -0.035 + Float(i) * 0.018
                let y = -0.006 + Float(j) * 0.013
                b.addBoxClean(center: float3(0, y, z), size: float3(0.009, 0.007, 0.014))
            }
        }
        return b.build(device: device)
    }

    // MARK: - 显卡

    static func gpu(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        b.addBeveledBox(center: float3(0, 0, 0), size: float3(0.29, 0.004, 0.125), bevel: 0.0008)
        b.addBeveledBox(center: float3(0, -0.005, 0), size: float3(0.28, 0.0025, 0.12), bevel: 0.00045)
        b.addBeveledBox(center: float3(0, 0.028, 0), size: float3(0.275, 0.048, 0.115), bevel: 0.004)
        for i in 0..<3 {
            let x = -0.085 + Float(i) * 0.085
            b.addTorus(center: float3(x, 0.052, 0), majorR: 0.04, minorR: 0.005, segs: 16, tubeSegs: 6)
            b.addCylinder(center: float3(x, 0.056, 0), radius: 0.037, height: 0.01, segments: 20, axis: float3(0, 1, 0))
            b.addCylinder(center: float3(x, 0.062, 0), radius: 0.007, height: 0.004, segments: 12, axis: float3(0, 1, 0))
            for j in 0..<5 {
                let a = Float(j) / 7 * 2 * .pi
                b.addBoxClean(center: float3(x + cos(a) * 0.022, 0.064, sin(a) * 0.022),
                              size: float3(0.024, 0.004, 0.003))
            }
        }
        b.addBoxClean(center: float3(0.11, 0.045, 0.058), size: float3(0.07, 0.01, 0.004))
        b.addBoxClean(center: float3(-0.125, -0.003, 0), size: float3(0.022, 0.007, 0.085))
        b.addBoxClean(center: float3(-0.085, 0.012, -0.055), size: float3(0.032, 0.014, 0.022))
        b.addBoxClean(center: float3(0.12, 0.015, -0.04), size: float3(0.025, 0.01, 0.015))
        return b.build(device: device)
    }

    // MARK: - SSD

    static func ssd(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        b.addBeveledBox(center: .zero, size: float3(0.022, 0.0022, 0.08), bevel: 0.0004)
        b.addBeveledBox(center: float3(0, 0.0018, 0.012), size: float3(0.019, 0.0006, 0.055), bevel: 0.00012)
        b.addBoxClean(center: float3(0, 0.0025, 0.022), size: float3(0.007, 0.0012, 0.007))
        b.addBoxClean(center: float3(0, 0.0025, -0.012), size: float3(0.009, 0.0012, 0.013))
        b.addBoxClean(center: float3(0, 0.0025, -0.028), size: float3(0.009, 0.0012, 0.013))
        b.addBoxClean(center: float3(0, -0.001, -0.038), size: float3(0.021, 0.0012, 0.007))
        for i in 0..<7 {
            let x = -0.009 + Float(i) * 0.003
            b.addBoxClean(center: float3(x, -0.0015, -0.038), size: float3(0.0018, 0.001, 0.005))
        }
        return b.build(device: device)
    }

    // MARK: - 电源与布线

    static func psu(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        b.addBeveledBox(center: .zero, size: float3(0.16, 0.09, 0.15), bevel: 0.006)
        // 风扇凹槽、轮毂和放射状护网。
        b.addCylinderCapped(center: float3(0, 0, -0.076), radius: 0.038, height: 0.003,
                            segments: 32, axis: float3(0, 0, 1))
        b.addCylinderCapped(center: float3(0, 0, -0.079), radius: 0.009, height: 0.004,
                            segments: 20, axis: float3(0, 0, 1))
        for i in 0..<8 {
            let a = Float(i) / 8 * 2 * .pi
            b.addCylinder(center: float3(cos(a) * 0.022, sin(a) * 0.022, -0.080),
                          radius: 0.0018, height: 0.052, segments: 8,
                          axis: normalize(float3(cos(a), sin(a), 0)))
        }
        // 模组化电源接口。
        for row in 0..<2 {
            for col in 0..<4 {
                b.addBeveledBox(center: float3(-0.045 + Float(col) * 0.030,
                                               -0.020 + Float(row) * 0.025, 0.076),
                                size: float3(0.022, 0.015, 0.006), bevel: 0.0015)
            }
        }
        return b.build(device: device)
    }

    static func powerCables(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        // 24-pin 主板供电束。
        for i in 0..<4 {
            let o = Float(i) * 0.004
            b.addBezierTube(
                p0: float3(0.045 + o, 0.095, 0.174),
                p1: float3(0.16, 0.14 + o, 0.172),
                p2: float3(0.02, 0.27 + o, 0.170),
                p3: float3(-0.135 + o * 0.25, 0.275, 0.172),
                radius: 0.0024, segments: 22, radialSegments: 8)
        }
        // CPU 8-pin 与 GPU 供电。
        for i in 0..<2 {
            let o = Float(i) * 0.005
            b.addBezierTube(
                p0: float3(0.020 + o, 0.092, 0.174),
                p1: float3(0.15, 0.18, 0.170 + o),
                p2: float3(0.16, 0.31, 0.170),
                p3: float3(0.115, 0.328 - o, 0.172),
                radius: 0.0026, segments: 24, radialSegments: 8)
            b.addBezierTube(
                p0: float3(-0.010 - o, 0.092, 0.174),
                p1: float3(-0.12, 0.12, 0.16),
                p2: float3(-0.10, 0.19, 0.10 + o),
                p3: float3(-0.025, 0.205 + o, 0.105),
                radius: 0.0027, segments: 20, radialSegments: 8)
        }
        return b.build(device: device)
    }

    // MARK: - 地面

    static func floor(device: MTLDevice) -> Mesh {
        var b = MeshBuilder()
        b.addBoxClean(center: float3(0, -0.003, 0), size: float3(1.4, 0.006, 1.4), uvScale: float2(1.2, 1.2))
        return b.build(device: device)
    }
}
