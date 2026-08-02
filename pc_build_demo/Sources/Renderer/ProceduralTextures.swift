import Metal
import simd

/// CPU 端程序化生成 PBR 贴图（Albedo + Normal）
enum ProceduralTextures {
    static let size = 512
    static let materialCount = 21

    static func makeTextureArrays(device: MTLDevice, commandQueue: MTLCommandQueue)
        -> (albedo: MTLTexture, normal: MTLTexture, orm: MTLTexture) {
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.pixelFormat = .rgba8Unorm
        desc.width = size
        desc.height = size
        desc.arrayLength = materialCount
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        desc.mipmapLevelCount = Int(log2(Float(size))) + 1

        guard let albedo = device.makeTexture(descriptor: desc),
              let normal = device.makeTexture(descriptor: desc),
              let orm = device.makeTexture(descriptor: desc) else {
            fatalError("Failed to create texture arrays")
        }

        var albedoBytes = [UInt8](repeating: 0, count: size * size * 4 * materialCount)
        var normalBytes = [UInt8](repeating: 0, count: size * size * 4 * materialCount)
        var ormBytes = [UInt8](repeating: 255, count: size * size * 4 * materialCount)

        for i in 0..<materialCount {
            fillMaterial(index: i, albedo: &albedoBytes, normal: &normalBytes)
            fillORM(index: i, bytes: &ormBytes)
        }

        let rowBytes = size * 4
        let sliceBytes = size * size * 4
        for i in 0..<materialCount {
            let offset = i * sliceBytes
            albedoBytes.withUnsafeBytes { raw in
                albedo.replace(
                    region: MTLRegionMake2D(0, 0, size, size),
                    mipmapLevel: 0, slice: i,
                    withBytes: raw.baseAddress!.advanced(by: offset),
                    bytesPerRow: rowBytes,
                    bytesPerImage: sliceBytes
                )
            }
            normalBytes.withUnsafeBytes { raw in
                normal.replace(
                    region: MTLRegionMake2D(0, 0, size, size),
                    mipmapLevel: 0, slice: i,
                    withBytes: raw.baseAddress!.advanced(by: offset),
                    bytesPerRow: rowBytes,
                    bytesPerImage: sliceBytes
                )
            }
            ormBytes.withUnsafeBytes { raw in
                orm.replace(
                    region: MTLRegionMake2D(0, 0, size, size),
                    mipmapLevel: 0, slice: i,
                    withBytes: raw.baseAddress!.advanced(by: offset),
                    bytesPerRow: rowBytes,
                    bytesPerImage: sliceBytes
                )
            }
        }
        if let cmdBuf = commandQueue.makeCommandBuffer(),
           let blit = cmdBuf.makeBlitCommandEncoder() {
            blit.generateMipmaps(for: albedo)
            blit.generateMipmaps(for: normal)
            blit.generateMipmaps(for: orm)
            blit.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
        }
        return (albedo, normal, orm)
    }

    private static func fillMaterial(index: Int, albedo: inout [UInt8], normal: inout [UInt8]) {
        switch index {
        case 0: fillMotherboard(&albedo, &normal, index)
        case 1: fillMatteMetal(&albedo, &normal, index, base: float3(0.75, 0.76, 0.78), variation: 0.05)
        case 2: fillGpuShroud(&albedo, &normal, index)
        case 3: fillAccent(&albedo, &normal, index)
        case 4, 5: fillRam(&albedo, &normal, index)
        case 6: fillMatteMetal(&albedo, &normal, index, base: float3(0.14, 0.14, 0.15), variation: 0.04)
        case 7: fillMatteMetal(&albedo, &normal, index, base: float3(1.0, 1.0, 1.0), variation: 0.025)
        case 8: fillFrostedGlass(&albedo, &normal, index)
        case 9: fillCooler(&albedo, &normal, index)
        case 10: fillSSD(&albedo, &normal, index)
        case 11: fillFan(&albedo, &normal, index)
        case 12: fillRGB(&albedo, &normal, index)
        case 13: fillFloor(&albedo, &normal, index)
        case 14: fillSolid(&albedo, &normal, index, float3(0.92, 0.92, 0.94))
        case 15: fillMatteMetal(&albedo, &normal, index, base: float3(0.96, 0.97, 0.99), variation: 0.025)
        case 16: fillMatteMetal(&albedo, &normal, index, base: float3(0.82, 0.87, 0.92), variation: 0.035)
        case 17: fillMotherboard(&albedo, &normal, index)
        case 18: fillMatteMetal(&albedo, &normal, index, base: float3(0.92, 0.94, 0.98), variation: 0.055)
        case 19: fillSolid(&albedo, &normal, index, float3(1.0, 1.0, 1.0))
        case 20: fillBackMetal(&albedo, &normal, index)
        default: fillSolid(&albedo, &normal, index, float3(0.5, 0.5, 0.5))
        }
    }

    private static func sliceOffset(_ index: Int, _ x: Int, _ y: Int) -> Int {
        index * size * size * 4 + (y * size + x) * 4
    }

    private static func writeAlbedo(_ buf: inout [UInt8], _ idx: Int, _ c: float3,
                                    alpha: Float = 1.0) {
        buf[idx] = UInt8(min(max(c.x * 255, 0), 255))
        buf[idx + 1] = UInt8(min(max(c.y * 255, 0), 255))
        buf[idx + 2] = UInt8(min(max(c.z * 255, 0), 255))
        buf[idx + 3] = UInt8(min(max(alpha * 255, 0), 255))
    }

    private static func writeNormal(_ buf: inout [UInt8], _ idx: Int, _ n: float3) {
        let nn = normalize(n)
        writeAlbedo(&buf, idx, float3(nn.x * 0.5 + 0.5, nn.y * 0.5 + 0.5, nn.z * 0.5 + 0.5))
        buf[idx + 3] = 255
    }

    private static func lerp3(_ a: float3, _ b: float3, _ t: Float) -> float3 { a + (b - a) * t }
    private static func stepf(_ e: Float, _ x: Float) -> Float { x < e ? 0 : 1 }
    private static func fract1(_ x: Float) -> Float { x - floor(x) }

    private static func hash2(_ x: Float, _ y: Float) -> Float {
        let s = sin(x * 127.1 + y * 311.7) * 43758.5453
        return s - floor(s)
    }

    /// R=AO, G=roughness multiplier, B=metallic multiplier.
    private static func fillORM(index: Int, bytes: inout [UInt8]) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let i = sliceOffset(index, x, y)
                let fine = hash2(u * 97 + Float(index), v * 97 + 3.7)
                let broad = hash2(u * 13 + 8.1, v * 13 + Float(index))
                var roughness: Float = 1.0
                var ao: Float = 1.0
                switch index {
                case 0, 17:
                    roughness = 0.92 + broad * 0.16
                    ao = 0.94 + fine * 0.06
                case 7: // bead-blasted anodized aluminium
                    roughness = 0.92 + fine * 0.16
                case 8: // clear glass: almost uniform
                    roughness = 0.94 + fine * 0.08
                case 14:
                    roughness = 0.90 + broad * 0.18
                case 15, 16:
                    roughness = 0.88 + fine * 0.20
                case 20:
                    roughness = 0.96 + fine * 0.04
                default:
                    roughness = 0.90 + fine * 0.20
                }
                bytes[i] = UInt8(clamping: Int(ao * 255))
                bytes[i + 1] = UInt8(clamping: Int(min(roughness, 1.0) * 255))
                bytes[i + 2] = 255
                bytes[i + 3] = 255
            }
        }
    }

    // MARK: - Material generators

    private static func fillMotherboard(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                let grain = hash2(u * 127 + 2.1, v * 131 + 9.7)
                let boardModulation = 0.82 + grain * 0.30

                // 分段正交/斜向走线，比随机金点更接近真实 PCB routing。
                let row = floor(v * 10.0)
                let col = floor(u * 9.0)
                let routeU = abs(fract1(u * 13.0 + row * 0.173) - 0.5)
                let routeV = abs(fract1(v * 11.0 + col * 0.217) - 0.5)
                let routeD = abs(fract1((u + v * 0.72) * 8.0) - 0.5)
                let gateU = stepf(0.32, hash2(row, floor(u * 5.0) + 4.0))
                let gateV = stepf(0.38, hash2(col + 7.0, floor(v * 6.0)))
                var traceMask = max((routeU < 0.014 ? 1.0 : 0.0) * gateU,
                                    (routeV < 0.013 ? 1.0 : 0.0) * gateV)
                traceMask = max(traceMask, (routeD < 0.010 ? 1.0 : 0.0) * 0.72)

                // 小型过孔/焊盘，以暗金属圆点连接走线。
                let cell = float2(fract1(u * 18.0), fract1(v * 15.0)) - 0.5
                let pad: Float = (length(cell) < 0.095 ? 1.0 : 0.0) *
                          stepf(0.62, hash2(floor(u * 18.0), floor(v * 15.0)))
                traceMask = min(max(max(traceMask, pad * 0.92), 0.0), 1.0)

                writeAlbedo(&albedo, idx, float3(repeating: boardModulation),
                            alpha: traceMask)
                let nx = (hash2(u * 211, v * 197) - 0.5) * 0.055
                let ny = (hash2(u * 193 + 8, v * 223 + 2) - 0.5) * 0.055
                writeNormal(&normal, idx, float3(nx, ny, 1))
            }
        }
    }

    /// 磨砂金属：随机噪点颗粒，无方向性波浪纹
    private static func fillMatteMetal(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int,
                                       base: float3, variation: Float) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                let n0 = hash2(u * 5.5, v * 5.5)
                let n1 = hash2(u * 11.0 + 2.7, v * 11.0 + 5.1)
                let n2 = hash2(u * 19.0 + 11.0, v * 19.0 + 3.0)
                let grain = n0 * 0.5 + n1 * 0.35 + n2 * 0.15
                let c = base * (1.0 - variation * 0.25 + grain * variation)
                writeAlbedo(&albedo, idx, c)
                let bump = (grain - 0.5) * variation * 0.9
                writeNormal(&normal, idx, normalize(float3(bump, bump * 0.7, 1)))
            }
        }
    }

    /// 深灰喷砂背板：高频多尺度颗粒，颜色变化很弱，主要由微法线和 roughness 塑造。
    private static func fillBackMetal(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                let coarse = hash2(u * 47.0 + 3.1, v * 47.0 + 8.7)
                let fineX = hash2(u * 211.0 + 13.0, v * 193.0 + 5.0)
                let fineY = hash2(u * 197.0 + 29.0, v * 227.0 + 17.0)
                let sparkle = pow(hash2(u * 389.0, v * 401.0), 14.0)
                let modulation = 0.975 + coarse * 0.025 + sparkle * 0.018
                writeAlbedo(&albedo, idx, float3(0.98, 0.99, 1.0) * modulation)
                let nx = (fineX - 0.5) * 0.16
                let ny = (fineY - 0.5) * 0.16
                writeNormal(&normal, idx, float3(nx, ny, 1.0))
            }
        }
    }

    /// 磨砂玻璃：均匀雾面 + 极弱噪点
    private static func fillFrostedGlass(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                let grain = hash2(u * 12, v * 12) * 0.02
                let c = float3(0.90, 0.92, 0.95) + float3(repeating: grain - 0.01)
                writeAlbedo(&albedo, idx, c)
                let bump = (hash2(u * 20, v * 20) - 0.5) * 0.03
                writeNormal(&normal, idx, float3(bump, bump, 1))
            }
        }
    }

    private static func fillBrushedMetal(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int,
                                         base: float3, scratch: Float) {
        fillMatteMetal(&albedo, &normal, slice, base: base, variation: scratch * 0.1)
    }

    private static func fillGpuShroud(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                var c = float3(0.06, 0.06, 0.08)
                let vent = max(stepf(0.88, fract1(u * 24)), stepf(0.88, fract1(v * 18)))
                c = lerp3(c, float3(repeating: 0.02), vent * 0.6)
                let edge = stepf(0.95, fract1(u * 8)) * 0.15
                c += float3(repeating: edge)
                writeAlbedo(&albedo, idx, c)
                let bump = (hash2(u * 50, v * 50) - 0.5) * 0.3
                writeNormal(&normal, idx, float3(bump, bump * 0.5, 1))
            }
        }
    }

    private static func fillAccent(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        fillSolid(&albedo, &normal, slice, float3(0.9, 0.15, 0.05))
    }

    private static func fillRam(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                let stripe = stepf(0.5, fract1(v * 16))
                var c = lerp3(float3(0.12, 0.02, 0.02), float3(0.25, 0.04, 0.04), stripe)
                if slice == 5 {
                    let rgb = stepf(0.5, fract1(u * 4 + v * 2))
                    c = lerp3(c, float3(0.9, 0.1, 0.2), rgb * 0.4)
                }
                writeAlbedo(&albedo, idx, c)
                writeNormal(&normal, idx, float3(0, 0, 1))
            }
        }
    }

    private static func fillGlass(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        fillFrostedGlass(&albedo, &normal, slice)
    }

    private static func fillCooler(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size)
                let idx = sliceOffset(slice, x, y)
                let fin = stepf(0.7, fract1(u * 32))
                let c = lerp3(float3(0.28, 0.28, 0.3), float3(0.35, 0.35, 0.38), fin)
                writeAlbedo(&albedo, idx, c)
                let nx = fin * 0.4 - 0.2
                writeNormal(&normal, idx, float3(nx, 0, 1))
            }
        }
    }

    private static func fillSSD(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                var c = float3(0.05, 0.05, 0.06)
                let label = (u > 0.15 && u < 0.85 && v > 0.2 && v < 0.8) ? float3(0.12, 0.12, 0.14) : c
                c = label
                writeAlbedo(&albedo, idx, c)
                writeNormal(&normal, idx, float3(0, 0, 1))
            }
        }
    }

    private static func fillFan(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        fillBrushedMetal(&albedo, &normal, slice, base: float3(0.1, 0.1, 0.12), scratch: 0.2)
    }

    private static func fillFloor(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let u = Float(x) / Float(size), v = Float(y) / Float(size)
                let idx = sliceOffset(slice, x, y)
                let n0 = hash2(u * 6, v * 6)
                let n1 = hash2(u * 14 + 1.3, v * 14 + 2.1)
                let grain = n0 * 0.65 + n1 * 0.35
                let c = float3(0.54, 0.56, 0.59) * (0.97 + grain * 0.06)
                writeAlbedo(&albedo, idx, c)
                let bump = (grain - 0.5) * 0.04
                writeNormal(&normal, idx, float3(bump, bump, 1))
            }
        }
    }

    private static func fillRGB(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int) {
        for y in 0..<size {
            for x in 0..<size {
                let idx = sliceOffset(slice, x, y)
                writeAlbedo(&albedo, idx, float3(0.025, 0.10, 1.0))
                writeNormal(&normal, idx, float3(0, 0, 1))
            }
        }
    }

    private static func fillSolid(_ albedo: inout [UInt8], _ normal: inout [UInt8], _ slice: Int, _ c: float3) {
        for y in 0..<size {
            for x in 0..<size {
                let idx = sliceOffset(slice, x, y)
                writeAlbedo(&albedo, idx, c)
                writeNormal(&normal, idx, float3(0, 0, 1))
            }
        }
    }
}
