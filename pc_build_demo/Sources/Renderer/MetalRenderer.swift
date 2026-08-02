import Metal
import MetalKit
import QuartzCore
import simd

struct FrameUniforms {
    var viewMatrix: float4x4
    var projMatrix: float4x4
    var viewProjMatrix: float4x4
    var viewProjNoJitter: float4x4
    var invViewProjNoJitter: float4x4
    var invViewProjMatrix: float4x4
    var prevViewProjNoJitter: float4x4
    var lightViewProjMatrix: float4x4
    var cameraPos: float3
    var time: Float
    var _pad0: Float = 0
    var screenSize: float2
    var displaySize: float2
    var nearPlane: Float
    var farPlane: Float
    var shadowBias: Float
    var _pad1: Float = 0
    var _pad2: float2 = .zero
    var lightDir: float4
    var enableGTAO: Int32
    var enableSSR: Int32
    var enableRayTracing: Int32
    var enableShadows: Int32
    var taaReset: Int32
    var debugShadowMode: Int32
    var enableSSGI: Int32
}

struct ObjectUniforms {
    var modelMatrix: float4x4
    var prevModelMatrix: float4x4
    var normalMatrix: float4x4
    var materialIndex: Int32
    var _pad: float3 = .zero
}

struct GPUMaterial {
    var albedo: float3
    var metallic: Float
    var roughness: Float
    var ao: Float
    var emissive: float3
    var _pad: Float = 0
    var optical: float4
}

final class MetalRenderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let library: MTLLibrary

    // Pipelines
    var gbufferPipeline: MTLRenderPipelineState!
    var glassPipeline: MTLRenderPipelineState!
    var shadowPipeline: MTLRenderPipelineState!
    var lightingPipeline: MTLRenderPipelineState!
    var compositePipeline: MTLRenderPipelineState!
    var ssrCompositePipeline: MTLRenderPipelineState!
    var presentPipeline: MTLRenderPipelineState!
    var debugShadowRawPipeline: MTLRenderPipelineState!
    var debugShadowProjectPipeline: MTLRenderPipelineState!
    var debugShadowFactorPipeline: MTLRenderPipelineState!
    var overlayShadowPipPipeline: MTLRenderPipelineState!
    var packShadowPipeline: MTLComputePipelineState!
    var taaPipeline: MTLRenderPipelineState!
    var gtaoPipeline: MTLComputePipelineState!
    var gtaoBlurPipeline: MTLComputePipelineState!
    var ssgiPipeline: MTLComputePipelineState!
    var ssgiBlurPipeline: MTLComputePipelineState!
    var ssgiCompositePipeline: MTLRenderPipelineState!
    var ssrPipeline: MTLComputePipelineState!
    var rtReflPipeline: MTLComputePipelineState!
    var rtAOPipeline: MTLComputePipelineState!

    // G-Buffer textures (render resolution)
    var gAlbedoMetallic: MTLTexture!
    var gNormalRoughness: MTLTexture!
    var gEmissiveAO: MTLTexture!
    var depthTexture: MTLTexture!

    // Intermediate
    var gtaoTexture: MTLTexture!
    var gtaoBlurTexture: MTLTexture!
    var ssgiTexture: MTLTexture!
    var ssgiBlurTexture: MTLTexture!
    var ssgiCompositeTexture: MTLTexture!
    var ssrTexture: MTLTexture!
    var litTexture: MTLTexture!
    var rtReflTexture: MTLTexture!
    var rtAOTexture: MTLTexture!
    var finalTexture: MTLTexture!
    var transparentTexture: MTLTexture!
    var upscaledTexture: MTLTexture!
    var taaHistoryTexture: MTLTexture!
    var motionTexture: MTLTexture!
    var shadowMap: MTLTexture!
    var shadowPacked: MTLTexture!

    var depthState: MTLDepthStencilState!
    var transparentDepthState: MTLDepthStencilState!
    var sampler: MTLSamplerState!
    var shadowSampler: MTLSamplerState!
    var shadowCompareSampler: MTLSamplerState!

    var metalFX: MetalFXUpscaler!

    let scene: PCScene
    let camera = Camera()

    var frameBuffer: MTLBuffer!
    var materialBuffer: MTLBuffer!
    var objectUniformBuffer: MTLBuffer!
    private let objectUniformStride = MemoryLayout<ObjectUniforms>.stride
    var albedoTextureArray: MTLTexture!
    var normalTextureArray: MTLTexture!
    var ormTextureArray: MTLTexture!
    var materialSampler: MTLSamplerState!

    // Ray tracing
    var supportsRayTracing = false
    var accelerationStructure: MTLAccelerationStructure?
    var scratchBuffer: MTLBuffer?
    var rtVertexBuffer: MTLBuffer?
    var rtIndexBuffer: MTLBuffer?
    var rtAccelDescriptor: MTLPrimitiveAccelerationStructureDescriptor!
    var rtTriangleCount: Int = 0

    // Feature toggles
    var enableGTAO = true
    var enableSSR = true
    var enableRayTracing = false
    var enableShadows = true
    var enableSSGI = true
    /// 0=关 1=全屏 shadow map 2=右下角 PiP 3=投影采样调试 4=全屏阴影因子
    var debugShadowMode: Int32 = 0

    var time: Float = 0
    var displaySize = float2(1280, 720)
    var renderSize = float2(854, 480)
    private var lastFrameTime: CFTimeInterval = 0
    private var prevViewProjNoJitter = matrix_identity_float4x4
    private var frameIndex: Int = 0
    private var needsTemporalReset = true
    private var jitterPixels = float2(0, 0)
    private var lightViewProj = matrix_identity_float4x4
    private var rtAccelBuilt = false

    init?(view: MTKView) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }

        self.device = device
        self.commandQueue = queue
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        // G-Buffer/透明 pass 使用自建 depthTexture；最终 drawable pass 不应附带深度附件。
        view.depthStencilPixelFormat = .invalid
        view.clearColor = MTLClearColor(red: 0.1, green: 0.1, blue: 0.12, alpha: 1)
        view.sampleCount = 1

        let libPath = Self.metallibPath()
        guard let library = try? device.makeLibrary(URL: URL(fileURLWithPath: libPath)) else {
            print("Failed to load metallib at: \(libPath)")
            return nil
        }
        self.library = library
        supportsRayTracing = device.supportsFamily(.metal3) || device.supportsRaytracing
        scene = PCScene(device: device)
        metalFX = MetalFXUpscaler(device: device)
        super.init()

        buildPipelines()
        buildBuffers()
        objectUniformBuffer = device.makeBuffer(
            length: objectUniformStride * scene.objects.count, options: .storageModeShared)
        resizeTextures(displayWidth: 1280, displayHeight: 720)

        if selectedIndex() < 0 { scene.selectNext() }
        print("特性: GTAO=\(enableGTAO) SSGI=\(enableSSGI) 阴影=\(enableShadows) 光追=\(enableRayTracing) SSR=\(enableSSR)")
        print("阴影调试: 按 D 切换 (关/全屏/PiP/投影/阴影因子)")
    }

    private static func metallibPath() -> String {
        let exe = Bundle.main.executablePath ?? CommandLine.arguments[0]
        let dir = (exe as NSString).deletingLastPathComponent
        let candidates = [
            "\(dir)/default.metallib",
            "\(dir)/../default.metallib",
            FileManager.default.currentDirectoryPath + "/build/default.metallib",
            FileManager.default.currentDirectoryPath + "/pc_build_demo/build/default.metallib",
        ]
        for p in candidates {
            if FileManager.default.fileExists(atPath: p) { return p }
        }
        return candidates[2]
    }

    private func selectedIndex() -> Int { scene.selectedIndex }

    private func buildPipelines() {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3; vd.attributes[0].offset = 0; vd.attributes[0].bufferIndex = 0
        vd.attributes[1].format = .float3; vd.attributes[1].offset = 12; vd.attributes[1].bufferIndex = 0
        vd.attributes[2].format = .float2; vd.attributes[2].offset = 24; vd.attributes[2].bufferIndex = 0
        vd.layouts[0].stride = MemoryLayout<Vertex>.stride

        // G-Buffer
        let gbufDesc = MTLRenderPipelineDescriptor()
        gbufDesc.vertexFunction = library.makeFunction(name: "gbuffer_vertex")
        gbufDesc.fragmentFunction = library.makeFunction(name: "gbuffer_fragment")
        gbufDesc.vertexDescriptor = vd
        gbufDesc.colorAttachments[0].pixelFormat = .rgba16Float
        gbufDesc.colorAttachments[1].pixelFormat = .rgba16Float
        gbufDesc.colorAttachments[2].pixelFormat = .rgba16Float
        gbufDesc.colorAttachments[3].pixelFormat = .rg16Float
        gbufDesc.depthAttachmentPixelFormat = .depth32Float
        gbufferPipeline = try! device.makeRenderPipelineState(descriptor: gbufDesc)

        let glassDesc = MTLRenderPipelineDescriptor()
        glassDesc.vertexFunction = library.makeFunction(name: "glass_vertex")
        glassDesc.fragmentFunction = library.makeFunction(name: "glass_fragment")
        glassDesc.vertexDescriptor = vd
        glassDesc.colorAttachments[0].pixelFormat = .rgba16Float
        glassDesc.colorAttachments[0].isBlendingEnabled = true
        glassDesc.colorAttachments[0].rgbBlendOperation = .add
        glassDesc.colorAttachments[0].alphaBlendOperation = .add
        glassDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        glassDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        glassDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
        glassDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        glassDesc.depthAttachmentPixelFormat = .depth32Float
        glassPipeline = try! device.makeRenderPipelineState(descriptor: glassDesc)

        // Shadow depth
        let shadowDesc = MTLRenderPipelineDescriptor()
        shadowDesc.vertexFunction = library.makeFunction(name: "shadow_vertex")
        shadowDesc.vertexDescriptor = vd
        shadowDesc.depthAttachmentPixelFormat = .depth32Float
        shadowDesc.colorAttachments[0].pixelFormat = .invalid
        shadowPipeline = try! device.makeRenderPipelineState(descriptor: shadowDesc)

        // Lighting (fullscreen)
        let lightDesc = MTLRenderPipelineDescriptor()
        lightDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        lightDesc.fragmentFunction = library.makeFunction(name: "lighting_fragment")
        lightDesc.colorAttachments[0].pixelFormat = .rgba16Float
        lightingPipeline = try! device.makeRenderPipelineState(descriptor: lightDesc)

        // Composite RT
        let compDesc = MTLRenderPipelineDescriptor()
        compDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        compDesc.fragmentFunction = library.makeFunction(name: "composite_rt_fragment")
        compDesc.colorAttachments[0].pixelFormat = .rgba16Float
        compositePipeline = try! device.makeRenderPipelineState(descriptor: compDesc)

        let ssrCompDesc = MTLRenderPipelineDescriptor()
        ssrCompDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        ssrCompDesc.fragmentFunction = library.makeFunction(name: "ssr_composite_fragment")
        ssrCompDesc.colorAttachments[0].pixelFormat = .rgba16Float
        ssrCompositePipeline = try! device.makeRenderPipelineState(descriptor: ssrCompDesc)

        let ssgiCompDesc = MTLRenderPipelineDescriptor()
        ssgiCompDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        ssgiCompDesc.fragmentFunction = library.makeFunction(name: "ssgi_composite_fragment")
        ssgiCompDesc.colorAttachments[0].pixelFormat = .rgba16Float
        ssgiCompositePipeline = try! device.makeRenderPipelineState(descriptor: ssgiCompDesc)

        // Present
        let presDesc = MTLRenderPipelineDescriptor()
        presDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        presDesc.fragmentFunction = library.makeFunction(name: "overlay_fragment")
        presDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        presentPipeline = try! device.makeRenderPipelineState(descriptor: presDesc)

        let dbgRawDesc = MTLRenderPipelineDescriptor()
        dbgRawDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        dbgRawDesc.fragmentFunction = library.makeFunction(name: "debug_shadow_raw_fragment")
        dbgRawDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        debugShadowRawPipeline = try! device.makeRenderPipelineState(descriptor: dbgRawDesc)

        let dbgProjDesc = MTLRenderPipelineDescriptor()
        dbgProjDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        dbgProjDesc.fragmentFunction = library.makeFunction(name: "debug_shadow_project_fragment")
        dbgProjDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        debugShadowProjectPipeline = try! device.makeRenderPipelineState(descriptor: dbgProjDesc)

        let dbgFactorDesc = MTLRenderPipelineDescriptor()
        dbgFactorDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        dbgFactorDesc.fragmentFunction = library.makeFunction(name: "debug_shadow_factor_fragment")
        dbgFactorDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        debugShadowFactorPipeline = try! device.makeRenderPipelineState(descriptor: dbgFactorDesc)

        let pipDesc = MTLRenderPipelineDescriptor()
        pipDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        pipDesc.fragmentFunction = library.makeFunction(name: "overlay_shadow_pip_fragment")
        pipDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        overlayShadowPipPipeline = try! device.makeRenderPipelineState(descriptor: pipDesc)

        packShadowPipeline = try! device.makeComputePipelineState(
            function: library.makeFunction(name: "pack_shadow_depth_kernel")!)

        let taaDesc = MTLRenderPipelineDescriptor()
        taaDesc.vertexFunction = library.makeFunction(name: "fullscreen_vertex")
        taaDesc.fragmentFunction = library.makeFunction(name: "taa_fragment")
        taaDesc.colorAttachments[0].pixelFormat = .rgba16Float
        taaPipeline = try! device.makeRenderPipelineState(descriptor: taaDesc)

        gtaoPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "gtao_kernel")!)
        gtaoBlurPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "gtao_blur_kernel")!)
        ssgiPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "ssgi_kernel")!)
        ssgiBlurPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "ssgi_blur_kernel")!)
        ssrPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "ssr_kernel")!)
        rtReflPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "rt_reflections_kernel")!)
        rtAOPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "rt_ao_kernel")!)

        let dsDesc = MTLDepthStencilDescriptor()
        dsDesc.depthCompareFunction = .less
        dsDesc.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: dsDesc)
        let transparentDS = MTLDepthStencilDescriptor()
        transparentDS.depthCompareFunction = .lessEqual
        transparentDS.isDepthWriteEnabled = false
        transparentDepthState = device.makeDepthStencilState(descriptor: transparentDS)

        let sampDesc = MTLSamplerDescriptor()
        sampDesc.minFilter = .linear; sampDesc.magFilter = .linear
        sampDesc.sAddressMode = .clampToEdge; sampDesc.tAddressMode = .clampToEdge
        sampler = device.makeSamplerState(descriptor: sampDesc)

        let shadowSampDesc = MTLSamplerDescriptor()
        shadowSampDesc.minFilter = .linear
        shadowSampDesc.magFilter = .linear
        shadowSampDesc.mipFilter = .notMipmapped
        shadowSampDesc.sAddressMode = .clampToBorderColor
        shadowSampDesc.tAddressMode = .clampToBorderColor
        shadowSampDesc.borderColor = .opaqueWhite
        shadowSampler = device.makeSamplerState(descriptor: shadowSampDesc)!

        let shadowCmpDesc = MTLSamplerDescriptor()
        shadowCmpDesc.compareFunction = .lessEqual
        shadowCmpDesc.minFilter = .linear
        shadowCmpDesc.magFilter = .linear
        shadowCmpDesc.sAddressMode = .clampToBorderColor
        shadowCmpDesc.tAddressMode = .clampToBorderColor
        shadowCmpDesc.borderColor = .opaqueWhite
        shadowCompareSampler = device.makeSamplerState(descriptor: shadowCmpDesc)!

        let matSampDesc = MTLSamplerDescriptor()
        matSampDesc.minFilter = .linear; matSampDesc.magFilter = .linear
        matSampDesc.mipFilter = .linear
        matSampDesc.maxAnisotropy = 8
        matSampDesc.sAddressMode = .repeat; matSampDesc.tAddressMode = .repeat
        materialSampler = device.makeSamplerState(descriptor: matSampDesc)!
    }

    private func buildBuffers() {
        frameBuffer = device.makeBuffer(length: MemoryLayout<FrameUniforms>.stride, options: .storageModeShared)

        var gpuMats: [GPUMaterial] = scene.materials.map { m in
            GPUMaterial(albedo: m.albedo, metallic: m.metallic, roughness: m.roughness,
                        ao: m.ao, emissive: m.emissive,
                        optical: float4(m.opacity, m.ior, m.normalScale, m.roughnessScale))
        }
        materialBuffer = device.makeBuffer(bytes: &gpuMats,
            length: MemoryLayout<GPUMaterial>.stride * gpuMats.count, options: .storageModeShared)

        let tex = ProceduralTextures.makeTextureArrays(device: device, commandQueue: commandQueue)
        albedoTextureArray = tex.albedo
        normalTextureArray = tex.normal
        ormTextureArray = tex.orm
    }

    private func setupRayTracing() {
        supportsRayTracing = device.supportsFamily(.metal3) || device.supportsRaytracing
        guard supportsRayTracing else {
            print("Ray tracing not supported on this device")
            return
        }

        var allIndices: [UInt32] = []
        var vertexOffset = 0
        var totalVerts = 0

        for obj in scene.objects {
            let mesh = obj.mesh
            let vertCount = mesh.vertexCount
            totalVerts += vertCount

            if mesh.useIndexed, let ib = mesh.indexBuffer {
                let iptr = ib.contents().assumingMemoryBound(to: UInt16.self)
                for i in 0..<mesh.indexCount {
                    allIndices.append(UInt32(iptr[i]) + UInt32(vertexOffset))
                }
            } else {
                for i in 0..<vertCount { allIndices.append(UInt32(i + vertexOffset)) }
            }
            vertexOffset += vertCount
        }

        rtTriangleCount = allIndices.count / 3
        rtVertexBuffer = device.makeBuffer(length: MemoryLayout<Vertex>.stride * totalVerts,
            options: .storageModeShared)
        rtIndexBuffer = device.makeBuffer(bytes: allIndices,
            length: MemoryLayout<UInt32>.stride * allIndices.count, options: .storageModeShared)

        let meshDesc = MTLAccelerationStructureTriangleGeometryDescriptor()
        meshDesc.vertexBuffer = rtVertexBuffer
        meshDesc.vertexStride = MemoryLayout<Vertex>.stride
        meshDesc.indexBuffer = rtIndexBuffer
        meshDesc.indexType = .uint32
        meshDesc.triangleCount = rtTriangleCount

        rtAccelDescriptor = MTLPrimitiveAccelerationStructureDescriptor()
        rtAccelDescriptor.geometryDescriptors = [meshDesc]

        let sizes = device.accelerationStructureSizes(descriptor: rtAccelDescriptor)
        guard let accel = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let scratch = device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate) else { return }

        accelerationStructure = accel
        scratchBuffer = scratch
        fillRTVerticesWorldSpace()
        guard let cmdBuf = commandQueue.makeCommandBuffer(),
              let encoder = cmdBuf.makeAccelerationStructureCommandEncoder() else { return }
        encoder.build(accelerationStructure: accel, descriptor: rtAccelDescriptor,
                      scratchBuffer: scratch, scratchBufferOffset: 0)
        encoder.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        rtAccelBuilt = true
        print("Ray tracing ready (\(rtTriangleCount) triangles)")
    }

    /// 在同一 command buffer 内 refit（禁止 waitUntilCompleted，否则会每帧卡死 CPU）
    private func encodeRTRefit(_ cmdBuf: MTLCommandBuffer) {
        guard rtAccelBuilt, let accel = accelerationStructure, let scratch = scratchBuffer else { return }
        fillRTVerticesWorldSpace()
        guard let encoder = cmdBuf.makeAccelerationStructureCommandEncoder() else { return }
        encoder.refit(
            sourceAccelerationStructure: accel,
            descriptor: rtAccelDescriptor,
            destinationAccelerationStructure: accel,
            scratchBuffer: scratch,
            scratchBufferOffset: 0
        )
        encoder.endEncoding()
    }

    private func updateObjectUniforms() {
        let ptr = objectUniformBuffer.contents().assumingMemoryBound(to: ObjectUniforms.self)
        for (i, obj) in scene.objects.enumerated() {
            ptr[i] = ObjectUniforms(
                modelMatrix: obj.transform,
                prevModelMatrix: obj.prevTransform,
                normalMatrix: Math.normalMatrix(from: obj.transform),
                materialIndex: Int32(obj.materialIndex)
            )
        }
    }

    private func fillRTVerticesWorldSpace() {
        guard let rtVertexBuffer else { return }
        let dst = rtVertexBuffer.contents().assumingMemoryBound(to: Vertex.self)
        var vOffset = 0
        for obj in scene.objects {
            let mesh = obj.mesh
            let m = obj.transform
            let nm = Math.normalMatrix(from: m)
            let src = mesh.vertexBuffer.contents().assumingMemoryBound(to: Vertex.self)
            for i in 0..<mesh.vertexCount {
                let v = src[i]
                let wp = m * float4(v.position, 1.0)
                let wn4 = nm * float4(v.normal, 0.0)
                let wn = normalize(float3(wn4.x, wn4.y, wn4.z))
                dst[vOffset + i] = Vertex(position: float3(wp.x, wp.y, wp.z), normal: wn, texCoord: v.texCoord)
            }
            vOffset += mesh.vertexCount
        }
    }

    func resizeTextures(displayWidth: Int, displayHeight: Int) {
        let dw = max(displayWidth, 1), dh = max(displayHeight, 1)
        displaySize = float2(Float(dw), Float(dh))
        metalFX.resize(outputW: dw, outputH: dh)
        let rw = metalFX.inputWidth, rh = metalFX.inputHeight
        renderSize = float2(Float(rw), Float(rh))

        func makeTex(_ w: Int, _ h: Int, _ format: MTLPixelFormat,
                     _ usage: MTLTextureUsage = [.renderTarget, .shaderRead]) -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
            d.usage = usage
            d.storageMode = .private
            return device.makeTexture(descriptor: d)!
        }

        gAlbedoMetallic = makeTex(rw, rh, .rgba16Float)
        gNormalRoughness = makeTex(rw, rh, .rgba16Float)
        gEmissiveAO = makeTex(rw, rh, .rgba16Float)
        depthTexture = makeTex(rw, rh, .depth32Float, [.renderTarget, .shaderRead])
        gtaoTexture = makeTex(rw, rh, .rgba16Float, [.shaderRead, .shaderWrite])
        gtaoBlurTexture = makeTex(rw, rh, .rgba16Float, [.shaderRead, .shaderWrite])
        ssgiTexture = makeTex(rw, rh, .rgba16Float, [.shaderRead, .shaderWrite])
        ssgiBlurTexture = makeTex(rw, rh, .rgba16Float, [.shaderRead, .shaderWrite])
        ssgiCompositeTexture = makeTex(rw, rh, .rgba16Float)
        ssrTexture = makeTex(rw, rh, .rgba16Float, [.shaderRead, .shaderWrite])
        litTexture = makeTex(rw, rh, .rgba16Float)
        rtReflTexture = makeTex(rw, rh, .rgba16Float, [.shaderRead, .shaderWrite])
        rtAOTexture = makeTex(rw, rh, .r16Float, [.shaderRead, .shaderWrite])
        finalTexture = makeTex(rw, rh, .rgba16Float)
        transparentTexture = makeTex(rw, rh, .rgba16Float)
        motionTexture = makeTex(rw, rh, .rg16Float, [.renderTarget, .shaderRead, .shaderWrite])
        upscaledTexture = makeTex(dw, dh, .rgba16Float, [.renderTarget, .shaderWrite, .shaderRead])
        taaHistoryTexture = makeTex(rw, rh, .rgba16Float, [.shaderRead, .shaderWrite])

        let smDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: 2048, height: 2048, mipmapped: false)
        smDesc.usage = [.renderTarget, .shaderRead]
        smDesc.storageMode = .private
        shadowMap = device.makeTexture(descriptor: smDesc)!

        let spDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: 2048, height: 2048, mipmapped: false)
        spDesc.usage = [.shaderRead, .shaderWrite]
        spDesc.storageMode = .private
        shadowPacked = device.makeTexture(descriptor: spDesc)!

        frameIndex = 0
        prevViewProjNoJitter = matrix_identity_float4x4
        needsTemporalReset = true
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        resizeTextures(displayWidth: Int(size.width), displayHeight: Int(size.height))
    }

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let passDesc = view.currentRenderPassDescriptor,
              let cmdBuf = commandQueue.makeCommandBuffer() else { return }

        time += 1.0 / 60.0
        let now = CACurrentMediaTime()
        let dt = lastFrameTime > 0 ? Float(now - lastFrameTime) : 1.0 / 60.0
        lastFrameTime = now

        scene.update(deltaTime: dt)
        camera.autoOrbit(deltaTime: dt)
        updateUniforms()
        updateObjectUniforms()

        // 1. Shadow map pass
        let runShadow = enableShadows || debugShadowMode > 0
        if runShadow {
            let shadowPass = MTLRenderPassDescriptor()
            shadowPass.depthAttachment.texture = shadowMap
            shadowPass.depthAttachment.loadAction = .clear
            shadowPass.depthAttachment.storeAction = .store
            shadowPass.depthAttachment.clearDepth = 1.0
            if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: shadowPass) {
                enc.setRenderPipelineState(shadowPipeline)
                enc.setDepthStencilState(depthState)
                enc.setCullMode(.none)
                enc.setViewport(MTLViewport(
                    originX: 0, originY: 0,
                    width: Double(shadowMap.width), height: Double(shadowMap.height),
                    znear: 0, zfar: 1))
                enc.setDepthBias(0.0015, slopeScale: 2.5, clamp: 0.02)
                drawScene(enc, shadowPass: true)
                enc.endEncoding()
            }
            packShadowMap(cmdBuf)
        }

        // 2. G-Buffer pass
        let gbufPass = MTLRenderPassDescriptor()
        gbufPass.colorAttachments[0].texture = gAlbedoMetallic
        gbufPass.colorAttachments[0].loadAction = .clear
        gbufPass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        gbufPass.colorAttachments[0].storeAction = .store
        gbufPass.colorAttachments[1].texture = gNormalRoughness
        gbufPass.colorAttachments[1].loadAction = .clear
        gbufPass.colorAttachments[1].storeAction = .store
        gbufPass.colorAttachments[2].texture = gEmissiveAO
        gbufPass.colorAttachments[2].loadAction = .clear
        gbufPass.colorAttachments[2].storeAction = .store
        gbufPass.colorAttachments[3].texture = motionTexture
        gbufPass.colorAttachments[3].loadAction = .clear
        gbufPass.colorAttachments[3].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        gbufPass.colorAttachments[3].storeAction = .store
        gbufPass.depthAttachment.texture = depthTexture
        gbufPass.depthAttachment.loadAction = .clear
        gbufPass.depthAttachment.storeAction = .store
        gbufPass.depthAttachment.clearDepth = 1.0

        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: gbufPass) {
            enc.setRenderPipelineState(gbufferPipeline)
            enc.setDepthStencilState(depthState)
            enc.setFragmentBuffer(materialBuffer, offset: 0, index: 0)
            enc.setFragmentTexture(albedoTextureArray, index: 8)
            enc.setFragmentTexture(normalTextureArray, index: 9)
            enc.setFragmentTexture(ormTextureArray, index: 10)
            enc.setFragmentSamplerState(materialSampler, index: 2)
            drawScene(enc, shadowPass: false)
            enc.endEncoding()
        }

        // 3. GTAO
        if enableGTAO || enableSSGI {
            runCompute(cmdBuf, pipeline: gtaoPipeline, outTex: gtaoTexture,
                       textures: [(depthTexture, 0), (gNormalRoughness, 1)])
            runCompute(cmdBuf, pipeline: gtaoBlurPipeline, outTex: gtaoBlurTexture,
                       textures: [(gtaoTexture, 0), (depthTexture, 1), (gNormalRoughness, 2)])
        }

        // 4. PBR Lighting pass
        let lightPass = MTLRenderPassDescriptor()
        lightPass.colorAttachments[0].texture = litTexture
        lightPass.colorAttachments[0].loadAction = .clear
        lightPass.colorAttachments[0].storeAction = .store
        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: lightPass) {
            enc.setRenderPipelineState(lightingPipeline)
            enc.setFragmentBuffer(frameBuffer, offset: 0, index: 0)
            enc.setFragmentTexture(gAlbedoMetallic, index: 0)
            enc.setFragmentTexture(gNormalRoughness, index: 1)
            enc.setFragmentTexture(gEmissiveAO, index: 2)
            enc.setFragmentTexture(depthTexture, index: 3)
            enc.setFragmentTexture(enableGTAO ? gtaoBlurTexture : gtaoTexture, index: 4)
            enc.setFragmentTexture(ssrTexture, index: 5)
            enc.setFragmentTexture(shadowMap, index: 6)
            enc.setFragmentSamplerState(sampler, index: 0)
            enc.setFragmentSamplerState(shadowCompareSampler, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }

        // 5. 光追合成（渲染分辨率，MetalFX 之前）
        var preUpscale: MTLTexture = litTexture
        if enableRayTracing, let accel = accelerationStructure {
            if scene.needsRTRefit {
                encodeRTRefit(cmdBuf)
                // refit 与光追之间插入 barrier，确保 AS 更新完成
                if let blit = cmdBuf.makeBlitCommandEncoder() { blit.endEncoding() }
            }
            runRTCompute(cmdBuf, pipeline: rtReflPipeline, outTex: rtReflTexture, accel: accel)
            // RT AO 可选，合成阶段不再乘算（GTAO 已覆盖）
            // runRTAOCompute(cmdBuf, pipeline: rtAOPipeline, outTex: rtAOTexture, accel: accel)
            let rtPass = MTLRenderPassDescriptor()
            rtPass.colorAttachments[0].texture = finalTexture
            rtPass.colorAttachments[0].loadAction = .clear
            rtPass.colorAttachments[0].storeAction = .store
            if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rtPass) {
                enc.setRenderPipelineState(compositePipeline)
                enc.setFragmentBuffer(frameBuffer, offset: 0, index: 0)
                enc.setFragmentTexture(litTexture, index: 0)
                enc.setFragmentTexture(rtReflTexture, index: 1)
                enc.setFragmentTexture(rtAOTexture, index: 2)
                enc.setFragmentTexture(depthTexture, index: 3)
                enc.setFragmentSamplerState(sampler, index: 0)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                enc.endEncoding()
            }
            preUpscale = finalTexture
        }

        // 6. SSR 合成（渲染分辨率，MetalFX 之前）
        if enableSSR {
            let ssrInput = preUpscale
            runCompute(cmdBuf, pipeline: ssrPipeline, outTex: ssrTexture,
                       textures: [(depthTexture, 0), (gNormalRoughness, 1), (gAlbedoMetallic, 2), (ssrInput, 3)])
            let ssrPass = MTLRenderPassDescriptor()
            ssrPass.colorAttachments[0].texture = finalTexture
            ssrPass.colorAttachments[0].loadAction = .clear
            ssrPass.colorAttachments[0].storeAction = .store
            if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: ssrPass) {
                enc.setRenderPipelineState(ssrCompositePipeline)
                enc.setFragmentTexture(ssrInput, index: 0)
                enc.setFragmentTexture(ssrTexture, index: 1)
                enc.setFragmentTexture(gAlbedoMetallic, index: 2)
                enc.setFragmentTexture(gNormalRoughness, index: 3)
                enc.setFragmentSamplerState(sampler, index: 0)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                enc.endEncoding()
            }
            preUpscale = finalTexture
        }

        // 7. 单次屏幕空间 diffuse bounce
        if enableSSGI {
            runCompute(cmdBuf, pipeline: ssgiPipeline, outTex: ssgiTexture,
                       textures: [(preUpscale, 0), (depthTexture, 1), (gNormalRoughness, 2),
                                  (gAlbedoMetallic, 3), (gtaoBlurTexture, 4)])
            runCompute(cmdBuf, pipeline: ssgiBlurPipeline, outTex: ssgiBlurTexture,
                       textures: [(ssgiTexture, 0), (depthTexture, 1), (gNormalRoughness, 2)])
            let giPass = MTLRenderPassDescriptor()
            giPass.colorAttachments[0].texture = ssgiCompositeTexture
            giPass.colorAttachments[0].loadAction = .clear
            giPass.colorAttachments[0].storeAction = .store
            if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: giPass) {
                enc.setRenderPipelineState(ssgiCompositePipeline)
                enc.setFragmentTexture(preUpscale, index: 0)
                enc.setFragmentTexture(ssgiBlurTexture, index: 1)
                enc.setFragmentTexture(gAlbedoMetallic, index: 2)
                enc.setFragmentSamplerState(sampler, index: 0)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                enc.endEncoding()
            }
            preUpscale = ssgiCompositeTexture
        }

        // 8. Forward transparent glass（opaque 合成完成后、TAA 之前）
        blit(cmdBuf, from: preUpscale, to: transparentTexture)
        let glassPass = MTLRenderPassDescriptor()
        glassPass.colorAttachments[0].texture = transparentTexture
        glassPass.colorAttachments[0].loadAction = .load
        glassPass.colorAttachments[0].storeAction = .store
        glassPass.depthAttachment.texture = depthTexture
        glassPass.depthAttachment.loadAction = .load
        glassPass.depthAttachment.storeAction = .dontCare
        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: glassPass) {
            enc.setRenderPipelineState(glassPipeline)
            enc.setDepthStencilState(transparentDepthState)
            enc.setCullMode(.none)
            enc.setFragmentBuffer(materialBuffer, offset: 0, index: 0)
            enc.setFragmentTexture(preUpscale, index: 0)
            enc.setFragmentSamplerState(sampler, index: 0)
            drawTransparentScene(enc)
            enc.endEncoding()
        }
        preUpscale = transparentTexture

        // 9. 时序抗锯齿：MetalFX 超分 或 100% 内置 TAA
        var presentSource: MTLTexture = preUpscale
        let useNativeTAA = !metalFX.shouldUpscale
        if metalFX.shouldUpscale {
            metalFX.encode(
                commandBuffer: cmdBuf,
                color: preUpscale,
                depth: depthTexture,
                motion: motionTexture,
                output: upscaledTexture,
                jitter: jitterPixels,
                reset: needsTemporalReset
            )
            needsTemporalReset = false
            presentSource = upscaledTexture
        } else if useNativeTAA {
            let taaPass = MTLRenderPassDescriptor()
            taaPass.colorAttachments[0].texture = upscaledTexture
            taaPass.colorAttachments[0].loadAction = .clear
            taaPass.colorAttachments[0].storeAction = .store
            if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: taaPass) {
                enc.setRenderPipelineState(taaPipeline)
                enc.setFragmentBuffer(frameBuffer, offset: 0, index: 0)
                enc.setFragmentTexture(preUpscale, index: 0)
                enc.setFragmentTexture(taaHistoryTexture, index: 1)
                enc.setFragmentTexture(motionTexture, index: 2)
                enc.setFragmentTexture(depthTexture, index: 3)
                enc.setFragmentSamplerState(sampler, index: 0)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                enc.endEncoding()
            }
            blit(cmdBuf, from: upscaledTexture, to: taaHistoryTexture)
            needsTemporalReset = false
            presentSource = upscaledTexture
        }

        // 10. Present to screen
        passDesc.colorAttachments[0].loadAction = .clear
        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: passDesc) {
            switch debugShadowMode {
            case 1:
                enc.setRenderPipelineState(debugShadowRawPipeline)
                enc.setFragmentTexture(shadowPacked, index: 0)
            case 3:
                enc.setRenderPipelineState(debugShadowProjectPipeline)
                enc.setFragmentBuffer(frameBuffer, offset: 0, index: 0)
                enc.setFragmentTexture(depthTexture, index: 1)
                enc.setFragmentTexture(shadowPacked, index: 2)
            case 4:
                enc.setRenderPipelineState(debugShadowFactorPipeline)
                enc.setFragmentBuffer(frameBuffer, offset: 0, index: 0)
                enc.setFragmentTexture(depthTexture, index: 1)
                enc.setFragmentTexture(gNormalRoughness, index: 2)
                enc.setFragmentTexture(shadowMap, index: 3)
                enc.setFragmentSamplerState(sampler, index: 0)
                enc.setFragmentSamplerState(shadowCompareSampler, index: 1)
            case 2:
                enc.setRenderPipelineState(overlayShadowPipPipeline)
                enc.setFragmentTexture(presentSource, index: 0)
                enc.setFragmentTexture(shadowPacked, index: 1)
            default:
                enc.setRenderPipelineState(presentPipeline)
                enc.setFragmentTexture(presentSource, index: 0)
            }
            enc.setFragmentSamplerState(sampler, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }

        cmdBuf.present(drawable)
        cmdBuf.commit()
        scene.commitPreviousTransforms()
    }

    private func drawScene(_ enc: MTLRenderCommandEncoder, shadowPass: Bool) {
        enc.setVertexBuffer(frameBuffer, offset: 0, index: 2)
        if !shadowPass {
            enc.setFragmentBuffer(frameBuffer, offset: 0, index: 2)
        }

        for (i, obj) in scene.objects.enumerated() {
            if obj.isTransparent { continue }
            if shadowPass && !obj.castsShadow { continue }
            let offset = i * objectUniformStride
            enc.setVertexBuffer(obj.mesh.vertexBuffer, offset: 0, index: 0)
            enc.setVertexBuffer(objectUniformBuffer, offset: offset, index: 1)
            if !shadowPass { enc.setFragmentBuffer(objectUniformBuffer, offset: offset, index: 1) }

            if obj.mesh.useIndexed, let ib = obj.mesh.indexBuffer {
                enc.drawIndexedPrimitives(type: .triangle, indexCount: obj.mesh.indexCount,
                    indexType: .uint16, indexBuffer: ib, indexBufferOffset: 0)
            } else {
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: obj.mesh.vertexCount)
            }
        }
    }

    private func drawTransparentScene(_ enc: MTLRenderCommandEncoder) {
        enc.setVertexBuffer(frameBuffer, offset: 0, index: 2)
        enc.setFragmentBuffer(frameBuffer, offset: 0, index: 2)
        let sorted = scene.objects.indices
            .filter { scene.objects[$0].isTransparent }
            .sorted {
                let ao = scene.objects[$0]
                let bo = scene.objects[$1]
                let ac = ao.transform * float4((ao.mesh.boundsMin + ao.mesh.boundsMax) * 0.5, 1)
                let bc = bo.transform * float4((bo.mesh.boundsMin + bo.mesh.boundsMax) * 0.5, 1)
                let a = float3(ac.x, ac.y, ac.z)
                let b = float3(bc.x, bc.y, bc.z)
                return simd_distance_squared(a, camera.position) > simd_distance_squared(b, camera.position)
            }
        for i in sorted {
            let obj = scene.objects[i]
            let offset = i * objectUniformStride
            enc.setVertexBuffer(obj.mesh.vertexBuffer, offset: 0, index: 0)
            enc.setVertexBuffer(objectUniformBuffer, offset: offset, index: 1)
            enc.setFragmentBuffer(objectUniformBuffer, offset: offset, index: 1)
            if obj.mesh.useIndexed, let ib = obj.mesh.indexBuffer {
                enc.drawIndexedPrimitives(type: .triangle, indexCount: obj.mesh.indexCount,
                    indexType: .uint16, indexBuffer: ib, indexBufferOffset: 0)
            } else {
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: obj.mesh.vertexCount)
            }
        }
    }

    private func accumulateWorldBounds(
        for obj: DrawObject,
        min outMin: inout float3, max outMax: inout float3
    ) {
        let bmin = obj.mesh.boundsMin
        let bmax = obj.mesh.boundsMax
        for x in [bmin.x, bmax.x] {
            for y in [bmin.y, bmax.y] {
                for z in [bmin.z, bmax.z] {
                    let p = obj.transform * float4(x, y, z, 1)
                    let w = float3(p.x, p.y, p.z)
                    outMin = simd_min(outMin, w)
                    outMax = simd_max(outMax, w)
                }
            }
        }
    }

    private func expandLightSpaceBounds(
        point world: float3, with lv: float4x4,
        min outMin: inout float3, max outMax: inout float3
    ) {
        let p = lv * float4(world, 1)
        let v = float3(p.x, p.y, p.z)
        outMin = simd_min(outMin, v)
        outMax = simd_max(outMax, v)
    }

    private func computeLightViewProj(lightDir: float3) -> float4x4 {
        let L = normalize(lightDir)

        var worldMin = float3(repeating: Float.greatestFiniteMagnitude)
        var worldMax = float3(repeating: -Float.greatestFiniteMagnitude)
        for obj in scene.objects {
            accumulateWorldBounds(for: obj, min: &worldMin, max: &worldMax)
        }
        if worldMin.x > worldMax.x {
            worldMin = float3(-0.8, -0.01, -0.8)
            worldMax = float3(0.8, 0.55, 0.8)
        }

        let center = (worldMin + worldMax) * 0.5
        let extent = worldMax - worldMin
        let lightDist = max(extent.x, max(extent.y, extent.z)) * 2.0 + 2.0

        var up = float3(0, 1, 0)
        if abs(dot(L, up)) > 0.92 { up = float3(0, 0, 1) }
        // L 是“表面指向光源”的方向，所以 Shadow Camera 必须位于 +L。
        // 原先使用 -L 会把相机放到地面下方，导致地面永远比遮挡物更靠近光源。
        let lightEye = center + L * lightDist
        let lv = Math.lookAt(eye: lightEye, center: center, up: up)

        var minLS = float3(repeating: Float.greatestFiniteMagnitude)
        var maxLS = float3(repeating: -Float.greatestFiniteMagnitude)

        for obj in scene.objects {
            let bmin = obj.mesh.boundsMin
            let bmax = obj.mesh.boundsMax
            for x in [bmin.x, bmax.x] {
                for y in [bmin.y, bmax.y] {
                    for z in [bmin.z, bmax.z] {
                        let wp = obj.transform * float4(x, y, z, 1)
                        expandLightSpaceBounds(point: float3(wp.x, wp.y, wp.z), with: lv,
                                               min: &minLS, max: &maxLS)
                    }
                }
            }
        }
        let margin: Float = 0.08
        let centerLS = (minLS + maxLS) * 0.5
        var halfX = (maxLS.x - minLS.x) * 0.5 + margin
        var halfY = (maxLS.y - minLS.y) * 0.5 + margin
        let half = max(halfX, halfY)
        halfX = half
        halfY = half

        let zNear = max(0.05, -maxLS.z - margin)
        let zFar = max(zNear + 1.0, -minLS.z + margin)
        let lp = Math.orthographic(
            left: centerLS.x - halfX, right: centerLS.x + halfX,
            bottom: centerLS.y - halfY, top: centerLS.y + halfY,
            near: zNear, far: zFar
        )
        return lp * lv
    }

    private func updateUniforms() {
        let aspect = renderSize.x / renderSize.y
        let view = camera.viewMatrix()

        let haltonIdx = frameIndex % 32
        let jx = Math.halton(index: haltonIdx + 1, base: 2) - 0.5
        let jy = Math.halton(index: haltonIdx + 1, base: 3) - 0.5
        jitterPixels = float2(jx, jy)

        let projNoJitter = camera.projMatrix(aspect: aspect)
        var projJittered = projNoJitter
        projJittered.columns.2.x += jx * 2.0 / renderSize.x
        projJittered.columns.2.y += jy * 2.0 / renderSize.y

        let vpJittered = projJittered * view
        let vpNoJitter = projNoJitter * view
        let prevVPNoJitter = frameIndex == 0 ? vpNoJitter : prevViewProjNoJitter

        let lightDir = normalize(float3(0.5, 1.0, 0.3))
        lightViewProj = computeLightViewProj(lightDir: lightDir)

        var frame = FrameUniforms(
            viewMatrix: view,
            projMatrix: projJittered,
            viewProjMatrix: vpJittered,
            viewProjNoJitter: vpNoJitter,
            invViewProjNoJitter: vpNoJitter.inverse,
            invViewProjMatrix: vpJittered.inverse,
            prevViewProjNoJitter: prevVPNoJitter,
            lightViewProjMatrix: lightViewProj,
            cameraPos: camera.position, time: time,
            screenSize: renderSize, displaySize: displaySize,
            nearPlane: camera.near, farPlane: camera.far,
            shadowBias: 0.0018,
            lightDir: float4(lightDir, 0),
            enableGTAO: enableGTAO ? 1 : 0,
            enableSSR: enableSSR ? 1 : 0,
            enableRayTracing: enableRayTracing ? 1 : 0,
            enableShadows: enableShadows ? 1 : 0,
            taaReset: needsTemporalReset ? 1 : 0,
            debugShadowMode: debugShadowMode,
            enableSSGI: enableSSGI ? 1 : 0
        )
        frameBuffer.contents().copyMemory(from: &frame, byteCount: MemoryLayout<FrameUniforms>.stride)
        prevViewProjNoJitter = vpNoJitter
        frameIndex += 1
    }

    private func runCompute(_ cmdBuf: MTLCommandBuffer, pipeline: MTLComputePipelineState,
                            outTex: MTLTexture, textures: [(MTLTexture, Int)]) {
        guard let enc = cmdBuf.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(frameBuffer, offset: 0, index: 0)
        for (tex, idx) in textures { enc.setTexture(tex, index: idx) }
        enc.setTexture(outTex, index: textures.count)
        let w = pipeline.threadExecutionWidth
        let h = pipeline.maxTotalThreadsPerThreadgroup / w
        let tg = MTLSize(width: w, height: h, depth: 1)
        let tgCount = MTLSize(
            width: (Int(renderSize.x) + w - 1) / w,
            height: (Int(renderSize.y) + h - 1) / h, depth: 1)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tg)
        enc.endEncoding()
    }

    private func runRTAOCompute(_ cmdBuf: MTLCommandBuffer, pipeline: MTLComputePipelineState,
                                outTex: MTLTexture, accel: MTLAccelerationStructure) {
        guard let enc = cmdBuf.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(frameBuffer, offset: 0, index: 0)
        enc.setAccelerationStructure(accel, bufferIndex: 1)
        enc.setTexture(depthTexture, index: 0)
        enc.setTexture(gNormalRoughness, index: 1)
        enc.setTexture(outTex, index: 2)
        let w = pipeline.threadExecutionWidth
        let h = pipeline.maxTotalThreadsPerThreadgroup / w
        let tg = MTLSize(width: w, height: h, depth: 1)
        let tgCount = MTLSize(
            width: (Int(renderSize.x) + w - 1) / w,
            height: (Int(renderSize.y) + h - 1) / h, depth: 1)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tg)
        enc.endEncoding()
    }

    private func runRTCompute(_ cmdBuf: MTLCommandBuffer, pipeline: MTLComputePipelineState,
                              outTex: MTLTexture, accel: MTLAccelerationStructure) {
        guard let enc = cmdBuf.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(frameBuffer, offset: 0, index: 0)
        enc.setAccelerationStructure(accel, bufferIndex: 1)
        enc.setTexture(depthTexture, index: 0)
        enc.setTexture(gNormalRoughness, index: 1)
        enc.setTexture(gAlbedoMetallic, index: 2)
        enc.setTexture(outTex, index: 3)
        let w = pipeline.threadExecutionWidth
        let h = pipeline.maxTotalThreadsPerThreadgroup / w
        let tg = MTLSize(width: w, height: h, depth: 1)
        let tgCount = MTLSize(
            width: (Int(renderSize.x) + w - 1) / w,
            height: (Int(renderSize.y) + h - 1) / h, depth: 1)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tg)
        enc.endEncoding()
    }

    private func packShadowMap(_ cmdBuf: MTLCommandBuffer) {
        guard let enc = cmdBuf.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(packShadowPipeline)
        enc.setTexture(shadowMap, index: 0)
        enc.setTexture(shadowPacked, index: 1)
        let w = packShadowPipeline.threadExecutionWidth
        let h = packShadowPipeline.maxTotalThreadsPerThreadgroup / w
        let tg = MTLSize(width: w, height: h, depth: 1)
        let sw = shadowMap.width, sh = shadowMap.height
        let tgCount = MTLSize(width: (sw + w - 1) / w, height: (sh + h - 1) / h, depth: 1)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tg)
        enc.endEncoding()
    }

    func toggleShadowDebug() {
        debugShadowMode = (debugShadowMode + 1) % 5
        let labels = ["关", "全屏 ShadowMap", "右下角 PiP", "投影采样", "阴影因子"]
        print("Shadow Debug: \(labels[Int(debugShadowMode)])")
    }

    private func blit(_ cmdBuf: MTLCommandBuffer, from: MTLTexture, to: MTLTexture) {
        guard let enc = cmdBuf.makeBlitCommandEncoder() else { return }
        enc.copy(from: from, sourceSlice: 0, sourceLevel: 0,
                 sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                 sourceSize: MTLSize(width: from.width, height: from.height, depth: 1),
                 to: to, destinationSlice: 0, destinationLevel: 0,
                 destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        enc.endEncoding()
    }

    // MARK: - Input

    func resetTemporalHistory() {
        frameIndex = 0
        prevViewProjNoJitter = matrix_identity_float4x4
        needsTemporalReset = true
    }
    func toggleShadows() { enableShadows.toggle(); print("Shadows: \(enableShadows ? "ON" : "OFF")") }
    func toggleGTAO() { enableGTAO.toggle(); print("GTAO: \(enableGTAO ? "ON" : "OFF")") }
    func toggleSSGI() { enableSSGI.toggle(); print("SSGI: \(enableSSGI ? "ON" : "OFF")") }
    func toggleSSR() { enableSSR.toggle(); print("SSR: \(enableSSR ? "ON" : "OFF")") }
    func toggleRT() {
        guard supportsRayTracing else { print("Ray tracing not supported"); return }
        enableRayTracing.toggle()
        if enableRayTracing {
            if !rtAccelBuilt { setupRayTracing() }
            scene.forceRTRefit()
        }
        print("Ray Tracing: \(enableRayTracing ? "ON" : "OFF")")
    }
}
