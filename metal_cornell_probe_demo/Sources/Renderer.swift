import AppKit
import Metal
import MetalKit
import simd

enum ReconstructionMode: UInt32, CaseIterable {
    case naive = 0
    case analyticOffset = 1
    case mlpOffset = 2
    case ddgiVisibility = 3
    case surfelGI = 4

    var title: String {
        switch self {
        case .naive: return "1 Naive trilinear"
        case .analyticOffset: return "2 Analytic Offset"
        case .mlpOffset: return "3 MLP-decoded Offset"
        case .ddgiVisibility: return "D DDGI Chebyshev"
        case .surfelGI: return "S EA-style Surfel GI"
        }
    }
}

struct FrameUniforms {
    var viewProjection: simd_float4x4
    var cameraAndMode: SIMD4<Float>
    var probeMinExposure: SIMD4<Float>
    var cellSize: SIMD4<Float>
    var probeDimsAndSubN: SIMD4<UInt32>
    var cellDimsAndFlags: SIMD4<UInt32>
}

struct PathTraceUniforms {
    var inverseViewProjection: simd_float4x4
    var cameraPosition: SIMD4<Float>
    var lightRect: SIMD4<Float>
    var lightYAndEmissionR: SIMD4<Float>
    var outdoorDirectionAndCosRadius: SIMD4<Float>
    var outdoorIrradiance: SIMD4<Float>
    var resolutionSampleCount: SIMD4<UInt32>
}

final class CornellRenderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let trianglePipeline: MTLRenderPipelineState
    private let pointPipeline: MTLRenderPipelineState
    private let pathTracePipeline: MTLComputePipelineState
    private let pathTracePresentPipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let vertexBuffer: MTLBuffer
    private let probeSphereVertexBuffer: MTLBuffer
    private let markerBuffer: MTLBuffer
    private let pathTriangleBuffer: MTLBuffer
    private let uniformBuffer: MTLBuffer
    private let pathUniformBuffer: MTLBuffer
    private let vertexCount: Int
    private let probeSphereVertexCount: Int
    private let markerCount: Int
    private let pathTriangleCount: Int
    private let light: AreaLight
    private let outdoorLight: DirectionalLight
    private let grid: ProbeGrid
    private let shTextures: [MTLTexture]
    private let analyticOffsetTexture: MTLTexture
    private let mlpOffsetTexture: MTLTexture
    private let ddgiDepthTexture: MTLTexture
    private let surfelGI: SurfelGI
    private var depthTexture: MTLTexture?
    private var pathAccumulationTexture: MTLTexture?
    private var pathOutputTexture: MTLTexture?

    var groundTruthEnabled = false {
        didSet { if groundTruthEnabled { resetPathTracing() } }
    }
    var antiLeakEnabled = false
    var offsetSource: ReconstructionMode = .analyticOffset {
        didSet {
            if offsetSource == .surfelGI && oldValue != .surfelGI {
                surfelNeedsRebuild = true
                surfelFrameIndex = 0
            }
        }
    }
    var showProbes = false
    var showSurfels = false
    var surfelDebugMode: SurfelDebugMode = .rawIrradiance
    var probeDebugRadius: Float = 0.075
    var yaw: Float = 0 { didSet { cameraChanged() } }
    var pitch: Float = -0.03 { didSet { cameraChanged() } }
    var distance: Float = 4.2 { didSet { cameraChanged() } }
    private var surfelNeedsRebuild = true
    private var surfelFrameIndex: UInt32 = 0
    private(set) var pathTraceSampleCount: UInt32 = 0
    private(set) var mlpRMSE: Float
    private(set) var activeOffsetFraction: Float
    private(set) var offsetTextureBytes: Int
    private(set) var mlpParameterBytes: Int
    private(set) var ddgiDepthBytes: Int
    private(set) var gpuMilliseconds: Double = 0

    var surfelCount: Int { surfelGI.visibleSurfelCount }
    var surfelMemoryBytes: Int { surfelGI.memoryBytes }
    var surfelRaysPerFrame: Int { surfelCount * SurfelGI.raysPerSurfel }

    init(view: MTKView) {
        guard let device = view.device ?? MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else {
            fatalError("Metal is unavailable")
        }
        self.device = device
        self.commandQueue = commandQueue
        let probeGrid = ProbeGrid()
        self.grid = probeGrid
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.015, green: 0.018, blue: 0.025, alpha: 1)
        view.preferredFramesPerSecond = 60

        let scene = CornellScene.make(
            outdoorLightEnabled: CommandLine.arguments.contains("--outdoor-light"))
        light = scene.light
        outdoorLight = scene.outdoorLight
        let baker = ProbeBaker(scene: scene, grid: probeGrid)
        let baked = baker.bake()
        let mlp = BlockOffsetMLP()
        let decoded = mlp.trainAndDecode(dataset: baked.offsets)
        mlpRMSE = decoded.rmse
        activeOffsetFraction = baked.offsets.activeFraction
        offsetTextureBytes = baked.offsets.packedSnorm.count
        mlpParameterBytes = decoded.parameterCount * MemoryLayout<Float>.size
        ddgiDepthBytes = baked.ddgiDepth.gpuBytes

        vertexCount = scene.vertices.count
        let probeSphereVertices = ProbeSphereMesh.make()
        probeSphereVertexCount = probeSphereVertices.count
        markerCount = baked.debugInstances.count
        pathTriangleCount = scene.triangles.count
        vertexBuffer = CornellRenderer.makeBuffer(device: device, array: scene.vertices,
                                                   label: "Cornell vertices")
        probeSphereVertexBuffer = CornellRenderer.makeBuffer(
            device: device, array: probeSphereVertices, label: "Probe sphere mesh")
        markerBuffer = CornellRenderer.makeBuffer(
            device: device, array: baked.debugInstances,
            label: "Probe SH debug instances")
        pathTriangleBuffer = CornellRenderer.makeBuffer(
            device: device, array: scene.triangles, label: "Path tracing triangles")
        guard let uniforms = device.makeBuffer(length: MemoryLayout<FrameUniforms>.stride,
                                               options: .storageModeShared),
              let pathUniforms = device.makeBuffer(
                length: MemoryLayout<PathTraceUniforms>.stride,
                options: .storageModeShared) else {
            fatalError("Unable to allocate uniforms")
        }
        uniformBuffer = uniforms
        pathUniformBuffer = pathUniforms
        uniformBuffer.label = "Frame uniforms"
        pathUniformBuffer.label = "Path tracing uniforms"

        shTextures = (0..<4).map {
            CornellRenderer.makeSHTexture(device: device, grid: probeGrid,
                                          values: baked.coefficients[$0], index: $0)
        }
        analyticOffsetTexture = CornellRenderer.makeOffsetTexture(
            device: device, dimensions: baked.offsets.atlasDimensions,
            bytes: baked.offsets.packedSnorm, label: "Analytic offset atlas")
        mlpOffsetTexture = CornellRenderer.makeOffsetTexture(
            device: device, dimensions: baked.offsets.atlasDimensions,
            bytes: decoded.packedSnorm, label: "MLP decoded offset atlas")
        ddgiDepthTexture = CornellRenderer.makeDDGIDepthTexture(
            device: device, data: baked.ddgiDepth)

        let executable = URL(fileURLWithPath: CommandLine.arguments[0])
        let libraryURL = executable.deletingLastPathComponent()
            .appendingPathComponent("default.metallib")
        guard let library = try? device.makeLibrary(URL: libraryURL),
              let vertexFunction = library.makeFunction(name: "cornellVertex"),
              let fragmentFunction = library.makeFunction(name: "cornellFragment"),
              let pointVertex = library.makeFunction(name: "probeSphereVertex"),
              let pointFragment = library.makeFunction(name: "probeSphereFragment"),
              let pathKernel = library.makeFunction(name: "pathTraceKernel"),
              let presentVertex = library.makeFunction(name: "pathTracePresentVertex"),
              let presentFragment = library.makeFunction(name: "pathTracePresentFragment") else {
            fatalError("Unable to load Metal functions from \(libraryURL.path)")
        }
        surfelGI = SurfelGI(device: device, library: library,
                            colorFormat: view.colorPixelFormat,
                            depthFormat: view.depthStencilPixelFormat)

        let triangleDescriptor = MTLRenderPipelineDescriptor()
        triangleDescriptor.label = "Cornell probe lighting"
        triangleDescriptor.vertexFunction = vertexFunction
        triangleDescriptor.fragmentFunction = fragmentFunction
        triangleDescriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        triangleDescriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        do { trianglePipeline = try device.makeRenderPipelineState(descriptor: triangleDescriptor) }
        catch { fatalError("Triangle pipeline: \(error)") }

        let pointDescriptor = MTLRenderPipelineDescriptor()
        pointDescriptor.label = "Instanced Probe SH spheres"
        pointDescriptor.vertexFunction = pointVertex
        pointDescriptor.fragmentFunction = pointFragment
        pointDescriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        pointDescriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        do { pointPipeline = try device.makeRenderPipelineState(descriptor: pointDescriptor) }
        catch { fatalError("Point pipeline: \(error)") }

        do { pathTracePipeline = try device.makeComputePipelineState(function: pathKernel) }
        catch { fatalError("Path tracing compute pipeline: \(error)") }

        let presentDescriptor = MTLRenderPipelineDescriptor()
        presentDescriptor.label = "Path tracing present"
        presentDescriptor.vertexFunction = presentVertex
        presentDescriptor.fragmentFunction = presentFragment
        presentDescriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        presentDescriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        do {
            pathTracePresentPipeline = try device.makeRenderPipelineState(
                descriptor: presentDescriptor)
        } catch { fatalError("Path tracing present pipeline: \(error)") }

        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depthDescriptor) else {
            fatalError("Depth state creation failed")
        }
        self.depthState = depthState
        super.init()
        mtkView(view, drawableSizeWillChange: view.drawableSize)
    }

    var statusText: String {
        let renderName = groundTruthEnabled
            ? "Path Tracing GT (\(pathTraceSampleCount) spp)"
            : runtimeMode.title
        return String(format: "%@ | active %.1f%% | MLP RMSE %.4f | offset %.1f KiB -> MLP %.1f KiB | DDGI %.1f KiB | GIBS %d surfels | GPU %.2f ms",
               renderName, activeOffsetFraction * 100, mlpRMSE,
               Float(offsetTextureBytes) / 1024, Float(mlpParameterBytes) / 1024,
               Float(ddgiDepthBytes) / 1024, surfelCount, gpuMilliseconds)
    }

    var runtimeMode: ReconstructionMode {
        antiLeakEnabled ? offsetSource : .naive
    }

    func resetPathTracing() {
        pathTraceSampleCount = 0
    }

    private func cameraChanged() {
        resetPathTracing()
        surfelNeedsRebuild = true
        surfelFrameIndex = 0
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        guard size.width > 0, size.height > 0 else { return }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: Int(size.width), height: Int(size.height), mipmapped: false)
        descriptor.usage = [.renderTarget]
        descriptor.storageMode = .private
        depthTexture = device.makeTexture(descriptor: descriptor)
        depthTexture?.label = "Depth"

        let accumulationDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float,
            width: Int(size.width), height: Int(size.height), mipmapped: false)
        accumulationDescriptor.usage = [.shaderRead, .shaderWrite]
        accumulationDescriptor.storageMode = .private
        pathAccumulationTexture = device.makeTexture(descriptor: accumulationDescriptor)
        pathAccumulationTexture?.label = "Path tracing accumulation"

        let outputDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: Int(size.width), height: Int(size.height), mipmapped: false)
        outputDescriptor.usage = [.shaderRead, .shaderWrite]
        outputDescriptor.storageMode = .private
        pathOutputTexture = device.makeTexture(descriptor: outputDescriptor)
        pathOutputTexture?.label = "Path tracing display"
        surfelGI.resize(to: size)
        surfelNeedsRebuild = true
        surfelFrameIndex = 0
        resetPathTracing()
    }

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let descriptor = view.currentRenderPassDescriptor,
              let depthTexture,
              let commandBuffer = commandQueue.makeCommandBuffer()
        else { return }
        descriptor.depthAttachment.texture = depthTexture
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.storeAction = .dontCare
        descriptor.depthAttachment.clearDepth = 1

        updateUniforms(for: view.drawableSize)
        if groundTruthEnabled { encodePathTrace(commandBuffer: commandBuffer) }
        if !groundTruthEnabled && runtimeMode == .surfelGI {
            surfelGI.encode(
                commandBuffer: commandBuffer, rebuild: surfelNeedsRebuild,
                spawn: surfelFrameIndex < SurfelGI.stochasticSpawnFrames,
                drawableSize: view.drawableSize, frameIndex: surfelFrameIndex,
                vertexBuffer: vertexBuffer, vertexCount: vertexCount,
                frameUniformBuffer: uniformBuffer,
                triangleBuffer: pathTriangleBuffer,
                pathUniformBuffer: pathUniformBuffer)
            surfelNeedsRebuild = false
            surfelFrameIndex &+= 1
        }

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return
        }
        encoder.label = groundTruthEnabled ? "Path tracing present" : "Cornell forward pass"
        encoder.setDepthStencilState(depthState)
        encoder.setCullMode(.none)

        if groundTruthEnabled, let pathOutputTexture {
            encoder.setRenderPipelineState(pathTracePresentPipeline)
            encoder.setFragmentTexture(pathOutputTexture, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        } else {
            encoder.setRenderPipelineState(trianglePipeline)
            encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: 1)
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 1)
            for i in 0..<4 { encoder.setFragmentTexture(shTextures[i], index: i) }
            encoder.setFragmentTexture(analyticOffsetTexture, index: 4)
            encoder.setFragmentTexture(mlpOffsetTexture, index: 5)
            encoder.setFragmentTexture(ddgiDepthTexture, index: 6)
            surfelGI.bindForLighting(encoder)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0,
                                   vertexCount: vertexCount)
        }

        if showProbes {
            if groundTruthEnabled { encoder.setDepthStencilState(nil) }
            encoder.setRenderPipelineState(pointPipeline)
            encoder.setVertexBuffer(probeSphereVertexBuffer, offset: 0, index: 0)
            encoder.setVertexBuffer(markerBuffer, offset: 0, index: 1)
            encoder.setVertexBuffer(uniformBuffer, offset: 0, index: 2)
            encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 2)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0,
                                   vertexCount: probeSphereVertexCount,
                                   instanceCount: markerCount)
        }
        if showSurfels && !groundTruthEnabled && runtimeMode == .surfelGI {
            surfelGI.encodeDebug(
                encoder, sphereVertexBuffer: probeSphereVertexBuffer,
                sphereVertexCount: probeSphereVertexCount,
                frameUniformBuffer: uniformBuffer,
                mode: surfelDebugMode)
        }
        encoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.addCompletedHandler { [weak self] buffer in
            guard buffer.gpuEndTime > buffer.gpuStartTime else { return }
            let ms = (buffer.gpuEndTime - buffer.gpuStartTime) * 1000
            self?.gpuMilliseconds = ms
        }
        commandBuffer.commit()
    }

    private func encodePathTrace(commandBuffer: MTLCommandBuffer) {
        guard let accumulation = pathAccumulationTexture,
              let output = pathOutputTexture,
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "Progressive path tracing ground truth"
        encoder.setComputePipelineState(pathTracePipeline)
        encoder.setTexture(accumulation, index: 0)
        encoder.setTexture(output, index: 1)
        encoder.setBuffer(pathTriangleBuffer, offset: 0, index: 0)
        encoder.setBuffer(pathUniformBuffer, offset: 0, index: 1)
        let width = pathTracePipeline.threadExecutionWidth
        let height = max(1, pathTracePipeline.maxTotalThreadsPerThreadgroup / width)
        encoder.dispatchThreads(
            MTLSize(width: output.width, height: output.height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: height, depth: 1))
        encoder.endEncoding()
        pathTraceSampleCount &+= 1
    }

    private func updateUniforms(for drawableSize: CGSize) {
        let aspect = Float(drawableSize.width / max(drawableSize.height, 1))
        let camera = cameraPosition()
        let projection = perspective(fovY: 48 * .pi / 180, aspect: aspect,
                                     near: 0.05, far: 20)
        let view = lookAt(eye: camera, target: SIMD3<Float>(0, 0.95, -0.08),
                          up: SIMD3<Float>(0, 1, 0))
        let viewProjection = projection * view
        let dims = grid.dimensions
        let cells = grid.cellDimensions
        var uniforms = FrameUniforms(
            viewProjection: viewProjection,
            cameraAndMode: SIMD4<Float>(camera.x, camera.y, camera.z,
                                        Float(runtimeMode.rawValue)),
            probeMinExposure: SIMD4<Float>(grid.minimum.x, grid.minimum.y,
                                           grid.minimum.z, 0.95),
            cellSize: SIMD4<Float>(grid.spacing.x, grid.spacing.y, grid.spacing.z,
                                   probeDebugRadius),
            probeDimsAndSubN: SIMD4<UInt32>(UInt32(dims.x), UInt32(dims.y),
                                            UInt32(dims.z), UInt32(grid.subN)),
            cellDimsAndFlags: SIMD4<UInt32>(UInt32(cells.x), UInt32(cells.y),
                                             UInt32(cells.z), showProbes ? 1 : 0))
        memcpy(uniformBuffer.contents(), &uniforms, MemoryLayout<FrameUniforms>.stride)

        var pathUniforms = PathTraceUniforms(
            inverseViewProjection: simd_inverse(viewProjection),
            cameraPosition: SIMD4<Float>(camera.x, camera.y, camera.z, 1),
            lightRect: SIMD4<Float>(light.minimum.x, light.minimum.y,
                                    light.maximum.x, light.maximum.y),
            lightYAndEmissionR: SIMD4<Float>(light.y, light.emission.x,
                                             light.emission.y, light.emission.z),
            outdoorDirectionAndCosRadius: SIMD4<Float>(
                outdoorLight.direction.x, outdoorLight.direction.y,
                outdoorLight.direction.z, cos(outdoorLight.angularRadius)),
            outdoorIrradiance: SIMD4<Float>(outdoorLight.irradiance.x,
                                            outdoorLight.irradiance.y,
                                            outdoorLight.irradiance.z, 0),
            resolutionSampleCount: SIMD4<UInt32>(
                UInt32(max(Int(drawableSize.width), 1)),
                UInt32(max(Int(drawableSize.height), 1)),
                pathTraceSampleCount, UInt32(pathTriangleCount)))
        memcpy(pathUniformBuffer.contents(), &pathUniforms,
               MemoryLayout<PathTraceUniforms>.stride)
    }

    private func cameraPosition() -> SIMD3<Float> {
        let cp = cos(pitch)
        let target = SIMD3<Float>(0, 0.95, -0.08)
        return target + SIMD3<Float>(sin(yaw) * cp,
                                     sin(pitch),
                                     cos(yaw) * cp) * distance
    }

    private static func makeBuffer<T>(device: MTLDevice, array: [T],
                                      label: String) -> MTLBuffer {
        let length = array.count * MemoryLayout<T>.stride
        let buffer = array.withUnsafeBytes { raw -> MTLBuffer? in
            device.makeBuffer(bytes: raw.baseAddress!, length: length,
                              options: .storageModeShared)
        }
        guard let buffer else { fatalError("Buffer allocation failed: \(label)") }
        buffer.label = label
        return buffer
    }

    private static func makeSHTexture(device: MTLDevice, grid: ProbeGrid,
                                      values: [SIMD4<Float>], index: Int) -> MTLTexture {
        let d = grid.dimensions
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type3D
        descriptor.pixelFormat = .rgba16Float
        descriptor.width = Int(d.x); descriptor.height = Int(d.y); descriptor.depth = Int(d.z)
        descriptor.mipmapLevelCount = 1
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            fatalError("SH texture allocation failed")
        }
        texture.label = "Probe SH coefficient \(index)"
        var halfValues: [Float16] = []
        halfValues.reserveCapacity(values.count * 4)
        for v in values {
            halfValues.append(Float16(v.x)); halfValues.append(Float16(v.y))
            halfValues.append(Float16(v.z)); halfValues.append(0)
        }
        halfValues.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake3D(0, 0, 0, Int(d.x), Int(d.y), Int(d.z)),
                            mipmapLevel: 0, slice: 0, withBytes: raw.baseAddress!,
                            bytesPerRow: Int(d.x) * 8,
                            bytesPerImage: Int(d.x * d.y) * 8)
        }
        return texture
    }

    private static func makeOffsetTexture(device: MTLDevice,
                                          dimensions: SIMD3<Int32>,
                                          bytes: [Int8], label: String) -> MTLTexture {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type3D
        descriptor.pixelFormat = .rgba8Snorm
        descriptor.width = Int(dimensions.x)
        descriptor.height = Int(dimensions.y)
        descriptor.depth = Int(dimensions.z)
        descriptor.mipmapLevelCount = 1
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            fatalError("Offset texture allocation failed")
        }
        texture.label = label
        bytes.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake3D(0, 0, 0, Int(dimensions.x),
                                        Int(dimensions.y), Int(dimensions.z)),
                mipmapLevel: 0, slice: 0, withBytes: raw.baseAddress!,
                bytesPerRow: Int(dimensions.x) * 4,
                bytesPerImage: Int(dimensions.x * dimensions.y) * 4)
        }
        return texture
    }

    private static func makeDDGIDepthTexture(
        device: MTLDevice, data: DDGIDepthData
    ) -> MTLTexture {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .rg16Float
        descriptor.width = data.resolution
        descriptor.height = data.resolution
        descriptor.arrayLength = data.moments.count /
                                 (data.resolution * data.resolution)
        descriptor.mipmapLevelCount = 1
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            fatalError("DDGI depth-moment texture allocation failed")
        }
        texture.label = "DDGI octahedral depth moments"

        var packed: [Float16] = []
        packed.reserveCapacity(data.moments.count * 2)
        for moment in data.moments {
            packed.append(Float16(moment.x))
            packed.append(Float16(moment.y))
        }
        let bytesPerRow = data.resolution * 2 * MemoryLayout<Float16>.size
        let bytesPerImage = bytesPerRow * data.resolution
        packed.withUnsafeBytes { raw in
            guard let baseAddress = raw.baseAddress else { return }
            for slice in 0..<descriptor.arrayLength {
                texture.replace(
                    region: MTLRegionMake2D(0, 0, data.resolution, data.resolution),
                    mipmapLevel: 0, slice: slice,
                    withBytes: baseAddress.advanced(by: slice * bytesPerImage),
                    bytesPerRow: bytesPerRow, bytesPerImage: bytesPerImage)
            }
        }
        return texture
    }
}

private func perspective(fovY: Float, aspect: Float,
                         near: Float, far: Float) -> simd_float4x4 {
    let ys = 1 / tan(fovY * 0.5)
    let xs = ys / aspect
    let zs = far / (near - far)
    return simd_float4x4(columns: (
        SIMD4<Float>(xs, 0, 0, 0),
        SIMD4<Float>(0, ys, 0, 0),
        SIMD4<Float>(0, 0, zs, -1),
        SIMD4<Float>(0, 0, zs * near, 0)))
}

private func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>,
                    up: SIMD3<Float>) -> simd_float4x4 {
    let z = simd_normalize(eye - target)
    let x = simd_normalize(simd_cross(up, z))
    let y = simd_cross(z, x)
    return simd_float4x4(columns: (
        SIMD4<Float>(x.x, y.x, z.x, 0),
        SIMD4<Float>(x.y, y.y, z.y, 0),
        SIMD4<Float>(x.z, y.z, z.z, 0),
        SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)))
}
