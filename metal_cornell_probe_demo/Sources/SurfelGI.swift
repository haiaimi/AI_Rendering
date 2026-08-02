import Metal
import MetalKit
import simd

struct SurfelFrameUniforms {
    // width, height, GBuffer tile size, maximum surfel count.
    var viewportTileMax: SIMD4<UInt32>
    // xyz grid dimensions, w maximum surfels referenced per cell.
    var gridDimsCapacity: SIMD4<UInt32>
    // xyz grid minimum, w cell side length.
    var gridMinCellSize: SIMD4<Float>
    // x minimum radius, y maximum radius, z rays/surfel, w frame index.
    var radiusRaysFrame: SIMD4<Float>
}

enum SurfelDebugMode: UInt32 {
    case rawIrradiance = 0
    case filteredIrradiance = 1
    case worldCellID = 2
}

/// GPU implementation of the main GIBS data flow used by EA/DICE:
/// GBuffer surfelization -> world-cell insertion -> scene tracing ->
/// irradiance sharing -> GBuffer light application.
final class SurfelGI {
    static let maximumSurfels = 8192
    static let surfelStride = 64
    static let tileSize = 16
    static let gridDimensions = SIMD3<UInt32>(16, 16, 16)
    static let surfelsPerCell = 64
    static let raysPerSurfel = 8
    static let stochasticSpawnFrames: UInt32 = 16

    private let device: MTLDevice
    private let gbufferPipeline: MTLRenderPipelineState
    private let coveragePipeline: MTLComputePipelineState
    private let spawnPipeline: MTLComputePipelineState
    private let tracePipeline: MTLComputePipelineState
    private let filterPipeline: MTLComputePipelineState
    private let debugPipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState

    private(set) var surfelBuffer: MTLBuffer
    private(set) var filteredSurfelBuffer: MTLBuffer
    private(set) var surfelCounter: MTLBuffer
    private(set) var cellCounts: MTLBuffer
    private(set) var cellIndices: MTLBuffer
    private(set) var uniformBuffer: MTLBuffer

    private var gbufferPosition: MTLTexture?
    private var gbufferNormal: MTLTexture?
    private var gbufferAlbedo: MTLTexture?
    private var coverageTexture: MTLTexture?
    private var gbufferDepth: MTLTexture?
    private(set) var visibleSurfelCount = 0

    var memoryBytes: Int {
        surfelBuffer.length + filteredSurfelBuffer.length + surfelCounter.length +
        cellCounts.length + cellIndices.length + uniformBuffer.length
    }

    init(device: MTLDevice, library: MTLLibrary,
         colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat) {
        self.device = device
        guard let gbufferVertex = library.makeFunction(name: "cornellVertex"),
              let gbufferFragment = library.makeFunction(name: "surfelGBufferFragment"),
              let coverageFunction = library.makeFunction(name: "buildSurfelCoverage"),
              let spawnFunction = library.makeFunction(name: "spawnSurfelsFromGBuffer"),
              let traceFunction = library.makeFunction(name: "traceSurfelIrradiance"),
              let filterFunction = library.makeFunction(name: "filterSurfelIrradiance"),
              let debugVertex = library.makeFunction(name: "surfelDebugVertex"),
              let debugFragment = library.makeFunction(name: "surfelDebugFragment") else {
            fatalError("Surfel GI Metal functions are unavailable")
        }

        let gbufferDescriptor = MTLRenderPipelineDescriptor()
        gbufferDescriptor.label = "Surfel GBuffer"
        gbufferDescriptor.vertexFunction = gbufferVertex
        gbufferDescriptor.fragmentFunction = gbufferFragment
        for index in 0..<3 {
            gbufferDescriptor.colorAttachments[index].pixelFormat = .rgba16Float
        }
        gbufferDescriptor.depthAttachmentPixelFormat = .depth32Float
        do { gbufferPipeline = try device.makeRenderPipelineState(descriptor: gbufferDescriptor) }
        catch { fatalError("Surfel GBuffer pipeline: \(error)") }

        do {
            coveragePipeline = try device.makeComputePipelineState(function: coverageFunction)
            spawnPipeline = try device.makeComputePipelineState(function: spawnFunction)
            tracePipeline = try device.makeComputePipelineState(function: traceFunction)
            filterPipeline = try device.makeComputePipelineState(function: filterFunction)
        } catch { fatalError("Surfel compute pipeline: \(error)") }

        let debugDescriptor = MTLRenderPipelineDescriptor()
        debugDescriptor.label = "Surfel irradiance debug spheres"
        debugDescriptor.vertexFunction = debugVertex
        debugDescriptor.fragmentFunction = debugFragment
        debugDescriptor.colorAttachments[0].pixelFormat = colorFormat
        debugDescriptor.depthAttachmentPixelFormat = depthFormat
        do { debugPipeline = try device.makeRenderPipelineState(descriptor: debugDescriptor) }
        catch { fatalError("Surfel debug pipeline: \(error)") }

        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depthDescriptor),
              let surfels = device.makeBuffer(
                length: Self.maximumSurfels * Self.surfelStride,
                options: .storageModePrivate),
              let filtered = device.makeBuffer(
                length: Self.maximumSurfels * Self.surfelStride,
                options: .storageModePrivate),
              let counter = device.makeBuffer(length: MemoryLayout<UInt32>.stride,
                                              options: .storageModeShared),
              let counts = device.makeBuffer(
                length: Int(Self.gridDimensions.x * Self.gridDimensions.y *
                            Self.gridDimensions.z) * MemoryLayout<UInt32>.stride,
                options: .storageModePrivate),
              let indices = device.makeBuffer(
                length: Int(Self.gridDimensions.x * Self.gridDimensions.y *
                            Self.gridDimensions.z) * Self.surfelsPerCell *
                        MemoryLayout<UInt32>.stride,
                options: .storageModePrivate),
              let uniforms = device.makeBuffer(
                length: MemoryLayout<SurfelFrameUniforms>.stride,
                options: .storageModeShared) else {
            fatalError("Unable to allocate Surfel GI resources")
        }
        self.depthState = depthState
        surfelBuffer = surfels
        filteredSurfelBuffer = filtered
        surfelCounter = counter
        cellCounts = counts
        cellIndices = indices
        uniformBuffer = uniforms
        surfelBuffer.label = "GIBS surfel cache"
        filteredSurfelBuffer.label = "GIBS spatially filtered surfels"
        surfelCounter.label = "GIBS live surfel counter"
        cellCounts.label = "GIBS cell counts"
        cellIndices.label = "GIBS cell surfel references"
        uniformBuffer.label = "GIBS frame uniforms"
        counter.contents().storeBytes(of: UInt32(0), as: UInt32.self)
    }

    func resize(to size: CGSize) {
        let width = max(Int(size.width), 1)
        let height = max(Int(size.height), 1)
        func colorTexture(_ label: String) -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba16Float, width: width, height: height,
                mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = [.renderTarget, .shaderRead]
            guard let texture = device.makeTexture(descriptor: descriptor) else {
                fatalError("Unable to allocate \(label)")
            }
            texture.label = label
            return texture
        }
        gbufferPosition = colorTexture("Surfel GBuffer world position")
        gbufferNormal = colorTexture("Surfel GBuffer normal")
        gbufferAlbedo = colorTexture("Surfel GBuffer albedo")
        let coverageDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: width, height: height,
            mipmapped: false)
        coverageDescriptor.storageMode = .private
        coverageDescriptor.usage = [.shaderRead, .shaderWrite]
        coverageTexture = device.makeTexture(descriptor: coverageDescriptor)
        coverageTexture?.label = "GIBS screen-space surfel coverage"
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: width, height: height,
            mipmapped: false)
        depthDescriptor.storageMode = .private
        depthDescriptor.usage = [.renderTarget]
        gbufferDepth = device.makeTexture(descriptor: depthDescriptor)
        gbufferDepth?.label = "Surfel GBuffer depth"
    }

    func encode(commandBuffer: MTLCommandBuffer, rebuild: Bool, spawn: Bool,
                drawableSize: CGSize, frameIndex: UInt32,
                vertexBuffer: MTLBuffer, vertexCount: Int,
                frameUniformBuffer: MTLBuffer,
                triangleBuffer: MTLBuffer,
                pathUniformBuffer: MTLBuffer) {
        let width = max(Int(drawableSize.width), 1)
        let height = max(Int(drawableSize.height), 1)
        // The grid covers the probe volume and is fixed for this static demo.
        var uniforms = SurfelFrameUniforms(
            viewportTileMax: SIMD4<UInt32>(
                UInt32(width), UInt32(height), UInt32(Self.tileSize),
                UInt32(Self.maximumSurfels)),
            gridDimsCapacity: SIMD4<UInt32>(
                Self.gridDimensions.x, Self.gridDimensions.y,
                Self.gridDimensions.z, UInt32(Self.surfelsPerCell)),
            gridMinCellSize: SIMD4<Float>(-1.28, -0.28, -1.28, 0.16),
            radiusRaysFrame: SIMD4<Float>(
                0.045, 0.15, Float(Self.raysPerSurfel), Float(frameIndex)))
        memcpy(uniformBuffer.contents(), &uniforms,
               MemoryLayout<SurfelFrameUniforms>.stride)

        if rebuild {
            encodeGBuffer(commandBuffer: commandBuffer,
                          vertexBuffer: vertexBuffer, vertexCount: vertexCount,
                          frameUniformBuffer: frameUniformBuffer)
            guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
            blit.label = "Reset GIBS cache and grid"
            blit.fill(buffer: surfelCounter, range: 0..<surfelCounter.length, value: 0)
            blit.fill(buffer: surfelBuffer, range: 0..<surfelBuffer.length, value: 0)
            blit.fill(buffer: filteredSurfelBuffer,
                      range: 0..<filteredSurfelBuffer.length, value: 0)
            blit.fill(buffer: cellCounts, range: 0..<cellCounts.length, value: 0)
            blit.fill(buffer: cellIndices, range: 0..<cellIndices.length, value: 0xFF)
            blit.endEncoding()
        }
        if spawn {
            encodeCoverage(commandBuffer: commandBuffer)
            encodeSpawn(commandBuffer: commandBuffer)
        }

        encodeTrace(commandBuffer: commandBuffer,
                    triangleBuffer: triangleBuffer,
                    pathUniformBuffer: pathUniformBuffer)
        encodeFilter(commandBuffer: commandBuffer,
                     source: surfelBuffer, destination: filteredSurfelBuffer,
                     label: "GIBS raw to filtered irradiance sharing")
        commandBuffer.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            let raw = self.surfelCounter.contents().load(as: UInt32.self)
            self.visibleSurfelCount = min(Int(raw), Self.maximumSurfels)
        }
    }

    func bindForLighting(_ encoder: MTLRenderCommandEncoder) {
        encoder.setFragmentBuffer(filteredSurfelBuffer, offset: 0, index: 3)
        encoder.setFragmentBuffer(surfelCounter, offset: 0, index: 4)
        encoder.setFragmentBuffer(cellCounts, offset: 0, index: 5)
        encoder.setFragmentBuffer(cellIndices, offset: 0, index: 6)
        encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 7)
    }

    func encodeDebug(_ encoder: MTLRenderCommandEncoder,
                     sphereVertexBuffer: MTLBuffer, sphereVertexCount: Int,
                     frameUniformBuffer: MTLBuffer,
                     mode: SurfelDebugMode) {
        guard visibleSurfelCount > 0 else { return }
        encoder.setRenderPipelineState(debugPipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setVertexBuffer(sphereVertexBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(
            mode == .filteredIrradiance ? filteredSurfelBuffer : surfelBuffer,
            offset: 0, index: 1)
        var rawMode = mode.rawValue
        encoder.setVertexBytes(&rawMode, length: MemoryLayout<UInt32>.stride,
                               index: 2)
        encoder.setVertexBuffer(frameUniformBuffer, offset: 0, index: 3)
        encoder.setVertexBuffer(uniformBuffer, offset: 0, index: 4)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0,
                               vertexCount: sphereVertexCount,
                               instanceCount: visibleSurfelCount)
    }

    private func encodeGBuffer(commandBuffer: MTLCommandBuffer,
                               vertexBuffer: MTLBuffer, vertexCount: Int,
                               frameUniformBuffer: MTLBuffer) {
        guard let position = gbufferPosition, let normal = gbufferNormal,
              let albedo = gbufferAlbedo, let depth = gbufferDepth else { return }
        let pass = MTLRenderPassDescriptor()
        for (index, texture) in [position, normal, albedo].enumerated() {
            pass.colorAttachments[index].texture = texture
            pass.colorAttachments[index].loadAction = .clear
            pass.colorAttachments[index].storeAction = .store
            pass.colorAttachments[index].clearColor = MTLClearColorMake(0, 0, 0, 0)
        }
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 1
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            return
        }
        encoder.label = "GIBS GBuffer surfel source"
        encoder.setRenderPipelineState(gbufferPipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setCullMode(.none)
        encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(frameUniformBuffer, offset: 0, index: 1)
        encoder.setFragmentBuffer(frameUniformBuffer, offset: 0, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0,
                               vertexCount: vertexCount)
        encoder.endEncoding()
    }

    private func encodeSpawn(commandBuffer: MTLCommandBuffer) {
        guard let position = gbufferPosition, let normal = gbufferNormal,
              let albedo = gbufferAlbedo, let coverage = coverageTexture,
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "GIBS 16x16 GBuffer tile spawn"
        encoder.setComputePipelineState(spawnPipeline)
        encoder.setTexture(position, index: 0)
        encoder.setTexture(normal, index: 1)
        encoder.setTexture(albedo, index: 2)
        encoder.setTexture(coverage, index: 3)
        encoder.setBuffer(surfelCounter, offset: 0, index: 0)
        encoder.setBuffer(surfelBuffer, offset: 0, index: 1)
        encoder.setBuffer(cellCounts, offset: 0, index: 2)
        encoder.setBuffer(cellIndices, offset: 0, index: 3)
        encoder.setBuffer(uniformBuffer, offset: 0, index: 4)
        let width = (gbufferPosition!.width + Self.tileSize - 1) / Self.tileSize
        let height = (gbufferPosition!.height + Self.tileSize - 1) / Self.tileSize
        dispatch(encoder, pipeline: spawnPipeline,
                 threads: MTLSize(width: width, height: height, depth: 1))
        encoder.endEncoding()
    }

    private func encodeCoverage(commandBuffer: MTLCommandBuffer) {
        guard let position = gbufferPosition, let normal = gbufferNormal,
              let coverage = coverageTexture,
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "GIBS screen-space surfel coverage"
        encoder.setComputePipelineState(coveragePipeline)
        encoder.setTexture(position, index: 0)
        encoder.setTexture(normal, index: 1)
        encoder.setTexture(coverage, index: 2)
        encoder.setBuffer(surfelBuffer, offset: 0, index: 0)
        encoder.setBuffer(surfelCounter, offset: 0, index: 1)
        encoder.setBuffer(cellCounts, offset: 0, index: 2)
        encoder.setBuffer(cellIndices, offset: 0, index: 3)
        encoder.setBuffer(uniformBuffer, offset: 0, index: 4)
        dispatch(encoder, pipeline: coveragePipeline,
                 threads: MTLSize(width: coverage.width,
                                  height: coverage.height, depth: 1))
        encoder.endEncoding()
    }

    private func encodeTrace(commandBuffer: MTLCommandBuffer,
                             triangleBuffer: MTLBuffer,
                             pathUniformBuffer: MTLBuffer) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "GIBS surfel scene trace"
        encoder.setComputePipelineState(tracePipeline)
        encoder.setBuffer(surfelBuffer, offset: 0, index: 0)
        encoder.setBuffer(filteredSurfelBuffer, offset: 0, index: 1)
        encoder.setBuffer(surfelCounter, offset: 0, index: 2)
        encoder.setBuffer(cellCounts, offset: 0, index: 3)
        encoder.setBuffer(cellIndices, offset: 0, index: 4)
        encoder.setBuffer(triangleBuffer, offset: 0, index: 5)
        encoder.setBuffer(pathUniformBuffer, offset: 0, index: 6)
        encoder.setBuffer(uniformBuffer, offset: 0, index: 7)
        dispatch(encoder, pipeline: tracePipeline,
                 threads: MTLSize(width: Self.maximumSurfels, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func encodeFilter(commandBuffer: MTLCommandBuffer,
                              source: MTLBuffer, destination: MTLBuffer,
                              label: String) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = label
        encoder.setComputePipelineState(filterPipeline)
        encoder.setBuffer(source, offset: 0, index: 0)
        encoder.setBuffer(destination, offset: 0, index: 1)
        encoder.setBuffer(surfelCounter, offset: 0, index: 2)
        encoder.setBuffer(cellCounts, offset: 0, index: 3)
        encoder.setBuffer(cellIndices, offset: 0, index: 4)
        encoder.setBuffer(uniformBuffer, offset: 0, index: 5)
        dispatch(encoder, pipeline: filterPipeline,
                 threads: MTLSize(width: Self.maximumSurfels, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder,
                          pipeline: MTLComputePipelineState, threads: MTLSize) {
        let width = pipeline.threadExecutionWidth
        let height = max(1, pipeline.maxTotalThreadsPerThreadgroup / width)
        encoder.dispatchThreads(threads, threadsPerThreadgroup:
            MTLSize(width: width, height: height, depth: 1))
    }
}
