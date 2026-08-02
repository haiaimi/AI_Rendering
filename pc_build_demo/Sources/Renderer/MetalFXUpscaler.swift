import Metal
import MetalFX
import simd

/// MetalFX Temporal Scaler — 仅用于 renderScale < 1 的超分路径
/// 100% 分辨率下请使用自定义 TAA（MetalFX 1:1 会在 M2 上触发 GPU command buffer 错误）
final class MetalFXUpscaler {
    private let device: MTLDevice
    private var scaler: (any MTLFXTemporalScaler)?
    private(set) var supportsMetalFX = false
    private(set) var renderScale: Float = 1.0

    /// MetalFX 超分（输入分辨率严格小于输出）
    var shouldUpscale: Bool { supportsMetalFX && scaler != nil && renderScale < 0.999 }

    var inputWidth: Int = 0
    var inputHeight: Int = 0
    var outputWidth: Int = 0
    var outputHeight: Int = 0

    init(device: MTLDevice) {
        self.device = device
        supportsMetalFX = MTLFXTemporalScalerDescriptor.supportsDevice(device)
        if supportsMetalFX {
            print("MetalFX 可用（<100% 时超分；100% 时用内置 TAA）")
        } else {
            print("MetalFX 不可用，100% 时使用内置 TAA")
        }
    }

    func resize(outputW: Int, outputH: Int) {
        outputWidth = max(outputW, 1)
        outputHeight = max(outputH, 1)
        inputWidth = max(Int(Float(outputWidth) * renderScale), 1)
        inputHeight = max(Int(Float(outputHeight) * renderScale), 1)
        scaler = nil

        if renderScale >= 1.0 {
            inputWidth = outputWidth
            inputHeight = outputHeight
            print("渲染分辨率: \(inputWidth)x\(inputHeight) (100%，内置 TAA)")
            return
        }

        guard supportsMetalFX, inputWidth < outputWidth, inputHeight < outputHeight else {
            inputWidth = outputWidth
            inputHeight = outputHeight
            print("渲染分辨率: \(inputWidth)x\(inputHeight) (100%，内置 TAA)")
            return
        }

        print("渲染分辨率: \(inputWidth)x\(inputHeight) → 显示 \(outputWidth)x\(outputHeight) (\(Int(renderScale * 100))%，MetalFX)")

        let desc = MTLFXTemporalScalerDescriptor()
        desc.inputWidth = inputWidth
        desc.inputHeight = inputHeight
        desc.outputWidth = outputWidth
        desc.outputHeight = outputHeight
        desc.colorTextureFormat = .rgba16Float
        desc.depthTextureFormat = .depth32Float
        desc.motionTextureFormat = .rg16Float
        desc.outputTextureFormat = .rgba16Float
        desc.isAutoExposureEnabled = false

        guard let s = desc.makeTemporalScaler(device: device) else {
            print("MetalFX Temporal Scaler 创建失败，回退内置 TAA")
            supportsMetalFX = false
            inputWidth = outputWidth
            inputHeight = outputHeight
            return
        }
        scaler = s
        // WWDC22: motion 为 UV 空间位移时，scale = 渲染分辨率
        s.motionVectorScaleX = Float(inputWidth)
        s.motionVectorScaleY = Float(inputHeight)
        s.isDepthReversed = false
    }

    func encode(
        commandBuffer: MTLCommandBuffer,
        color: MTLTexture,
        depth: MTLTexture,
        motion: MTLTexture,
        output: MTLTexture,
        jitter: float2,
        reset: Bool
    ) {
        guard let scaler, shouldUpscale else { return }
        scaler.inputContentWidth = inputWidth
        scaler.inputContentHeight = inputHeight
        scaler.colorTexture = color
        scaler.depthTexture = depth
        scaler.motionTexture = motion
        scaler.outputTexture = output
        scaler.jitterOffsetX = -jitter.x
        scaler.jitterOffsetY = -jitter.y
        scaler.reset = reset
        scaler.encode(commandBuffer: commandBuffer)
    }
}
