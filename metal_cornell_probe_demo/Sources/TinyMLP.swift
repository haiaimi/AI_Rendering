import Foundation
import Dispatch
import simd

struct MLPDecodeResult {
    var packedSnorm: [Int8]
    var rmse: Float
    var parameterCount: Int
}

private struct BlockTrainingResult {
    var globalIndices: [Int]
    var decoded: MLPDecodeResult
}

private final class BlockTrainingStore {
    private let lock = NSLock()
    private var values: [BlockTrainingResult?]

    init(count: Int) {
        values = Array(repeating: nil, count: count)
    }

    func set(_ value: BlockTrainingResult, at index: Int) {
        lock.lock()
        values[index] = value
        lock.unlock()
    }

    func snapshot() -> [BlockTrainingResult?] {
        lock.lock()
        defer { lock.unlock() }
        return values
    }
}

final class BlockOffsetMLP {
    private let blocksPerAxis = 2
    private let probeBlockSize = 4

    func trainAndDecode(dataset: OffsetDataset,
                        stepsPerBlock: Int = 1800,
                        batchSize: Int = 192) -> MLPDecodeResult {
        let blockCount = blocksPerAxis * blocksPerAxis * blocksPerAxis
        var indicesByBlock = Array(repeating: [Int](), count: blockCount)
        for index in dataset.positions.indices {
            let p = dataset.positions[index]
            let bx = min(Int(p.x * Float(blocksPerAxis)), blocksPerAxis - 1)
            let by = min(Int(p.y * Float(blocksPerAxis)), blocksPerAxis - 1)
            let bz = min(Int(p.z * Float(blocksPerAxis)), blocksPerAxis - 1)
            let block = bx + blocksPerAxis * (by + blocksPerAxis * bz)
            indicesByBlock[block].append(index)
        }

        print("[BlockMLP] 8x8x8 probes -> 2x2x2 blocks, " +
              "\(probeBlockSize)x\(probeBlockSize)x\(probeBlockSize) probes/block")
        let store = BlockTrainingStore(count: blockCount)
        DispatchQueue.concurrentPerform(iterations: blockCount) { block in
            let bx = block % blocksPerAxis
            let by = (block / blocksPerAxis) % blocksPerAxis
            let bz = block / (blocksPerAxis * blocksPerAxis)
            let globalIndices = indicesByBlock[block]
            var localPositions: [SIMD3<Float>] = []
            var localTargets: [SIMD3<Float>] = []
            var localDiscontinuities: [Float] = []
            localPositions.reserveCapacity(globalIndices.count)
            localTargets.reserveCapacity(globalIndices.count)
            localDiscontinuities.reserveCapacity(globalIndices.count)
            let blockOrigin = SIMD3<Float>(Float(bx), Float(by), Float(bz))
            for globalIndex in globalIndices {
                // Each expert sees its own 4-probe block in [0,1]^3. The
                // split plane lies halfway between probe indices 3 and 4.
                localPositions.append(dataset.positions[globalIndex] * 2 - blockOrigin)
                localTargets.append(dataset.targets[globalIndex])
                localDiscontinuities.append(dataset.discontinuityScores[globalIndex])
            }
            let localDataset = OffsetDataset(
                positions: localPositions, targets: localTargets,
                discontinuityScores: localDiscontinuities,
                packedSnorm: [], atlasDimensions: SIMD3<Int32>(repeating: 0),
                activeFraction: 0)
            let network = TinyOffsetMLP(
                seed: 0xC0FFEE ^ (UInt64(block + 1) &* 0x9E3779B97F4A7C15))
            let decoded = network.trainAndDecode(
                dataset: localDataset, steps: stepsPerBlock,
                batchSize: batchSize, label: "block \(bx),\(by),\(bz)")
            store.set(BlockTrainingResult(globalIndices: globalIndices,
                                          decoded: decoded), at: block)
        }

        var packed = Array(repeating: Int8(0), count: dataset.targets.count * 4)
        var totalSquaredError: Float = 0
        var totalParameters = 0
        for result in store.snapshot().compactMap({ $0 }) {
            let componentCount = result.globalIndices.count * 3
            totalSquaredError += result.decoded.rmse * result.decoded.rmse *
                                 Float(componentCount)
            totalParameters += result.decoded.parameterCount
            for (localIndex, globalIndex) in result.globalIndices.enumerated() {
                let source = localIndex * 4
                let destination = globalIndex * 4
                packed[destination + 0] = result.decoded.packedSnorm[source + 0]
                packed[destination + 1] = result.decoded.packedSnorm[source + 1]
                packed[destination + 2] = result.decoded.packedSnorm[source + 2]
                packed[destination + 3] = 0
            }
        }
        let rmse = sqrt(totalSquaredError / Float(dataset.targets.count * 3))
        print(String(format:
            "[BlockMLP] combined RMSE %.6f, %d params, %.2f KiB",
            rmse, totalParameters,
            Float(totalParameters * MemoryLayout<Float>.size) / 1024))
        return MLPDecodeResult(packedSnorm: packed, rmse: rmse,
                               parameterCount: totalParameters)
    }
}

private struct MLPCache {
    var input: [Float]
    var hidden1: [Float]
    var hidden2: [Float]
    var output: SIMD3<Float>
}

final class TinyOffsetMLP {
    private let inputSize = 21
    private let hiddenSize = 24
    private let outputSize = 3

    private var w1: [Float]
    private var b1: [Float]
    private var w2: [Float]
    private var b2: [Float]
    private var w3: [Float]
    private var b3: [Float]

    private var mw1: [Float]; private var vw1: [Float]
    private var mb1: [Float]; private var vb1: [Float]
    private var mw2: [Float]; private var vw2: [Float]
    private var mb2: [Float]; private var vb2: [Float]
    private var mw3: [Float]; private var vw3: [Float]
    private var mb3: [Float]; private var vb3: [Float]

    var parameterCount: Int {
        w1.count + b1.count + w2.count + b2.count + w3.count + b3.count
    }

    init(seed: UInt64 = 0xC0FFEE) {
        var rng = MLPSeedRNG(state: seed)
        func initialized(_ count: Int, fanIn: Int, fanOut: Int) -> [Float] {
            let limit = sqrt(6 / Float(fanIn + fanOut))
            return (0..<count).map { _ in (rng.nextFloat() * 2 - 1) * limit }
        }
        w1 = initialized(inputSize * hiddenSize, fanIn: inputSize, fanOut: hiddenSize)
        b1 = Array(repeating: 0, count: hiddenSize)
        w2 = initialized(hiddenSize * hiddenSize, fanIn: hiddenSize, fanOut: hiddenSize)
        b2 = Array(repeating: 0, count: hiddenSize)
        w3 = initialized(hiddenSize * outputSize, fanIn: hiddenSize, fanOut: outputSize)
        b3 = Array(repeating: 0, count: outputSize)

        mw1 = Array(repeating: 0, count: w1.count); vw1 = mw1
        mb1 = Array(repeating: 0, count: b1.count); vb1 = mb1
        mw2 = Array(repeating: 0, count: w2.count); vw2 = mw2
        mb2 = Array(repeating: 0, count: b2.count); vb2 = mb2
        mw3 = Array(repeating: 0, count: w3.count); vw3 = mw3
        mb3 = Array(repeating: 0, count: b3.count); vb3 = mb3
    }

    func trainAndDecode(dataset: OffsetDataset,
                        steps: Int = 2200,
                        batchSize: Int = 256,
                        label: String = "global") -> MLPDecodeResult {
        let active = dataset.targets.indices.filter {
            simd_length_squared(dataset.targets[$0]) > 1e-5
        }
        let inactive = dataset.targets.indices.filter {
            simd_length_squared(dataset.targets[$0]) <= 1e-5
        }
        let allSamples = Array(dataset.targets.indices)
        let hardSampleCount = min(dataset.targets.count,
                                  max(96, dataset.targets.count / 8))
        var hardSamples = dataset.targets.indices.sorted {
            dataset.discontinuityScores[$0] > dataset.discontinuityScores[$1]
        }
        hardSamples = Array(hardSamples.prefix(hardSampleCount))
        let initialEdgeCount = hardSamples.filter {
            dataset.discontinuityScores[$0] > 0.10
        }.count
        print("[MLP \(label)] Fourier \(inputSize) -> \(hiddenSize) -> " +
              "\(hiddenSize) -> \(outputSize), \(parameterCount) params, " +
              "\(active.count) active / \(dataset.targets.count) texels, " +
              "\(initialEdgeCount) edge-priority")
        var rng = MLPSeedRNG(state: 0x123456789ABCDEF)

        func refreshHardSamples() -> [Int] {
            var ranked: [(index: Int, score: Float)] = []
            ranked.reserveCapacity(dataset.targets.count)
            for index in dataset.targets.indices {
                let residual = forward(dataset.positions[index]).output -
                               dataset.targets[index]
                let edgeBoost = 1 + min(dataset.discontinuityScores[index], 1) * 2
                ranked.append((index, simd_length_squared(residual) * edgeBoost))
            }
            ranked.sort { $0.score > $1.score }
            return ranked.prefix(hardSampleCount).map(\.index)
        }

        for step in 1...steps {
            if step > 1 && (step - 1) % 300 == 0 {
                hardSamples = refreshHardSamples()
            }
            var gw1 = Array(repeating: Float(0), count: w1.count)
            var gb1 = Array(repeating: Float(0), count: b1.count)
            var gw2 = Array(repeating: Float(0), count: w2.count)
            var gb2 = Array(repeating: Float(0), count: b2.count)
            var gw3 = Array(repeating: Float(0), count: w3.count)
            var gb3 = Array(repeating: Float(0), count: b3.count)
            var loss: Float = 0

            for _ in 0..<batchSize {
                // Half of every batch follows the current worst residuals.
                // The rest preserves active, inactive, and uniform coverage.
                let selector = rng.nextFloat()
                let pool: [Int]
                if selector < 0.50 && !hardSamples.isEmpty {
                    pool = hardSamples
                } else if selector < 0.75 && !active.isEmpty {
                    pool = active
                } else if selector < 0.90 && !inactive.isEmpty {
                    pool = inactive
                } else {
                    pool = allSamples
                }
                let sampleIndex = pool[Int(rng.nextUInt() % UInt64(pool.count))]
                let target = dataset.targets[sampleIndex]
                let cache = forward(dataset.positions[sampleIndex])
                let delta = cache.output - target
                loss += simd_length_squared(delta) / 3

                var d3 = [Float](repeating: 0, count: outputSize)
                for o in 0..<outputSize {
                    let output = cache.output[o]
                    d3[o] = (2.0 / 3.0) * (output - target[o]) * (1 - output * output)
                    gb3[o] += d3[o]
                    for i in 0..<hiddenSize {
                        gw3[o * hiddenSize + i] += d3[o] * cache.hidden2[i]
                    }
                }

                var d2 = [Float](repeating: 0, count: hiddenSize)
                for i in 0..<hiddenSize {
                    var sum: Float = 0
                    for o in 0..<outputSize { sum += w3[o * hiddenSize + i] * d3[o] }
                    d2[i] = cache.hidden2[i] > 0 ? sum : 0
                    gb2[i] += d2[i]
                    for j in 0..<hiddenSize {
                        gw2[i * hiddenSize + j] += d2[i] * cache.hidden1[j]
                    }
                }

                for i in 0..<hiddenSize {
                    var sum: Float = 0
                    for o in 0..<hiddenSize { sum += w2[o * hiddenSize + i] * d2[o] }
                    let d1 = cache.hidden1[i] > 0 ? sum : 0
                    gb1[i] += d1
                    for j in 0..<inputSize {
                        gw1[i * inputSize + j] += d1 * cache.input[j]
                    }
                }
            }

            let progress = Float(step - 1) / Float(max(steps - 1, 1))
            let learningRate: Float = 0.0035 * (1 - 0.88 * progress)
            let scale = 1 / Float(batchSize)
            adamUpdate(&w1, &mw1, &vw1, gradient: gw1, scale: scale,
                       learningRate: learningRate, step: step)
            adamUpdate(&b1, &mb1, &vb1, gradient: gb1, scale: scale,
                       learningRate: learningRate, step: step)
            adamUpdate(&w2, &mw2, &vw2, gradient: gw2, scale: scale,
                       learningRate: learningRate, step: step)
            adamUpdate(&b2, &mb2, &vb2, gradient: gb2, scale: scale,
                       learningRate: learningRate, step: step)
            adamUpdate(&w3, &mw3, &vw3, gradient: gw3, scale: scale,
                       learningRate: learningRate, step: step)
            adamUpdate(&b3, &mb3, &vb3, gradient: gb3, scale: scale,
                       learningRate: learningRate, step: step)

            if step == 1 || step % 450 == 0 || step == steps {
                print(String(format: "[MLP %@] step %4d/%d  batch MSE %.6f",
                             label, step, steps, loss / Float(batchSize)))
            }
        }

        var packed = Array(repeating: Int8(0), count: dataset.targets.count * 4)
        var squaredError: Float = 0
        var sampleErrors: [Float] = []
        sampleErrors.reserveCapacity(dataset.targets.count)
        for i in dataset.targets.indices {
            let prediction = forward(dataset.positions[i]).output
            let errorSquared = simd_length_squared(prediction - dataset.targets[i])
            squaredError += errorSquared
            sampleErrors.append(sqrt(errorSquared / 3))
            let base = i * 4
            packed[base + 0] = quantizeSnorm(prediction.x)
            packed[base + 1] = quantizeSnorm(prediction.y)
            packed[base + 2] = quantizeSnorm(prediction.z)
            packed[base + 3] = 0
        }
        let rmse = sqrt(squaredError / Float(dataset.targets.count * 3))
        sampleErrors.sort()
        let p95Index = min(sampleErrors.count - 1,
                           Int(Float(sampleErrors.count - 1) * 0.95))
        print(String(format:
                     "[MLP %@] RMSE %.6f, P95 %.6f, max %.6f, parameters %.2f KiB",
                     label, rmse, sampleErrors[p95Index], sampleErrors.last ?? 0,
                     Float(parameterCount * MemoryLayout<Float>.size) / 1024))
        return MLPDecodeResult(packedSnorm: packed, rmse: rmse,
                               parameterCount: parameterCount)
    }

    private func forward(_ position: SIMD3<Float>) -> MLPCache {
        let input = fourierFeatures(position)
        var hidden1 = Array(repeating: Float(0), count: hiddenSize)
        for o in 0..<hiddenSize {
            var value = b1[o]
            for i in 0..<inputSize { value += w1[o * inputSize + i] * input[i] }
            hidden1[o] = max(value, 0)
        }
        var hidden2 = Array(repeating: Float(0), count: hiddenSize)
        for o in 0..<hiddenSize {
            var value = b2[o]
            for i in 0..<hiddenSize { value += w2[o * hiddenSize + i] * hidden1[i] }
            hidden2[o] = max(value, 0)
        }
        var output = SIMD3<Float>(repeating: 0)
        for o in 0..<outputSize {
            var value = b3[o]
            for i in 0..<hiddenSize { value += w3[o * hiddenSize + i] * hidden2[i] }
            output[o] = tanh(value)
        }
        return MLPCache(input: input, hidden1: hidden1,
                        hidden2: hidden2, output: output)
    }

    private func fourierFeatures(_ p: SIMD3<Float>) -> [Float] {
        var result: [Float] = [p.x * 2 - 1, p.y * 2 - 1, p.z * 2 - 1]
        result.reserveCapacity(inputSize)
        // Keep 21 inputs/identical parameter count, but move the highest band
        // closer to the atlas texel rate so one-brick visibility steps can fit.
        for frequency: Float in [1, 2, 8] {
            let phase = p * (2 * Float.pi * frequency)
            result.append(contentsOf: [sin(phase.x), cos(phase.x),
                                       sin(phase.y), cos(phase.y),
                                       sin(phase.z), cos(phase.z)])
        }
        return result
    }
}

private struct MLPSeedRNG {
    var state: UInt64
    mutating func nextUInt() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return state
    }
    mutating func nextFloat() -> Float {
        Float(nextUInt() >> 40) / Float(1 << 24)
    }
}

private func adamUpdate(_ values: inout [Float],
                        _ moments: inout [Float],
                        _ variances: inout [Float],
                        gradient: [Float], scale: Float,
                        learningRate: Float, step: Int) {
    let beta1: Float = 0.9
    let beta2: Float = 0.999
    let correction1 = 1 - pow(beta1, Float(step))
    let correction2 = 1 - pow(beta2, Float(step))
    for i in values.indices {
        let g = gradient[i] * scale
        moments[i] = beta1 * moments[i] + (1 - beta1) * g
        variances[i] = beta2 * variances[i] + (1 - beta2) * g * g
        let mHat = moments[i] / correction1
        let vHat = variances[i] / correction2
        values[i] -= learningRate * mHat / (sqrt(vHat) + 1e-8)
    }
}
