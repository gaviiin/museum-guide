#if canImport(CoreML) && canImport(CoreGraphics)
import CoreGraphics
import CoreML
import Foundation

/// Produces an image embedding. Backed by Core ML in the app; tests can
/// substitute a deterministic provider.
public protocol EmbeddingProvider {
    var dimension: Int { get }
    func embed(_ image: CGImage) throws -> [Float]
}

public enum EncoderError: Error {
    case pixelBufferAllocation
    case unexpectedModelOutput
}

/// Runs the MobileCLIP image encoder exported by
/// python/museum_guide/export_coreml.py (input "image", output "embedding").
/// Compute units default to .all so the Neural Engine is used when available.
public final class CLIPImageEncoder: EmbeddingProvider {
    private let model: MLModel
    private let inputSize: Int
    private let inputName: String
    private let outputName: String

    public let dimension: Int

    public init(modelURL: URL, inputSize: Int = 256, dimension: Int = 512,
                inputName: String = "image", outputName: String = "embedding",
                computeUnits: MLComputeUnits = .all) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        model = try MLModel(contentsOf: modelURL, configuration: config)
        self.inputSize = inputSize
        self.dimension = dimension
        self.inputName = inputName
        self.outputName = outputName
    }

    public func embed(_ image: CGImage) throws -> [Float] {
        let buffer = try makePixelBuffer(from: image, side: inputSize)
        let value = MLFeatureValue(pixelBuffer: buffer)
        let input = try MLDictionaryFeatureProvider(dictionary: [inputName: value])
        let output = try model.prediction(from: input)
        guard let array = output.featureValue(for: outputName)?.multiArrayValue else {
            throw EncoderError.unexpectedModelOutput
        }
        var result = [Float](repeating: 0, count: array.count)
        for i in 0..<array.count {
            result[i] = array[i].floatValue
        }
        return result
    }

    /// Center-crops to a square and scales to the model's input size.
    private func makePixelBuffer(from image: CGImage, side: Int) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ] as CFDictionary
        CVPixelBufferCreate(kCFAllocatorDefault, side, side,
                            kCVPixelFormatType_32BGRA, attrs, &buffer)
        guard let buffer else { throw EncoderError.pixelBufferAllocation }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: side, height: side, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue
        ) else {
            throw EncoderError.pixelBufferAllocation
        }

        let cropSide = min(image.width, image.height)
        let cropX = (image.width - cropSide) / 2
        let cropY = (image.height - cropSide) / 2
        let cropped = image.cropping(
            to: CGRect(x: cropX, y: cropY, width: cropSide, height: cropSide))
            ?? image
        context.interpolationQuality = .high
        context.draw(cropped, in: CGRect(x: 0, y: 0, width: side, height: side))
        return buffer
    }
}
#endif
