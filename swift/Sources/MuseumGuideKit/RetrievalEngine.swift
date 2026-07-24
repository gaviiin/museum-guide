import Foundation
import MGEngine

public struct Match: Equatable, Sendable {
    public let id: UInt64
    public let score: Float
}

public enum RetrievalError: Error, LocalizedError, Equatable {
    case engine(String)
    case dimensionMismatch(expected: Int, got: Int)

    public var errorDescription: String? {
        switch self {
        case .engine(let message): return message
        case .dimensionMismatch(let expected, let got):
            return "query has \(got) dimensions, index expects \(expected)"
        }
    }
}

/// Swift wrapper over the C++ flat-search index (see cpp/).
public final class RetrievalEngine {
    public enum Storage: UInt32 {
        case float32 = 0
        case int8 = 1
    }

    private let handle: OpaquePointer

    public var dimension: Int { Int(mge_index_dim(handle)) }
    public var count: Int { Int(mge_index_count(handle)) }
    public var storage: Storage { Storage(rawValue: mge_index_dtype(handle)) ?? .float32 }

    /// Loads an index produced by the Python pipeline or `save(to:)`.
    public init(contentsOf path: String) throws {
        var err = [CChar](repeating: 0, count: 256)
        guard let h = mge_index_open(path, &err, err.count) else {
            throw RetrievalError.engine(String(cString: err))
        }
        handle = h
    }

    /// Builds an index in memory from row-major embeddings.
    public init(dimension: Int, ids: [UInt64], vectors: [Float],
                storage: Storage = .int8) throws {
        precondition(vectors.count == ids.count * dimension,
                     "vectors must hold ids.count * dimension floats")
        var err = [CChar](repeating: 0, count: 256)
        guard let h = mge_index_create(UInt32(dimension), UInt64(ids.count),
                                       ids, vectors, storage.rawValue,
                                       &err, err.count) else {
            throw RetrievalError.engine(String(cString: err))
        }
        handle = h
    }

    deinit { mge_index_close(handle) }

    public func save(to path: String) throws {
        var err = [CChar](repeating: 0, count: 256)
        guard mge_index_save(handle, path, &err, err.count) == 0 else {
            throw RetrievalError.engine(String(cString: err))
        }
    }

    /// Top-k cosine search. The embedding need not be normalized.
    public func search(_ embedding: [Float], k: Int) throws -> [Match] {
        guard embedding.count == dimension else {
            throw RetrievalError.dimensionMismatch(expected: dimension,
                                                   got: embedding.count)
        }
        guard k > 0 else { return [] }
        var ids = [UInt64](repeating: 0, count: k)
        var scores = [Float](repeating: 0, count: k)
        let got = mge_index_search(handle, embedding, UInt32(k), &ids, &scores)
        guard got >= 0 else {
            throw RetrievalError.engine("search failed")
        }
        return (0..<Int(got)).map { Match(id: ids[$0], score: scores[$0]) }
    }
}
