import XCTest

@testable import MuseumGuideKit

/// SplitMix64 so vector fixtures are deterministic across runs.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}

final class RetrievalEngineTests: XCTestCase {
    private func randomVectors(count: Int, dim: Int,
                               seed: UInt64) -> [Float] {
        var rng = SeededGenerator(seed: seed)
        return (0..<count * dim).map { _ in Float.random(in: -1...1, using: &rng) }
    }

    func testSelfRetrievalFloat32() throws {
        let dim = 64, count = 150
        let vectors = randomVectors(count: count, dim: dim, seed: 1)
        let ids = (0..<count).map { UInt64($0 * 3 + 7) }
        let engine = try RetrievalEngine(dimension: dim, ids: ids,
                                         vectors: vectors, storage: .float32)

        XCTAssertEqual(engine.dimension, dim)
        XCTAssertEqual(engine.count, count)

        for row in [0, 42, 149] {
            let query = Array(vectors[row * dim..<(row + 1) * dim])
            let matches = try engine.search(query, k: 3)
            XCTAssertEqual(matches.count, 3)
            XCTAssertEqual(matches[0].id, ids[row])
            XCTAssertEqual(matches[0].score, 1.0, accuracy: 1e-4)
            XCTAssertGreaterThanOrEqual(matches[0].score, matches[1].score)
        }
    }

    func testQuantizedAgreesWithFloat32() throws {
        let dim = 128, count = 200
        let vectors = randomVectors(count: count, dim: dim, seed: 2)
        let ids = (0..<count).map { UInt64($0) }
        let f32 = try RetrievalEngine(dimension: dim, ids: ids,
                                      vectors: vectors, storage: .float32)
        let int8 = try RetrievalEngine(dimension: dim, ids: ids,
                                       vectors: vectors, storage: .int8)

        var agreement = 0
        let trials = 40
        for t in 0..<trials {
            let query = randomVectors(count: 1, dim: dim, seed: 100 + UInt64(t))
            let a = try f32.search(query, k: 1)[0]
            let b = try int8.search(query, k: 1)[0]
            if a.id == b.id { agreement += 1 }
            XCTAssertEqual(a.score, b.score, accuracy: 0.02)
        }
        XCTAssertGreaterThanOrEqual(agreement, trials - 2)
    }

    func testSaveAndReload() throws {
        let dim = 32, count = 50
        let vectors = randomVectors(count: count, dim: dim, seed: 3)
        let ids = (0..<count).map { UInt64($0 + 1000) }
        let engine = try RetrievalEngine(dimension: dim, ids: ids,
                                         vectors: vectors, storage: .int8)

        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("mge_swift_test_\(UUID().uuidString).bin").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        try engine.save(to: path)

        let reloaded = try RetrievalEngine(contentsOf: path)
        XCTAssertEqual(reloaded.dimension, dim)
        XCTAssertEqual(reloaded.count, count)
        XCTAssertEqual(reloaded.storage, .int8)

        let query = randomVectors(count: 1, dim: dim, seed: 4)
        let before = try engine.search(query, k: 5)
        let after = try reloaded.search(query, k: 5)
        XCTAssertEqual(before.map(\.id), after.map(\.id))
    }

    func testDimensionMismatchThrows() throws {
        let engine = try RetrievalEngine(
            dimension: 16, ids: [1],
            vectors: randomVectors(count: 1, dim: 16, seed: 5))
        XCTAssertThrowsError(try engine.search([1.0, 2.0], k: 1)) { error in
            XCTAssertEqual(error as? RetrievalError,
                           .dimensionMismatch(expected: 16, got: 2))
        }
    }

    func testOpenMissingFileThrows() {
        XCTAssertThrowsError(try RetrievalEngine(contentsOf: "/nonexistent.bin"))
    }

    func testKLargerThanIndexClamps() throws {
        let engine = try RetrievalEngine(
            dimension: 8, ids: [1, 2, 3],
            vectors: randomVectors(count: 3, dim: 8, seed: 6))
        let matches = try engine.search(
            randomVectors(count: 1, dim: 8, seed: 7), k: 10)
        XCTAssertEqual(matches.count, 3)
    }
}
