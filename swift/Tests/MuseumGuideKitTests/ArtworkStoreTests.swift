import XCTest

@testable import MuseumGuideKit

final class ArtworkStoreTests: XCTestCase {
    private let json = """
    [
      {"id": 10, "title": "Water Lilies", "artist": "Claude Monet",
       "year": 1906, "medium": "Oil on canvas", "location": "Gallery 2",
       "summary": "One of a series of about 250 paintings."},
      {"id": 11, "title": "Unknown Fragment", "artist": null, "year": null,
       "medium": null, "location": null, "summary": ""}
    ]
    """.data(using: .utf8)!

    func testDecodeAndLookup() throws {
        let store = try ArtworkStore(data: json)
        XCTAssertEqual(store.count, 2)

        let monet = try XCTUnwrap(store[10])
        XCTAssertEqual(monet.title, "Water Lilies")
        XCTAssertEqual(monet.artist, "Claude Monet")
        XCTAssertEqual(monet.year, 1906)

        let fragment = try XCTUnwrap(store[11])
        XCTAssertNil(fragment.artist)
        XCTAssertNil(fragment.year)
        XCTAssertNil(store[999])
    }

    func testResolveKeepsOrderAndDropsUnknownIds() throws {
        let store = try ArtworkStore(data: json)
        let matches = [
            Match(id: 11, score: 0.9),
            Match(id: 999, score: 0.8),
            Match(id: 10, score: 0.7),
        ]
        let resolved = store.resolve(matches)
        XCTAssertEqual(resolved.map(\.artwork.id), [11, 10])
        XCTAssertEqual(resolved.map(\.score), [0.9, 0.7])
    }

    func testResolveDeduplicatesRepeatedArtwork() throws {
        // several index entries (photos) can map to one artwork
        let store = try ArtworkStore(data: json)
        let matches = [
            Match(id: 10, score: 0.95),
            Match(id: 10, score: 0.94),
            Match(id: 11, score: 0.5),
        ]
        let resolved = store.resolve(matches)
        XCTAssertEqual(resolved.map(\.artwork.id), [10, 11])
        XCTAssertEqual(resolved[0].score, 0.95)
    }

    func testRejectsMalformedJSON() {
        XCTAssertThrowsError(
            try ArtworkStore(data: Data("not json".utf8)))
    }
}
