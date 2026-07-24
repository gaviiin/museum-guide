import Foundation

public struct Artwork: Codable, Identifiable, Hashable, Sendable {
    public let id: UInt64
    public let title: String
    public let artist: String?
    public let year: Int?
    public let medium: String?
    public let location: String?
    public let summary: String

    public init(id: UInt64, title: String, artist: String? = nil,
                year: Int? = nil, medium: String? = nil,
                location: String? = nil, summary: String = "") {
        self.id = id
        self.title = title
        self.artist = artist
        self.year = year
        self.medium = medium
        self.location = location
        self.summary = summary
    }
}

/// Loads the metadata.json emitted by the index builder and resolves
/// retrieval results to artworks.
public struct ArtworkStore {
    private let byID: [UInt64: Artwork]

    public var count: Int { byID.count }

    public init(data: Data) throws {
        let works = try JSONDecoder().decode([Artwork].self, from: data)
        byID = Dictionary(uniqueKeysWithValues: works.map { ($0.id, $0) })
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url))
    }

    public subscript(id: UInt64) -> Artwork? { byID[id] }

    public func resolve(_ matches: [Match]) -> [(artwork: Artwork, score: Float)] {
        var seen = Set<UInt64>()
        return matches.compactMap { match in
            guard let work = byID[match.id], seen.insert(work.id).inserted else {
                return nil
            }
            return (work, match.score)
        }
    }
}
