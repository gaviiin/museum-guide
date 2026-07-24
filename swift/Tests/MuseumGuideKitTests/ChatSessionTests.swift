import XCTest

@testable import MuseumGuideKit

private final class MockBackend: ChatBackend {
    var lastPrompt: String?
    var reply = "A fine question."

    func generate(prompt: String, maxTokens: Int,
                  onToken: @escaping (String) -> Void) throws -> String {
        lastPrompt = prompt
        onToken(reply)
        return reply
    }
}

final class ChatSessionTests: XCTestCase {
    private let starryNight = Artwork(
        id: 1, title: "The Starry Night", artist: "Vincent van Gogh",
        year: 1889, medium: "Oil on canvas",
        location: "Gallery 6, second floor",
        summary: "A swirling night sky over Saint-Rémy-de-Provence.")

    func testSystemPromptContainsMetadata() {
        let session = ChatSession(artwork: starryNight, backend: MockBackend())
        XCTAssertTrue(session.systemPrompt.contains("The Starry Night"))
        XCTAssertTrue(session.systemPrompt.contains("Vincent van Gogh"))
        XCTAssertTrue(session.systemPrompt.contains("1889"))
        XCTAssertTrue(session.systemPrompt.contains("Gallery 6"))
    }

    func testOptionalFieldsOmitted() {
        let sparse = Artwork(id: 2, title: "Untitled")
        let session = ChatSession(artwork: sparse, backend: MockBackend())
        XCTAssertFalse(session.systemPrompt.contains("Artist:"))
        XCTAssertFalse(session.systemPrompt.contains("Year:"))
        XCTAssertFalse(session.systemPrompt.contains("About:"))
    }

    func testPromptUsesChatMLAndEndsAtAssistant() throws {
        let backend = MockBackend()
        let session = ChatSession(artwork: starryNight, backend: backend)
        try session.ask("Who painted this?")

        let prompt = try XCTUnwrap(backend.lastPrompt)
        XCTAssertTrue(prompt.hasPrefix("<|im_start|>system\n"))
        XCTAssertTrue(prompt.contains("<|im_start|>user\nWho painted this?<|im_end|>"))
        XCTAssertTrue(prompt.hasSuffix("<|im_start|>assistant\n"))
    }

    func testHistoryAccumulatesAndFeedsNextPrompt() throws {
        let backend = MockBackend()
        let session = ChatSession(artwork: starryNight, backend: backend)

        backend.reply = "Van Gogh painted it."
        try session.ask("Who painted this?")
        backend.reply = "In 1889."
        try session.ask("When?")

        XCTAssertEqual(session.history.count, 4)
        let prompt = try XCTUnwrap(backend.lastPrompt)
        XCTAssertTrue(prompt.contains("Van Gogh painted it."))
        XCTAssertTrue(prompt.contains("<|im_start|>assistant\nVan Gogh painted it.<|im_end|>"))
    }

    func testHistoryTruncation() throws {
        let backend = MockBackend()
        let session = ChatSession(artwork: starryNight, backend: backend,
                                  maxHistory: 2)
        for i in 0..<5 {
            backend.reply = "answer \(i)"
            try session.ask("question \(i)")
        }

        let prompt = try XCTUnwrap(backend.lastPrompt)
        // only the two most recent history messages survive
        XCTAssertFalse(prompt.contains("question 0"))
        XCTAssertFalse(prompt.contains("question 2"))
        XCTAssertTrue(prompt.contains("answer 3"))
        XCTAssertTrue(prompt.contains("question 4"))
    }

    func testStreamingTokensForwarded() throws {
        let session = ChatSession(artwork: starryNight, backend: MockBackend())
        var streamed = ""
        try session.ask("Tell me more") { streamed += $0 }
        XCTAssertEqual(streamed, "A fine question.")
    }
}
