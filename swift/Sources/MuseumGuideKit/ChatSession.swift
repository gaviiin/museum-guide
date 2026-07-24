import Foundation

/// Text-generation backend. The app provides a llama.cpp implementation
/// running a quantized Qwen model; tests use a mock.
public protocol ChatBackend {
    func generate(prompt: String, maxTokens: Int,
                  onToken: @escaping (String) -> Void) throws -> String
}

public struct ChatMessage: Equatable, Sendable {
    public enum Role: String, Sendable {
        case user
        case assistant
    }

    public let role: Role
    public let content: String

    public init(role: Role, content: String) {
        self.role = role
        self.content = content
    }
}

/// Grounded conversation about one identified artwork. Builds ChatML
/// prompts (Qwen's chat format) with the artwork's metadata as context.
public final class ChatSession {
    public let artwork: Artwork
    public private(set) var history: [ChatMessage] = []

    private let backend: ChatBackend
    private let maxHistory: Int
    private let maxTokens: Int

    public init(artwork: Artwork, backend: ChatBackend, maxHistory: Int = 8,
                maxTokens: Int = 256) {
        precondition(maxHistory > 0)
        self.artwork = artwork
        self.backend = backend
        self.maxHistory = maxHistory
        self.maxTokens = maxTokens
    }

    var systemPrompt: String {
        var facts = ["Title: \(artwork.title)"]
        if let artist = artwork.artist { facts.append("Artist: \(artist)") }
        if let year = artwork.year { facts.append("Year: \(year)") }
        if let medium = artwork.medium { facts.append("Medium: \(medium)") }
        if let location = artwork.location { facts.append("Location: \(location)") }
        if !artwork.summary.isEmpty { facts.append("About: \(artwork.summary)") }
        return """
        You are a friendly museum guide. The visitor is standing in front of \
        this artwork:
        \(facts.joined(separator: "\n"))
        Answer questions about it concisely and accurately. If a question \
        goes beyond the facts above and general art knowledge, say so rather \
        than inventing details.
        """
    }

    func buildPrompt(question: String) -> String {
        var prompt = "<|im_start|>system\n\(systemPrompt)<|im_end|>\n"
        for message in history.suffix(maxHistory) {
            prompt += "<|im_start|>\(message.role.rawValue)\n\(message.content)<|im_end|>\n"
        }
        prompt += "<|im_start|>user\n\(question)<|im_end|>\n<|im_start|>assistant\n"
        return prompt
    }

    @discardableResult
    public func ask(_ question: String,
                    onToken: @escaping (String) -> Void = { _ in }) throws -> String {
        let answer = try backend.generate(prompt: buildPrompt(question: question),
                                          maxTokens: maxTokens, onToken: onToken)
        let trimmed = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        history.append(ChatMessage(role: .user, content: question))
        history.append(ChatMessage(role: .assistant, content: trimmed))
        return trimmed
    }
}
