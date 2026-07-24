import MuseumGuideKit
import SwiftUI

@MainActor
final class ChatViewModel: ObservableObject {
    struct Bubble: Identifiable {
        let id = UUID()
        let role: ChatMessage.Role
        var text: String
    }

    @Published var bubbles: [Bubble] = []
    @Published var draft = ""
    @Published var isGenerating = false

    private var session: ChatSession?

    func configure(artwork: Artwork, backend: ChatBackend?) {
        guard session == nil, let backend else { return }
        session = ChatSession(artwork: artwork, backend: backend)
    }

    func send() {
        let question = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty, !isGenerating, let session else { return }
        draft = ""
        bubbles.append(Bubble(role: .user, text: question))
        bubbles.append(Bubble(role: .assistant, text: ""))
        isGenerating = true

        Task {
            do {
                _ = try await Task.detached(priority: .userInitiated) {
                    try session.ask(question) { token in
                        Task { @MainActor [weak self] in
                            self?.bubbles[self!.bubbles.count - 1].text += token
                        }
                    }
                }.value
            } catch {
                bubbles[bubbles.count - 1].text = "Sorry — \(error.localizedDescription)"
            }
            isGenerating = false
        }
    }
}

struct ChatView: View {
    @EnvironmentObject private var model: AppModel
    @StateObject private var viewModel = ChatViewModel()
    let artwork: Artwork

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 10) {
                        ForEach(viewModel.bubbles) { bubble in
                            bubbleView(bubble)
                                .id(bubble.id)
                        }
                    }
                    .padding()
                }
                .onChange(of: viewModel.bubbles.last?.text) {
                    if let last = viewModel.bubbles.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }

            HStack(spacing: 8) {
                TextField("Ask about \(artwork.title)…", text: $viewModel.draft,
                          axis: .vertical)
                    .textFieldStyle(.roundedBorder)
                    .lineLimit(1...4)
                    .onSubmit { viewModel.send() }
                Button {
                    viewModel.send()
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.title2)
                }
                .disabled(viewModel.isGenerating || viewModel.draft.isEmpty)
            }
            .padding()
        }
        .navigationTitle(artwork.title)
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            viewModel.configure(artwork: artwork, backend: model.chatBackend)
        }
    }

    @ViewBuilder
    private func bubbleView(_ bubble: ChatViewModel.Bubble) -> some View {
        HStack {
            if bubble.role == .user { Spacer(minLength: 40) }
            Text(bubble.text.isEmpty ? "…" : bubble.text)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(bubble.role == .user
                            ? AnyShapeStyle(.tint)
                            : AnyShapeStyle(.thinMaterial),
                            in: RoundedRectangle(cornerRadius: 16))
                .foregroundStyle(bubble.role == .user ? .white : .primary)
            if bubble.role == .assistant { Spacer(minLength: 40) }
        }
    }
}
