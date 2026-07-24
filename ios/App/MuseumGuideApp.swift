import MuseumGuideKit
import SwiftUI

@main
struct MuseumGuideApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .task { await model.loadResources() }
        }
    }
}

/// Owns the long-lived engine, metadata store, encoder, and LLM backend.
@MainActor
final class AppModel: ObservableObject {
    enum State {
        case loading
        case ready
        case failed(String)
    }

    @Published var state: State = .loading

    private(set) var engine: RetrievalEngine?
    private(set) var store: ArtworkStore?
    private(set) var encoder: CLIPImageEncoder?
    private(set) var chatBackend: ChatBackend?

    func loadResources() async {
        do {
            let bundle = Bundle.main
            guard let indexURL = bundle.url(forResource: "index", withExtension: "bin"),
                  let metaURL = bundle.url(forResource: "metadata", withExtension: "json"),
                  let modelURL = bundle.url(forResource: "MobileCLIPImageEncoder",
                                            withExtension: "mlmodelc"),
                  let ggufURL = bundle.url(forResource: "qwen2.5-1.5b-instruct-q4_k_m",
                                           withExtension: "gguf")
            else {
                state = .failed("Bundle is missing index/model resources. See README.")
                return
            }

            let engine = try RetrievalEngine(contentsOf: indexURL.path)
            let store = try ArtworkStore(contentsOf: metaURL)
            let encoder = try CLIPImageEncoder(modelURL: modelURL)
            // llama.cpp init is slow; keep it off the main actor
            let backend = try await Task.detached(priority: .userInitiated) {
                try LlamaBackend(modelPath: ggufURL.path)
            }.value

            self.engine = engine
            self.store = store
            self.encoder = encoder
            self.chatBackend = backend
            state = .ready
        } catch {
            state = .failed(error.localizedDescription)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        switch model.state {
        case .loading:
            ProgressView("Loading models…")
        case .failed(let message):
            ContentUnavailableView("Setup needed", systemImage: "shippingbox",
                                   description: Text(message))
        case .ready:
            ScanView()
        }
    }
}
