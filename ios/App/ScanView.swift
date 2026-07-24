import CoreGraphics
import MuseumGuideKit
import SwiftUI

@MainActor
final class ScanViewModel: ObservableObject {
    struct Identification {
        let artwork: Artwork
        let score: Float
        let alternates: [(artwork: Artwork, score: Float)]
        let elapsedMs: Double
    }

    @Published var identification: Identification?
    @Published var isSearching = false
    @Published var errorMessage: String?

    // scores below this read as "probably not in this gallery"
    static let confidenceFloor: Float = 0.55

    func identify(image: CGImage, using model: AppModel) async {
        guard let engine = model.engine, let store = model.store,
              let encoder = model.encoder else { return }
        isSearching = true
        defer { isSearching = false }
        do {
            let started = ContinuousClock.now
            let embedding = try await Task.detached(priority: .userInitiated) {
                try encoder.embed(image)
            }.value
            let matches = try engine.search(embedding, k: 5)
            let elapsed = started.duration(to: .now)

            let resolved = store.resolve(matches)
            guard let best = resolved.first,
                  best.score >= Self.confidenceFloor else {
                errorMessage = "No confident match — try moving closer."
                return
            }
            let ms = Double(elapsed.components.attoseconds) / 1e15
                + Double(elapsed.components.seconds) * 1000
            identification = Identification(
                artwork: best.artwork, score: best.score,
                alternates: Array(resolved.dropFirst()), elapsedMs: ms)
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

struct ScanView: View {
    @EnvironmentObject private var model: AppModel
    @StateObject private var viewModel = ScanViewModel()
    @State private var camera = CameraController()
    @State private var cameraReady = false

    var body: some View {
        NavigationStack {
            ZStack {
                if cameraReady {
                    CameraView(controller: camera).ignoresSafeArea()
                } else {
                    Color.black.ignoresSafeArea()
                    ProgressView().tint(.white)
                }

                VStack {
                    Spacer()
                    if viewModel.isSearching {
                        ProgressView("Identifying…")
                            .padding()
                            .background(.thinMaterial,
                                        in: RoundedRectangle(cornerRadius: 12))
                    }
                    captureButton.padding(.bottom, 32)
                }
            }
            .navigationTitle("Museum Guide")
            .navigationBarTitleDisplayMode(.inline)
            .task {
                do {
                    try await camera.start()
                    cameraReady = true
                } catch {
                    viewModel.errorMessage =
                        "Camera unavailable: \(error.localizedDescription)"
                }
            }
            .sheet(item: sheetBinding) { identification in
                MatchView(identification: identification)
                    .environmentObject(model)
            }
            .alert("Hmm", isPresented: alertBinding) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(viewModel.errorMessage ?? "")
            }
        }
    }

    private var captureButton: some View {
        Button {
            Task {
                if let frame = try? await camera.captureFrame() {
                    await viewModel.identify(image: frame, using: model)
                }
            }
        } label: {
            Circle()
                .strokeBorder(.white, lineWidth: 4)
                .frame(width: 74, height: 74)
                .background(Circle().fill(.white.opacity(0.25)))
        }
        .disabled(viewModel.isSearching || !cameraReady)
        .accessibilityLabel("Identify artwork")
    }

    private var sheetBinding: Binding<ScanViewModel.Identification?> {
        Binding(get: { viewModel.identification },
                set: { viewModel.identification = $0 })
    }

    private var alertBinding: Binding<Bool> {
        Binding(get: { viewModel.errorMessage != nil },
                set: { if !$0 { viewModel.errorMessage = nil } })
    }
}

extension ScanViewModel.Identification: Identifiable {
    var id: UInt64 { artwork.id }
}
