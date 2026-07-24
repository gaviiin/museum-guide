import MuseumGuideKit
import SwiftUI

/// Identified artwork card with a handoff into chat.
struct MatchView: View {
    @EnvironmentObject private var model: AppModel
    let identification: ScanViewModel.Identification

    var body: some View {
        NavigationStack {
            List {
                Section {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(identification.artwork.title)
                            .font(.title2.bold())
                        if let artist = identification.artwork.artist {
                            Text(artist).font(.headline)
                                .foregroundStyle(.secondary)
                        }
                        HStack(spacing: 12) {
                            if let year = identification.artwork.year {
                                Label(String(year), systemImage: "calendar")
                            }
                            if let medium = identification.artwork.medium {
                                Label(medium, systemImage: "paintpalette")
                            }
                        }
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        Text(String(format: "match %.0f%% · %.0f ms",
                                    identification.score * 100,
                                    identification.elapsedMs))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.tertiary)
                    }
                    .padding(.vertical, 4)
                }

                if !identification.artwork.summary.isEmpty {
                    Section("About") {
                        Text(identification.artwork.summary)
                    }
                }

                if !identification.alternates.isEmpty {
                    Section("Not this one?") {
                        ForEach(identification.alternates, id: \.artwork.id) { alt in
                            HStack {
                                Text(alt.artwork.title)
                                Spacer()
                                Text(String(format: "%.0f%%", alt.score * 100))
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                }

                Section {
                    NavigationLink {
                        ChatView(artwork: identification.artwork)
                            .environmentObject(model)
                    } label: {
                        Label("Ask about this artwork",
                              systemImage: "bubble.left.and.bubble.right")
                    }
                }
            }
            .navigationTitle("Match")
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}
