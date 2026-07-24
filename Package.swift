// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "MuseumGuideKit",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "MuseumGuideKit", targets: ["MuseumGuideKit"])
    ],
    targets: [
        .target(
            name: "MGEngine",
            path: "cpp",
            exclude: ["tests", "benchmarks", "tools", "CMakeLists.txt", "build"],
            sources: ["src"],
            publicHeadersPath: "include"
        ),
        .target(
            name: "MuseumGuideKit",
            dependencies: ["MGEngine"],
            path: "swift/Sources/MuseumGuideKit"
        ),
        .testTarget(
            name: "MuseumGuideKitTests",
            dependencies: ["MuseumGuideKit"],
            path: "swift/Tests/MuseumGuideKitTests"
        ),
    ],
    cxxLanguageStandard: .cxx17
)
