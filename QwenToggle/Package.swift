// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "QwenToggle",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "QwenToggle",
            path: "Sources/QwenToggle"
        )
    ]
)
