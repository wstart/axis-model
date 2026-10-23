// swift-tools-version: 5.9
// 用 5.9 而非 6.0：tools-version 决定所需的最低 Swift 工具链版本，
// 声明 6.0 会把 Swift 5.9/5.10 的机器直接挡在门外。
// 代码本身按 Swift 6 并发规范写（@MainActor、Sendable 齐全），
// 在 6.x 工具链下同样编译通过。
import PackageDescription

let package = Package(
    name: "QwenToggle",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "QwenToggle",
            path: "Sources/QwenToggle"
        ),
        .testTarget(
            name: "QwenToggleTests",
            dependencies: ["QwenToggle"],
            path: "Tests/QwenToggleTests"
        ),
    ]
)
