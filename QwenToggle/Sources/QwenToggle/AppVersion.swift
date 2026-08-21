import Foundation

/// 应用版本，由 build.sh 在打包时从 git 写进 Info.plist。
///
/// 直接读 Bundle 而不是写死常量：写死的版本号迟早会忘记改，而排查跨机器
/// 问题时最要紧的就是确认对方跑的到底是哪次构建。
enum AppVersion {
    private static func info(_ key: String) -> String? {
        Bundle.main.infoDictionary?[key] as? String
    }

    /// 1.0.39 —— 小版本就是提交数
    static let short = info("CFBundleShortVersionString") ?? "dev"

    /// 002f200，带 + 表示构建时有未提交改动
    static let commit = info("CFBundleVersion") ?? ""

    static let buildDate = info("AXBuildDate") ?? ""

    /// 面板上显示的一行
    static var display: String {
        commit.isEmpty ? "v\(short)" : "v\(short) · \(commit)"
    }

    /// 悬停提示：多给构建日期
    static var detail: String {
        buildDate.isEmpty ? display : display + " · 构建于 " + buildDate
    }
}
