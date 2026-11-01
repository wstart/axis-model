import Foundation

/// 自建服务的配置。
enum Target {
    // 自建推理服务。应用装在 /Applications 后不知道仓库在哪，
    // 服务代码目录、模型目录、解释器由 install.sh 写进 defaults（域 local.axismodel）。
    private static let d = UserDefaults.standard
    static var serverDir: String { d.string(forKey: "serverDir") ?? "" }
    static var modelRoot: String { d.string(forKey: "modelRoot") ?? "\(NSHomeDirectory())/Desktop/model" }
    static var python: String { d.string(forKey: "python") ?? "python3" }
    static let port: Int = {
        let p = UserDefaults.standard.integer(forKey: "port")
        return p > 0 ? p : 1234
    }()
    /// 日志与记录：服务与本应用的日志、请求上下文、网页界面的对话记录
    static let logDir = "\(NSHomeDirectory())/.axis_log"
    static let contextDir = "\(logDir)/contexts"
    static let cacheDir = "\(NSHomeDirectory())/Library/Caches/AxisModel/prompt-cache"
    /// 网页界面（dsh）的登录网址，带着本次启动的令牌。服务写入，只有本用户可读
    static var webLoginFile: String {
        "\(NSHomeDirectory())/Library/Application Support/AxisModel/dsh-login-\(port).url"
    }
}
