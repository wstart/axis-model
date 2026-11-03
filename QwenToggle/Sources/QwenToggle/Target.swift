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

    /// 面板「接入」复制的客户端配置：Claude Code 的环境变量，加上 OpenAI 兼容客户端要填的三项。
    /// 与 install.sh 结尾打印的一致，模型名固定是 axis_model，换模型不用改
    static func clientConfig(port: Int = port) -> String {
        """
        # Claude Code：加进 ~/.zshrc，或在启动 claude 前执行
        export ANTHROPIC_BASE_URL=http://127.0.0.1:\(port)
        export ANTHROPIC_AUTH_TOKEN=dummy
        export ANTHROPIC_MODEL=axis_model
        # OpenAI 兼容客户端：base URL http://127.0.0.1:\(port)/v1，模型 axis_model，API key 随便填

        """
    }
}
