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
    static let contextDir = "\(NSHomeDirectory())/Library/Logs/AxisModel/contexts"
    static let cacheDir = "\(NSHomeDirectory())/Library/Caches/AxisModel/prompt-cache"
}
