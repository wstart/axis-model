import Foundation
import AppKit

/// 自动检查更新。
///
/// 更新源就是仓库的 origin/main：项目靠 git clone + install.sh 安装，服务从
/// 仓库目录跑，没有 Release 产物，也就不需要 Sparkle 那套。这里只做两件事：
/// 定期 `git fetch` 看落后多少，以及把 update.sh 脱离本进程跑起来——
/// 脚本会重启服务和本应用，所以不能等它的结果，成败靠通知与日志。
@MainActor
final class Updater: ObservableObject {
    @Published var behind = 0                 // 落后 origin/main 的提交数
    @Published var summary: [String] = []     // 最近几条待更新的提交标题
    @Published var checking = false
    @Published var updating = false
    @Published var lastChecked: Date?
    @Published var error: String?

    private let log = LogStore.shared
    private var timer: Timer?
    private var notifiedBehind = 0            // 已为几个提交发过通知，避免重复弹

    /// 仓库根目录：defaults 里的 serverDir 是 <repo>/mlx_server
    nonisolated static var repoDir: String {
        let s = Target.serverDir
        guard !s.isEmpty else { return "" }
        return (s as NSString).deletingLastPathComponent
    }

    /// 没跑过 install.sh（没有 serverDir）或不是 git 仓库时整个功能不可用
    var available: Bool {
        let r = Self.repoDir
        return !r.isEmpty && FileManager.default.fileExists(atPath: r + "/.git")
    }

    init() {
        Task { @MainActor in self.begin() }
    }

    private func begin() {
        announceIfJustUpdated()
        guard available else { return }
        // 启动后稍等再查：让服务探测、模型列表先跑完，别一开机就抢网络
        DispatchQueue.main.asyncAfter(deadline: .now() + 15) { self.check(silent: true) }
        timer = Timer.scheduledTimer(withTimeInterval: 6 * 3600, repeats: true) { [weak self] _ in
            guard let strongSelf = self else { return }
            Task { @MainActor in strongSelf.check(silent: true) }
        }
    }

    /// update.sh 跑完会重启本应用；新实例启动时发现版本号变了，就是刚更新完
    private func announceIfJustUpdated() {
        let key = "lastRunVersion"
        let prev = UserDefaults.standard.string(forKey: key)
        let cur = AppVersion.display
        UserDefaults.standard.set(cur, forKey: key)
        guard let prev, prev != cur else { return }
        log.log(.success, "已更新：\(prev) → \(cur)")
        Notifier.post("Axis Model 已更新", "\(prev) → \(cur)")
    }

    // MARK: - 检查

    /// silent：定时检查时没有更新不记日志，免得日志里每 6 小时一条「已是最新」
    func check(silent: Bool = false) {
        guard available, !checking, !updating else { return }
        checking = true
        error = nil
        let repo = Self.repoDir
        Task.detached(priority: .utility) {
            let r = Self.fetchStatus(repo: repo)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.checking = false
                self.lastChecked = Date()
                switch r {
                case .failure(let msg):
                    self.error = msg
                    self.log.log(.warn, "检查更新失败：\(msg)")
                case .success(let (n, lines)):
                    self.behind = n
                    self.summary = lines
                    if n > 0 {
                        if n != self.notifiedBehind {
                            self.log.log(.info, "发现新版本：落后 \(n) 个提交",
                                         detail: lines.joined(separator: "\n"))
                            Notifier.post("Axis Model 有新版本",
                                          "落后 \(n) 个提交，点开菜单栏图标即可更新")
                            self.notifiedBehind = n
                        }
                    } else if !silent {
                        self.log.log(.info, "已是最新版本")
                    }
                }
            }
        }
    }

    private enum Status { case success((Int, [String])), failure(String) }

    nonisolated private static func fetchStatus(repo: String) -> Status {
        // 网络卡住时别让 fetch 挂死：30 秒内低于 1KB/s 就放弃
        let f = git(["-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30",
                     "fetch", "-q", "origin", "main"], repo: repo)
        guard f.code == 0 else {
            return .failure(f.output.isEmpty ? "git fetch 失败（退出码 \(f.code)）"
                                             : firstLine(f.output))
        }
        let c = git(["rev-list", "--count", "HEAD..origin/main"], repo: repo)
        guard c.code == 0, let n = Int(c.output.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return .failure("无法比较版本：" + firstLine(c.output))
        }
        var lines: [String] = []
        if n > 0 {
            let l = git(["log", "--format=%s", "HEAD..origin/main", "-n", "5"], repo: repo)
            lines = l.output.split(separator: "\n").map(String.init)
        }
        return .success((n, lines))
    }

    nonisolated private static func firstLine(_ s: String) -> String {
        String(s.split(separator: "\n").first ?? "").trimmingCharacters(in: .whitespaces)
    }

    nonisolated private static func git(_ args: [String], repo: String) -> (code: Int32, output: String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        p.arguments = ["-C", repo] + args
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
        env["GIT_TERMINAL_PROMPT"] = "0"        // 绝不能弹出交互式凭据提示
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        do { try p.run() } catch { return (-1, error.localizedDescription) }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (p.terminationStatus, String(data: data, encoding: .utf8) ?? "")
    }

    // MARK: - 更新

    /// 脱离本进程跑 update.sh：脚本会杀掉并重启本应用，若作为普通子进程跑，
    /// 会随本应用一起被收掉。用 nohup + & 交给 launchd 收养。
    func update() {
        guard available, !updating else { return }
        updating = true
        error = nil
        let repo = Self.repoDir
        let script = repo + "/update.sh"
        if FileManager.default.isExecutableFile(atPath: script) {
            launch(script, args: [])
            return
        }
        // 引导：装本功能之前的版本里还没有 update.sh。先自己拉一次，
        // 再以 --force 跑刚拉下来的脚本完成重编译与重启（此时仓库已是最新，
        // 不加 --force 它会直接退出）。
        log.log(.info, "首次更新：先拉取仓库获取 update.sh…")
        Task.detached(priority: .userInitiated) {
            let r = Self.git(["pull", "-q", "--ff-only", "origin", "main"], repo: repo)
            await MainActor.run { [weak self] in
                guard let self else { return }
                guard r.code == 0 else {
                    self.updating = false
                    self.error = "git pull 失败：" + Self.firstLine(r.output)
                    self.log.log(.error, self.error!)
                    return
                }
                guard FileManager.default.isExecutableFile(atPath: script) else {
                    self.updating = false
                    self.error = "拉取后仍没有 update.sh，请手工在仓库目录运行 ./install.sh"
                    self.log.log(.error, self.error!)
                    return
                }
                self.launch(script, args: ["--force"])
            }
        }
    }

    private func launch(_ script: String, args: [String]) {
        let logPath = Target.logDir + "/update.log"
        // 目录不在时 shell 的 >> 重定向直接失败，更新脚本根本跑不起来
        try? FileManager.default.createDirectory(atPath: Target.logDir, withIntermediateDirectories: true)
        log.log(.info, "开始更新，服务与本应用会重启", detail: "日志: \(logPath)")

        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = ["-c", "nohup /bin/bash \"$0\" \"$2\" >>\"$1\" 2>&1 &",
                       script, logPath, args.first ?? ""]
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        p.environment = env
        do {
            try p.run()
        } catch {
            updating = false
            self.error = "无法启动更新脚本：\(error.localizedDescription)"
            log.log(.error, self.error!)
        }
    }
}
