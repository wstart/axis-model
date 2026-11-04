import Foundation
import AppKit

/// update.sh 写在 ~/.axis_log/update-status 里的进度：一行一个 key=value，
/// 有 state（running / done / failed）、第几步、共几步、步骤名、结果或失败原因、脚本 PID。
struct UpdateProgress: Sendable, Equatable {
    enum State: String, Sendable { case running, done, failed }
    var state: State
    var step = 0
    var total = 0
    var title = ""
    var message = ""
    var pid: Int32 = 0
    var time = Date()

    static var path: String { Target.logDir + "/update-status" }

    static func parse(_ text: String) -> UpdateProgress? {
        var kv: [String: String] = [:]
        for line in text.split(separator: "\n") {
            guard let i = line.firstIndex(of: "=") else { continue }
            kv[String(line[..<i])] = String(line[line.index(after: i)...])
        }
        guard let state = kv["state"].flatMap(State.init(rawValue:)) else { return nil }
        var p = UpdateProgress(state: state)
        p.step = Int(kv["step"] ?? "") ?? 0
        p.total = Int(kv["total"] ?? "") ?? 0
        p.title = kv["title"] ?? ""
        p.message = kv["message"] ?? ""
        p.pid = Int32(kv["pid"] ?? "") ?? 0
        p.time = Date(timeIntervalSince1970: Double(kv["time"] ?? "") ?? 0)
        return p
    }

    static func read() -> UpdateProgress? {
        (try? String(contentsOfFile: path, encoding: .utf8)).flatMap(parse)
    }

    /// 脚本还在跑。状态是 running 而进程已经没了，说明它被杀掉了，没来得及写结果
    var alive: Bool { state == .running && pid > 0 && kill(pid, 0) == 0 }
}

/// 自动检查更新。
///
/// 更新源就是仓库的 origin/main：项目靠 git clone + install.sh 安装，服务从
/// 仓库目录跑，没有 Release 产物，也就不需要 Sparkle 那套。这里做三件事：
/// 定期 `git fetch` 看落后多少；把 update.sh 当子进程跑起来；读它写的进度文件，
/// 显示第几步、失败原因。脚本编译完新应用后会结束本应用、打开新的，新应用启动时
/// 从进度文件接着显示后面的步骤。
@MainActor
final class Updater: ObservableObject {
    @Published var behind = 0                 // 落后 origin/main 的提交数
    @Published var summary: [String] = []     // 最近几条待更新的提交标题
    @Published var checking = false
    @Published var updating = false
    @Published var lastChecked: Date?
    @Published var error: String?             // 检查更新失败的原因
    /// 正在跑或刚结束（没被关掉）的那次更新；结束后面板上显示结果
    @Published var progress: UpdateProgress?

    private let log = LogStore.shared
    private var timer: Timer?
    private var progressTimer: Timer?
    private var notifiedBehind = 0            // 已为几个提交发过通知，避免重复弹
    private var launchedAt = Date.distantPast // 本应用发起更新的时刻，早于它的进度是上一次的
    private static let dismissedKey = "updateResultDismissed"
    static var logPath: String { Target.logDir + "/update.log" }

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
        resume()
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

    // MARK: - 进度

    /// 启动时接上进度：本应用多半就是被更新脚本重启的，后面几步接着显示；刚结束、
    /// 还没被关掉的结果也显示出来
    private func resume() {
        guard let p = UpdateProgress.read() else { return }
        let age = Date().timeIntervalSince(p.time)
        if p.alive {
            progress = p
            updating = true
            log.log(.info, "更新进行中：第 \(p.step)/\(p.total) 步 \(p.title)")
            startPolling()
        } else if p.time.timeIntervalSince1970 > UserDefaults.standard.double(forKey: Self.dismissedKey),
                  age < 3600 {
            finish(p.state == .running
                   ? UpdateProgress(state: .failed, step: p.step, total: p.total, title: p.title,
                                    message: "更新没有跑完就中断了（第 \(p.step) 步：\(p.title)），详情见日志",
                                    time: p.time)
                   : p, announce: false)
        }
    }

    private func startPolling() {
        progressTimer?.invalidate()
        // 较旧的编译器（Command Line Tools 自带的 Swift 6.2 以前的版本）不许把 weak var 捕获进
        // 并发执行的 Task，先在同步作用域取出强引用再用（同 SystemMonitor、MLXServerController）
        progressTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let strongSelf = self else { return }
            Task { @MainActor in strongSelf.pollProgress() }
        }
    }

    private func pollProgress() {
        // 早于本应用发起更新的是上一次的结果，脚本还没来得及写第一步
        guard let p = UpdateProgress.read(), p.time >= launchedAt.addingTimeInterval(-1) else { return }
        if p.state == .running {
            if p != progress { progress = p }
            if !p.alive && p.pid > 0 {
                finish(UpdateProgress(state: .failed, step: p.step, total: p.total, title: p.title,
                                      message: "更新脚本意外退出（第 \(p.step) 步：\(p.title)），详情见日志"))
            }
        } else {
            finish(p)
        }
    }

    /// 更新有了结果。announce：失败时发系统通知（启动时补显示上一次的结果不发）
    private func finish(_ p: UpdateProgress, announce: Bool = true) {
        progressTimer?.invalidate()
        progressTimer = nil
        updating = false
        progress = p
        switch p.state {
        case .failed:
            log.log(.error, "更新失败：\(p.message)", detail: "日志: \(Self.logPath)")
            if announce { Notifier.post("Axis Model 更新失败", p.message) }
        case .done:
            log.log(.success, p.message)
            behind = 0
            summary = []
        case .running:
            break
        }
    }

    /// 关掉面板上的更新结果
    func dismiss() {
        if let p = progress {
            UserDefaults.standard.set(p.time.timeIntervalSince1970, forKey: Self.dismissedKey)
        }
        progress = nil
    }

    func openLog() {
        NSWorkspace.shared.open(URL(fileURLWithPath: Self.logPath))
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

    /// 跑 update.sh。当普通子进程跑就行：脚本中途结束本应用时它不会被一起收掉（实测），
    /// 本应用还在时也能直接知道它退出了。force：失败后重试用——上次可能已经拉到最新、
    /// 卡在编译或重启上，不带 --force 脚本会说「已是最新」直接结束，剩下的步骤永远补不上
    func update(force: Bool = false) {
        guard available, !updating else { return }
        updating = true
        error = nil
        launchedAt = Date()
        progress = UpdateProgress(state: .running, step: 0, total: 5, title: "启动更新脚本")
        let repo = Self.repoDir
        let script = repo + "/update.sh"
        if FileManager.default.isExecutableFile(atPath: script) {
            launch(script, args: force ? ["--force"] : [])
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
                    self.fail("git pull 失败：" + Self.firstLine(r.output))
                    return
                }
                guard FileManager.default.isExecutableFile(atPath: script) else {
                    self.fail("拉取后仍没有 update.sh，请手工在仓库目录运行 ./install.sh")
                    return
                }
                self.launch(script, args: ["--force"])
            }
        }
    }

    /// 脚本还没跑起来就失败了（它不会写进度文件）
    private func fail(_ message: String) {
        finish(UpdateProgress(state: .failed, step: 0, total: 5, title: "启动更新脚本", message: message))
    }

    private func launch(_ script: String, args: [String]) {
        try? FileManager.default.createDirectory(atPath: Target.logDir, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: Self.logPath) {
            FileManager.default.createFile(atPath: Self.logPath, contents: nil)
        }
        guard let out = FileHandle(forWritingAtPath: Self.logPath) else {
            fail("无法写更新日志 \(Self.logPath)")
            return
        }
        out.seekToEndOfFile()
        log.log(.info, "开始更新，服务与本应用会重启", detail: "日志: \(Self.logPath)")

        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/bash")
        p.arguments = [script] + args
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = out
        p.standardError = out
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        p.environment = env
        // 本应用还在时脚本就退出了：结果多半已写进进度文件；没写（被杀、崩溃）就按失败算
        p.terminationHandler = { proc in
            let code = proc.terminationStatus
            Task { @MainActor [weak self] in self?.scriptExited(code) }
        }
        do {
            try p.run()
            startPolling()
        } catch {
            fail("无法启动更新脚本：\(error.localizedDescription)")
        }
        try? out.close()
    }

    private func scriptExited(_ code: Int32) {
        guard updating else { return }
        if let p = UpdateProgress.read(), p.state != .running, p.time >= launchedAt.addingTimeInterval(-1) {
            finish(p)
        } else {
            finish(UpdateProgress(state: .failed, step: progress?.step ?? 0, total: 5,
                                  title: progress?.title ?? "",
                                  message: "更新脚本意外退出（退出码 \(code)），详情见日志"))
        }
    }
}
