import Foundation
import SwiftUI

/// 管理自建 MLX 推理服务（启停 + 统计 + 参数）
@MainActor
final class MLXServerController: ObservableObject {

    @Published var running = false          // 模型已加载，/health 回 ok
    @Published var standby = false          // 服务在跑但没有模型（加载失败或还没下载）
    @Published var loadError = ""           // 待命原因，来自 /health 的 error
    @Published var starting = false
    @Published var stopping = false         // 已发 unload，等进程写完缓存真正退出
    @Published var stats = ServerStats()
    @Published var config = SamplingConfig()
    @Published var contexts: [RequestSummary] = []
    @Published var lastError: String?
    @Published var modelLoadSeconds: Double?
    @Published var models: [AvailableModel] = []
    @Published var currentModel: String = ""
    @Published var switching = false
    @Published var download = DownloadState()

    /// 菜单栏图标与面板圆点共用的一个状态，四态各配一种颜色，
    /// 让「服务到底在不在跑」不用点开菜单就能看出来。
    enum State { case running, transition, standby, stopped }
    var state: State {
        if starting || stopping { return .transition }
        if running { return .running }
        if standby { return .standby }
        return .stopped
    }

    private var process: Process?
    private var timer: Timer?
    private let log = LogStore.shared
    private var startedAt: Date?
    private var stopRequestedAt: Date?
    private var wasRunning = false

    init() {
        Task { @MainActor in self.begin() }
    }

    private func begin() {
        // 可能上次的服务还在跑，先探一下
        probeOnce()
        timer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let strongSelf = self else { return }
            Task { @MainActor in strongSelf.poll() }
        }
    }

    // MARK: - 启停

    /// 服务由 launchd 托管（KeepAlive），直接 kill 会被立刻拉起，
    /// 所以启停必须走 launchctl，否则按钮看起来「没反应」。
    static let plistPath = "\(NSHomeDirectory())/Library/LaunchAgents/com.local.mlxserver.plist"

    private var managedByLaunchd: Bool {
        FileManager.default.fileExists(atPath: Self.plistPath)
    }

    @discardableResult
    private func launchctl(_ args: [String]) -> Bool {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        p.arguments = args
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return false }
        p.waitUntilExit()
        return p.terminationStatus == 0
    }

    func start() {
        guard !running, !starting, !stopping else { return }
        starting = true
        lastError = nil
        startedAt = Date()

        if managedByLaunchd {
            log.log(.info, "通过 launchctl 启动服务…", detail: Self.plistPath)
            Task.detached(priority: .userInitiated) {
                let ok = await MainActor.run { self.launchctl(["load", Self.plistPath]) }
                if !ok {
                    await MainActor.run {
                        // 已经加载过时 load 会失败，用 kickstart 拉起
                        _ = self.launchctl(["kickstart", "-k", "gui/\(getuid())/com.local.mlxserver"])
                    }
                }
            }
            return
        }

        // 没有 LaunchAgent 说明没跑过 install.sh，只能靠 defaults 里的路径直接拉起。
        // 不指定模型，以待命模式起，用户在面板里选一个即可。
        guard !Target.serverDir.isEmpty,
              FileManager.default.fileExists(atPath: Target.serverDir + "/server.py") else {
            starting = false
            lastError = "找不到服务代码目录，请先运行仓库里的 install.sh"
            log.log(.error, lastError!, detail: "serverDir = \(Target.serverDir)")
            return
        }
        log.log(.info, "直接启动 MLX 推理服务（未配置 launchd）…",
                detail: "目录: \(Target.serverDir)\n端口: \(Target.port)")

        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        p.arguments = [
            Target.python, "server.py",
            "--model", Target.modelRoot + "/PLACEHOLDER",
            "--model-id", "local",
            "--port", String(Target.port),
            "--context-dir", Target.contextDir,
            "--cache-dir", Target.cacheDir,
            "--model-root", Target.modelRoot,
        ]
        p.currentDirectoryURL = URL(fileURLWithPath: Target.serverDir)
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "\(NSHomeDirectory())/.pyenv/shims:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        env["PYTHONUNBUFFERED"] = "1"
        p.environment = env

        // 服务端 stdout 直接进日志，能看到每次请求的 token 统计
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            guard !d.isEmpty, let s = String(data: d, encoding: .utf8) else { return }
            Task { @MainActor in
                for line in s.split(separator: "\n") {
                    let t = line.trimmingCharacters(in: .whitespaces)
                    guard !t.isEmpty else { continue }
                    if t.contains("[请求]") {
                        LogStore.shared.log(.info, "服务 " + t)
                    } else if t.lowercased().contains("error") || t.contains("Traceback") {
                        LogStore.shared.log(.error, "服务 " + t)
                    } else if t.contains("[就绪]") || t.contains("[启动]") || t.contains("[配置]") {
                        LogStore.shared.log(.success, "服务 " + t)
                    }
                }
            }
        }

        p.terminationHandler = { _ in
            Task { @MainActor in
                self.process = nil
                if self.running || self.starting {
                    self.log.log(.warn, "MLX 服务已退出")
                }
                self.running = false
                self.starting = false
            }
        }

        do {
            try p.run()
            process = p
        } catch {
            starting = false
            lastError = "启动失败：\(error.localizedDescription)"
            log.log(.error, lastError!)
        }
    }

    func stop() {
        if managedByLaunchd {
            log.log(.info, "通过 launchctl 停止服务（缓存会先写盘，可能要几十秒）")
            // 进程要先把缓存写盘才退出，这段时间算过渡态（图标橙色），
            // 等 poll 探到真正断开再落定为已停止，别让面板抢先显示「已停止」
            guard !stopping else { return }
            stopping = true
            stopRequestedAt = Date()
            starting = false
            startedAt = nil
            Task.detached(priority: .userInitiated) {
                let ok = await MainActor.run { self.launchctl(["unload", Self.plistPath]) }
                if !ok {
                    await MainActor.run {
                        self.stopping = false
                        self.log.log(.error, "launchctl unload 失败，服务仍在运行")
                    }
                }
            }
            return
        }
        log.log(.info, "停止 MLX 推理服务")
        process?.terminate()
        process = nil
        running = false
        starting = false
        killByPort()
    }

    /// 手动把当前前缀缓存写盘，不用停服务
    func saveCache() {
        log.log(.info, "保存前缀缓存…")
        Task.detached(priority: .userInitiated) {
            let ok = ServerAPI.saveCache()
            await MainActor.run { [weak self] in
                self?.log.log(ok ? .success : .warn,
                              ok ? "前缀缓存已写盘" : "保存失败（服务可能未运行）")
            }
        }
    }

    private func killByPort() {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = ["-c", "lsof -ti tcp:\(Target.port) -sTCP:LISTEN | xargs -r kill 2>/dev/null"]
        try? p.run()
    }

    func restart() {
        stop()
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { self.start() }
    }

    // MARK: - 轮询

    private var lastDownloadStatus = ""

    private func pollDownload() {
        Task.detached(priority: .utility) {
            let d = ServerAPI.hubStatus()
            await MainActor.run { [weak self] in
                guard let self else { return }
                if self.download != d { self.download = d }
                // 状态跃迁时记一笔，下载完自动刷新可用模型列表
                if d.status != self.lastDownloadStatus {
                    if d.status == "running" { self.downloadDismissed = false }
                    if d.status == "done" {
                        self.log.log(.success, "下载完成：\(d.repo)")
                        self.refreshModels()
                    } else if d.status == "stopped" && !self.lastDownloadStatus.isEmpty {
                        self.log.log(.warn, "下载已停止：\(d.repo)（断点保留）")
                        self.refreshModels()
                    }
                    self.lastDownloadStatus = d.status
                }
            }
        }
    }

    private func probeOnce() {
        Task.detached(priority: .utility) {
            let h = ServerAPI.health()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.apply(h)
                self.wasRunning = h.ready
                if h.ready { self.log.log(.info, "检测到 MLX 服务已在运行") }
                else if h.reachable { self.log.log(.info, "检测到 MLX 服务在待命（未加载模型）") }
            }
        }
    }

    /// 把 /health 结果落到三个发布属性上
    private func apply(_ h: ServerAPI.Health) {
        running = h.ready
        standby = !h.ready && h.reachable
        if case .standby(let e) = h { loadError = e } else { loadError = "" }
    }

    private func poll() {
        Task.detached(priority: .utility) {
            let h = ServerAPI.health()
            let ok = h.ready
            let s = ok ? ServerAPI.stats() : nil
            let c = ok ? ServerAPI.config() : nil
            await MainActor.run { [weak self] in
                guard let self else { return }
                let wasStandby = self.standby
                if ok && !self.wasRunning {
                    let model = { if case .ok(let m) = h { return m } else { return "" } }()
                    if let t = self.startedAt {
                        self.modelLoadSeconds = Date().timeIntervalSince(t)
                        self.log.log(.success,
                            String(format: "MLX 服务就绪，耗时 %.1f 秒", self.modelLoadSeconds ?? 0))
                        Notifier.post("Axis Model 已启动",
                                      String(format: "%@ · 加载耗时 %.0f 秒", model, self.modelLoadSeconds ?? 0))
                    } else {
                        // 非用户发起的重启（launchd 拉起、手动 kickstart）此前不记日志，
                        // 于是中断时那句报错永远停在日志末尾，看起来像一直没恢复。
                        self.log.log(.success, "服务已恢复")
                        Notifier.post("Axis Model 已就绪", model)
                    }
                    self.starting = false
                    self.startedAt = nil
                } else if !ok && self.wasRunning {
                    if h.reachable {
                        self.log.log(.warn, "模型已卸载，服务转入待命", detail: self.loadError)
                    } else if self.stopping {
                        self.stopping = false
                        self.log.log(.success, "服务已停止")
                        Notifier.post("Axis Model 已停止", "推理服务已退出，缓存已写盘")
                    } else {
                        self.log.log(.warn, "服务连接中断", detail: "正在重启或已停止，恢复后会自动接上")
                        Notifier.post("Axis Model 连接中断", "服务已退出或正在重启，恢复后会自动接上")
                    }
                    self.starting = false
                }
                // 用户点了启动，但模型加载失败进了待命：spinner 不能一直转
                if h.reachable && !ok && self.starting {
                    self.starting = false
                    self.startedAt = nil
                    self.log.log(.error, "模型加载失败，服务待命中", detail: {
                        if case .standby(let e) = h { return e } else { return nil }
                    }())
                    Notifier.post("Axis Model 待命中", "模型加载失败，请在面板里换一个模型")
                }
                if h.reachable && !ok && !wasStandby && !self.wasRunning && !self.starting {
                    Notifier.post("Axis Model 待命中", "服务已启动但没有模型，可在「模型库」下载")
                }
                if ok && self.stopping,
                   let t = self.stopRequestedAt, Date().timeIntervalSince(t) > 300 {
                    // 缓存写盘最多给 300 秒（与 plist 的 ExitTimeOut 一致）。超过还在
                    // 正常应答，多半是 launchd 没接管这个进程（比如手工起的），
                    // 停不掉就把状态还回去，别让按钮一直转圈
                    self.stopping = false
                    self.log.log(.error, "停止超时，服务仍在运行（可能不是 launchd 起的）")
                }
                self.wasRunning = ok
                self.apply(h)
                if let s { self.stats = s }
                if let c, c != self.config { self.config = c }
                // 待命态也要刷：下载第一个模型、切换模型全靠管理接口，它们此时照常可用
                if self.models.isEmpty && h.reachable { self.refreshModels() }
                if h.reachable { self.pollDownload() }
            }
        }
    }

    /// 终态横幅被用户收起。新下载一开始会自动复位。
    @Published var downloadDismissed = false

    /// 主面板要不要显示下载横幅
    var showDownload: Bool { download.active && !downloadDismissed }

    func dismissDownload() { downloadDismissed = true }

    func startDownload(_ repo: String) {
        downloadDismissed = false
        log.log(.info, "开始下载 \(repo)", detail: "优先走 ModelScope，其余走 hf-mirror.com，aria2c 多线程")
        Task.detached(priority: .userInitiated) {
            let msg = ServerAPI.hubDownload(repo)
            await MainActor.run { [weak self] in self?.log.log(.info, msg) }
        }
    }

    func stopDownload() {
        Task.detached(priority: .userInitiated) {
            let msg = ServerAPI.hubStop()
            await MainActor.run { [weak self] in self?.log.log(.warn, msg) }
        }
    }

    /// 从任意目录加载模型（先校验再切换）
    func loadFromPath(_ path: String, completion: @escaping (String) -> Void) {
        guard !switching else { completion("正在切换中，请稍候"); return }
        switching = true
        log.log(.info, "检查模型目录", detail: path)
        Task.detached(priority: .userInitiated) {
            let info = ServerAPI.inspectDir(path)
            if !info.ok {
                let msg = info.error ?? "无法识别为 MLX 模型"
                await MainActor.run { [weak self] in
                    self?.switching = false
                    self?.log.log(.error, "目录不可用：\(msg)", detail: path)
                    completion(msg)
                }
                return
            }
            await MainActor.run { [weak self] in
                self?.log.log(.info,
                    String(format: "加载 %@（%.1f GB · %@ · %@）",
                           info.id, info.sizeGB, info.quant, info.moe))
            }
            let r = ServerAPI.switchToPath(info.path, id: info.id)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.switching = false
                let ok = !r.contains("失败") && !r.contains("超时")
                self.log.log(ok ? .success : .error, r)
                self.refreshModels()
                completion(r)
            }
        }
    }

    func refreshModels() {
        Task.detached(priority: .utility) {
            let (cur, list) = ServerAPI.availableModels()
            await MainActor.run { [weak self] in
                self?.currentModel = cur
                if self?.models != list { self?.models = list }
            }
        }
    }

    /// 手工切换模型。缓存会清空，首次请求需重建。
    func switchTo(_ m: AvailableModel) {
        guard !switching else { return }
        switching = true
        log.log(.info, "切换模型 → \(ServerPanel.shortModelName(m.id))",
                detail: "\(m.path)\n约 \(String(format: "%.1f", m.sizeGB)) GB；切换后缓存清空，首次请求需重建")
        Task.detached(priority: .userInitiated) {
            let msg = ServerAPI.switchModel(m)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.switching = false
                let ok = !msg.contains("失败") && !msg.contains("超时")
                self.log.log(ok ? .success : .error, msg)
                self.refreshModels()
            }
        }
    }

    func refreshContexts() {
        Task.detached(priority: .utility) {
            let list = ServerAPI.contexts()
            await MainActor.run { [weak self] in self?.contexts = list }
        }
    }

    // MARK: - 参数

    func apply(_ new: SamplingConfig) {
        let old = config
        config = new
        Task.detached(priority: .userInitiated) {
            let changed = ServerAPI.updateConfig(new)
            await MainActor.run { [weak self] in
                guard let self else { return }
                if changed.isEmpty && new != old {
                    self.log.log(.warn, "参数未生效，服务可能未运行")
                } else if !changed.isEmpty {
                    self.log.log(.success, "参数已更新", detail: changed.joined(separator: "\n"))
                }
            }
        }
    }

    func clearCache() {
        Task.detached(priority: .userInitiated) {
            let ok = ServerAPI.clearCache()
            await MainActor.run { [weak self] in
                self?.log.log(ok ? .success : .warn, ok ? "前缀缓存已清空" : "清空缓存失败")
            }
        }
    }
}
