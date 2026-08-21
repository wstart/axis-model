import Foundation
import SwiftUI

/// 管理自建 MLX 推理服务（启停 + 统计 + 参数）
@MainActor
final class MLXServerController: ObservableObject {

    @Published var running = false          // 进程活着且 /health 通
    @Published var starting = false
    @Published var stats = ServerStats()
    @Published var config = SamplingConfig()
    @Published var contexts: [RequestSummary] = []
    @Published var lastError: String?
    @Published var modelLoadSeconds: Double?
    @Published var models: [AvailableModel] = []
    @Published var currentModel: String = ""
    @Published var switching = false
    @Published var download = DownloadState()

    private var process: Process?
    private var timer: Timer?
    private let log = LogStore.shared
    private var startedAt: Date?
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
        guard !running, !starting else { return }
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

        log.log(.info, "启动 MLX 推理服务…",
                detail: "模型: \(Target.modelPath)\n端口: \(Target.port)")

        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        p.arguments = [
            "python3", "server.py",
            "--model", Target.modelPath,
            "--model-id", Target.identifier,
            "--port", String(Target.port),
            "--context-dir", Target.contextDir,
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
            starting = false
            Task.detached(priority: .userInitiated) {
                await MainActor.run { _ = self.launchctl(["unload", Self.plistPath]) }
                await MainActor.run { self.running = false }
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
            let ok = ServerAPI.health()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.running = ok
                self.wasRunning = ok
                if ok { self.log.log(.info, "检测到 MLX 服务已在运行") }
            }
        }
    }

    private func poll() {
        Task.detached(priority: .utility) {
            let ok = ServerAPI.health()
            let s = ok ? ServerAPI.stats() : nil
            let c = ok ? ServerAPI.config() : nil
            await MainActor.run { [weak self] in
                guard let self else { return }
                if ok && !self.wasRunning {
                    if let t = self.startedAt {
                        self.modelLoadSeconds = Date().timeIntervalSince(t)
                        self.log.log(.success,
                            String(format: "MLX 服务就绪，耗时 %.1f 秒", self.modelLoadSeconds ?? 0))
                    } else {
                        // 非用户发起的重启（launchd 拉起、手动 kickstart）此前不记日志，
                        // 于是中断时那句报错永远停在日志末尾，看起来像一直没恢复。
                        self.log.log(.success, "服务已恢复")
                    }
                    self.starting = false
                } else if !ok && self.wasRunning {
                    self.log.log(.warn, "服务连接中断", detail: "正在重启或已停止，恢复后会自动接上")
                }
                self.wasRunning = ok
                self.running = ok
                if let s { self.stats = s }
                if let c, c != self.config { self.config = c }
                if self.models.isEmpty && ok { self.refreshModels() }
                if ok { self.pollDownload() }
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
        log.log(.info, "开始下载 \(repo)", detail: "走 hf-mirror.com + aria2c 多线程")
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
