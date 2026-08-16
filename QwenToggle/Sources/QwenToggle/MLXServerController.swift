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
            Task { @MainActor in self?.poll() }
        }
    }

    // MARK: - 启停

    func start() {
        guard !running, !starting else { return }
        starting = true
        lastError = nil
        startedAt = Date()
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
        log.log(.info, "停止 MLX 推理服务")
        process?.terminate()
        process = nil
        running = false
        starting = false
        // 兜底：外部启动的实例用端口杀
        killByPort()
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
                    }
                    self.starting = false
                }
                self.wasRunning = ok
                self.running = ok
                if let s { self.stats = s }
                if let c, c != self.config { self.config = c }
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
