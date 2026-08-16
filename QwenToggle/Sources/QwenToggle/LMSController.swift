import Foundation
import Darwin
import SwiftUI

/// 目标模型的固定配置。换模型只需改这里。
enum Target {
    static let modelKey = "qwen3.8-27b-oq4"
    static let identifier = "qwen38"
    static let displayName = "Qwen3.8 27B (MLX oQ4)"
    /// 加载参数：MLX 的 KV cache 动态分配，不必限制上下文
    static let loadArgs = ["--gpu", "max", "--parallel", "4"]
}

/// lms 命令的执行结果
struct CmdResult: Sendable {
    let code: Int32
    let output: String
    var ok: Bool { code == 0 }
}

/// 一个正连着推理端口的客户端
struct ClientInfo: Identifiable, Sendable, Equatable {
    let id: Int32          // pid
    let rawName: String    // lsof 报的进程名
    let display: String    // 美化后的名字
    let conns: Int         // 连接数
}

@MainActor
final class LMSController: ObservableObject {

    @Published var serverOn = false
    @Published var modelLoaded = false
    @Published var modelStatus = ""       // IDLE / GENERATING / PROCESSINGPROMPT
    @Published var modelSize = ""
    @Published var contextLen = ""
    @Published var busy = false
    @Published var busyLabel = ""
    @Published var lastError: String?
    @Published var wiredGB: Double = 0
    @Published var totalGB: Double = 0
    @Published var reachable = false      // API 端点是否可用
    @Published var clients: [ClientInfo] = []   // 谁在连推理端口

    private var timer: Timer?

    // MARK: - 生命周期

    func start() {
        totalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1e9
        refresh()
        timer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh() }
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    // MARK: - 状态刷新

    func refresh() {
        guard !busy else { return }   // 操作进行中不打断
        wiredGB = Self.wiredMemoryGB()

        Task.detached(priority: .utility) {
            let status = Self.run(["status"])
            let ps = Self.run(["ps"])
            let info = Self.parse(status: status.output, ps: ps.output)
            let clients = Self.detectClients()
            await MainActor.run { [weak self] in
                guard let self, !self.busy else { return }
                self.serverOn = info.serverOn
                self.modelLoaded = info.loaded
                self.modelStatus = info.status
                self.modelSize = info.size
                self.contextLen = info.context
                self.reachable = info.serverOn
                if self.clients != clients { self.clients = clients }
            }
        }
    }

    // MARK: - 操作

    func toggleModel() {
        let shouldLoad = !modelLoaded
        busy = true
        busyLabel = shouldLoad ? "加载中…" : "卸载中…"
        lastError = nil

        Task.detached(priority: .userInitiated) {
            let r: CmdResult
            if shouldLoad {
                var args = ["load", Target.modelKey]
                args += Target.loadArgs
                args += ["--identifier", Target.identifier, "-y"]
                r = Self.run(args)
            } else {
                r = Self.run(["unload", Target.identifier])
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.busy = false
                self.busyLabel = ""
                if !r.ok { self.lastError = Self.firstMeaningfulLine(r.output) }
                self.refresh()
            }
        }
    }

    func toggleServer() {
        let shouldStart = !serverOn
        busy = true
        busyLabel = shouldStart ? "启动服务…" : "停止服务…"
        lastError = nil

        Task.detached(priority: .userInitiated) {
            let r = Self.run(["server", shouldStart ? "start" : "stop"])
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.busy = false
                self.busyLabel = ""
                if !r.ok { self.lastError = Self.firstMeaningfulLine(r.output) }
                self.refresh()
            }
        }
    }

    // MARK: - 底层调用

    nonisolated static var lmsPath: String {
        let home = NSHomeDirectory()
        let candidates = [
            "\(home)/.cache/lm-studio/bin/lms",
            "\(home)/.lmstudio/bin/lms",
            "/usr/local/bin/lms",
            "/opt/homebrew/bin/lms"
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
            ?? candidates[0]
    }

    nonisolated static func run(_ args: [String]) -> CmdResult {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: lmsPath)
        p.arguments = args
        // 继承一个干净的 PATH，避免 GUI 环境下找不到依赖
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
        p.environment = env

        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe

        do { try p.run() } catch {
            return CmdResult(code: -1, output: "无法执行 lms：\(error.localizedDescription)")
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        let raw = String(data: data, encoding: .utf8) ?? ""
        return CmdResult(code: p.terminationStatus, output: stripANSI(raw))
    }

    /// 去掉 ANSI 转义序列与回车，lms 的输出带进度动画
    nonisolated static func stripANSI(_ s: String) -> String {
        var out = s.replacingOccurrences(of: "\r", with: "\n")
        // CSI 序列
        out = out.replacingOccurrences(
            of: "\u{1B}\\[[0-9;?]*[a-zA-Z]",
            with: "",
            options: .regularExpression
        )
        return out
    }

    nonisolated static func firstMeaningfulLine(_ s: String) -> String {
        for line in s.split(separator: "\n") {
            let t = line.trimmingCharacters(in: .whitespaces)
            if !t.isEmpty && !t.hasPrefix("Loading") { return String(t.prefix(160)) }
        }
        return "未知错误"
    }

    // MARK: - 输出解析

    struct Parsed: Sendable {
        var serverOn = false
        var loaded = false
        var status = ""
        var size = ""
        var context = ""
    }

    nonisolated static func parse(status: String, ps: String) -> Parsed {
        var r = Parsed()
        // "Server: ON (port: 1234)"
        if let line = status.split(separator: "\n").first(where: { $0.contains("Server:") }) {
            r.serverOn = line.uppercased().contains("ON")
        }
        // ps 行：IDENTIFIER MODEL STATUS SIZE CONTEXT PARALLEL DEVICE TTL
        for line in ps.split(separator: "\n") {
            let cols = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
                .map(String.init).filter { !$0.isEmpty }
            guard cols.count >= 5, cols[0] == Target.identifier else { continue }
            r.loaded = true
            r.status = cols[2]
            r.size = cols.count > 4 ? "\(cols[3]) \(cols[4])" : ""   // "16.68 GB"
            if cols.count > 5 { r.context = cols[5] }
            break
        }
        return r
    }

    // MARK: - 客户端探测

    /// 谁正连着推理端口。用 lsof 找出向 :1234 发起连接的进程（排除 LM Studio 自身的监听侧）。
    nonisolated static func detectClients() -> [ClientInfo] {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
        // +c 0 显示完整进程名，否则会被截断成 "LM\x20Stu"
        p.arguments = ["-nP", "+c", "0", "-i", "TCP:1234"]
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
        p.environment = env

        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return [] }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard let out = String(data: data, encoding: .utf8) else { return [] }

        // 聚合：同一进程可能开多条连接
        var agg: [Int32: (name: String, count: Int)] = [:]
        for line in out.split(separator: "\n").dropFirst() {
            guard line.contains("ESTABLISHED") else { continue }
            // NAME 形如 127.0.0.1:58886->127.0.0.1:1234
            // 只要"发起方"：箭头右侧是 :1234
            guard let arrow = line.range(of: "->") else { continue }
            let dest = line[arrow.upperBound...]
            guard dest.contains(":1234") else { continue }

            let cols = line.split(separator: " ", omittingEmptySubsequences: true)
            guard cols.count >= 2, let pid = Int32(cols[1]) else { continue }
            let name = String(cols[0])
            agg[pid, default: (name, 0)].count += 1
        }

        return agg.map { pid, v in
            ClientInfo(id: pid, rawName: v.name,
                       display: prettify(v.name), conns: v.count)
        }
        .sorted { $0.id < $1.id }
    }

    /// 把进程名翻译成人看得懂的标签
    nonisolated static func prettify(_ raw: String) -> String {
        let n = raw.lowercased()
        if n == "claude" || n.hasPrefix("claude") { return "Claude Code" }
        if n.hasPrefix("python") { return "Python 脚本" }
        if n.contains("node") { return "Node 程序" }
        if n.contains("curl") { return "curl" }
        if n.contains("lm studio") || n.contains("lmstudio") { return "LM Studio" }
        if n.contains("code") { return "VS Code" }
        return raw
    }

    // MARK: - 内存

    nonisolated static func wiredMemoryGB() -> Double {
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size
        )
        let kr = withUnsafeMutablePointer(to: &stats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }

        // 不能直接读全局的 vm_kernel_page_size（Swift 6 并发检查），改为查询
        var pageSize: vm_size_t = 4096
        if host_page_size(mach_host_self(), &pageSize) != KERN_SUCCESS {
            pageSize = 16384   // Apple Silicon 默认
        }
        return Double(stats.wire_count) * Double(pageSize) / 1e9
    }
}
