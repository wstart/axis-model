import Foundation
import Darwin
import SwiftUI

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

/// lms 命令的执行结果
struct CmdResult: Sendable {
    let code: Int32
    let output: String
    var ok: Bool { code == 0 }
}

/// LM Studio 里的一个模型，取自 lms ls / ps 的 --json 输出
struct LMSModel: Identifiable, Sendable, Equatable {
    let key: String          // modelKey，加载用
    let name: String         // displayName
    let sizeGB: Double
    // 以下只有已加载的模型才有
    let identifier: String   // API 里的模型名，卸载用；由 LM Studio 分配
    let status: String       // IDLE / GENERATING / PROCESSINGPROMPT
    let context: Int
    var id: String { identifier.isEmpty ? key : identifier }
    var sizeText: String { String(format: "%.1fGB", sizeGB) }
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
    @Published var loaded: [LMSModel] = []      // lms ps
    @Published var available: [LMSModel] = []   // lms ls：LM Studio 里有什么就列什么
    @Published var modelStatus = ""       // 任一模型在忙就算忙：IDLE / GENERATING / PROCESSINGPROMPT
    @Published var busy = false
    @Published var busyLabel = ""
    @Published var lastError: String?
    @Published var wiredGB: Double = 0
    @Published var totalGB: Double = 0
    @Published var reachable = false      // API 端点是否可用
    @Published var clients: [ClientInfo] = []   // 谁在连推理端口

    var modelLoaded: Bool { !loaded.isEmpty }

    let log = LogStore.shared
    private var timer: Timer?
    /// 用于检测变化、只在变化时记日志
    private var lastServerOn: Bool?
    private var lastLoaded: [String]?
    private var lastStatus = ""
    private var opStart: Date?
    private var refreshing = false
    private var lmStudioWasRunning = false

    /// LM Studio 没在运行时不调用 lms：lms 会把它以服务方式拉起来，每 3 秒一次的
    /// 轮询等于让 LM Studio 常驻后台（白占约 290 MB），哪怕用户从没打算用它
    static var lmStudioRunning: Bool {
        !NSRunningApplication.runningApplications(withBundleIdentifier: "ai.elementlabs.lmstudio").isEmpty
    }

    // MARK: - 生命周期

    private var started = false

    init() {
        // MenuBarExtra 的 onAppear 只在菜单被点开时触发，
        // 不能依赖它启动轮询，否则不点菜单就完全不工作。
        Task { @MainActor in self.start() }
    }

    func start() {
        guard !started else { return }   // MenuBarExtra 的 onAppear 会重复触发
        started = true
        totalGB = ServerAPI.physicalGiB
        log.log(.info, "应用启动", detail: "lms: \(Self.lmsPath)")
        refresh()    // LM Studio 在运行时，首轮刷新会顺带取一次可加载的模型
        // Swift 5.9 严格并发下，闭包内不能再捕获 weak var 送进并发上下文，
        // 先在同步作用域取出强引用再用。
        timer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { [weak self] _ in
            guard let strongSelf = self else { return }
            Task { @MainActor in strongSelf.refresh() }
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    // MARK: - 状态刷新

    func refresh() {
        guard !busy else { return }   // 操作进行中不打断
        guard !refreshing else { return }   // 上一轮还没回来（lms 慢）就不再叠一轮
        refreshing = true
        wiredGB = Self.wiredMemoryGB()
        let lmStudioUp = Self.lmStudioRunning
        // LM Studio 刚起来（用户自己打开，或点了「启动」）时取一次可加载的模型
        if lmStudioUp && !lmStudioWasRunning { refreshAvailable() }
        lmStudioWasRunning = lmStudioUp

        Task.detached(priority: .utility) {
            let info = lmStudioUp
                ? Self.parse(status: Self.run(["status"]).output, ps: Self.run(["ps", "--json"]).output)
                : Parsed()
            let clients = Self.detectClients()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.refreshing = false
                guard !self.busy else { return }
                self.applyState(info, clients: clients)
            }
        }
    }

    /// 可加载的模型很少变，不跟着 3 秒轮询跑：LM Studio 起来时取一次，菜单里可手动刷新
    func refreshAvailable() {
        Task.detached(priority: .utility) {
            let models = Self.models(Self.run(["ls", "--json"]).output)
            await MainActor.run { [weak self] in self?.available = models }
        }
    }

    /// 应用轮询结果，并把「变化」写进日志（避免每 3 秒刷屏）
    private func applyState(_ info: Parsed, clients newClients: [ClientInfo]) {
        if lastServerOn != info.serverOn {
            if lastServerOn != nil {
                log.log(info.serverOn ? .success : .warn,
                        info.serverOn ? "LM Studio 服务已启动" : "LM Studio 服务已停止")
            } else {
                log.log(.info, "服务状态：\(info.serverOn ? "运行中" : "已停止")")
            }
            lastServerOn = info.serverOn
        }

        let ids = info.loaded.map(\.id)
        if lastLoaded != ids {
            if let old = lastLoaded {
                for m in info.loaded where !old.contains(m.id) {
                    log.log(.success, "模型已加载：\(m.name) (\(m.sizeText))")
                }
                for id in old where !ids.contains(id) {
                    log.log(.info, "模型已卸载：\(id)")
                }
            } else {
                for m in info.loaded {
                    log.log(.info, "模型在线：\(m.name) (\(m.sizeText))")
                }
            }
            lastLoaded = ids
        }

        let status = info.loaded.map(\.status).first { $0 != "IDLE" }
            ?? (info.loaded.isEmpty ? "" : "IDLE")
        if !info.loaded.isEmpty, lastStatus != status, !status.isEmpty {
            let label: String
            switch status {
            case "GENERATING":        label = "开始生成"
            case "PROCESSINGPROMPT":  label = "开始处理提示（prefill）"
            case "IDLE":              label = "回到空闲"
            default:                  label = "状态：\(status)"
            }
            log.log(.info, label)
            lastStatus = status
        }

        // 客户端接入/断开
        if clients != newClients {
            let oldIDs = Set(clients.map(\.id))
            let newIDs = Set(newClients.map(\.id))
            for c in newClients where !oldIDs.contains(c.id) {
                log.log(.info, "客户端接入：\(c.display) (PID \(c.id))")
            }
            for c in clients where !newIDs.contains(c.id) {
                log.log(.info, "客户端断开：\(c.display) (PID \(c.id))")
            }
            clients = newClients
        }

        serverOn = info.serverOn
        loaded = info.loaded
        modelStatus = status
        reachable = info.serverOn
    }

    // MARK: - 操作

    /// 加载参数和 API 里的模型名都交给 LM Studio：用户在它界面里给模型设的默认值照常生效
    func load(_ m: LMSModel) {
        perform(["load", m.key, "-y"], verb: "加载", timeout: 300)   // 几十 GB 的模型本来就要加载一阵
    }

    func unload(_ m: LMSModel) {
        perform(["unload", m.id], verb: "卸载", timeout: 30)
    }

    private func perform(_ args: [String], verb: String, timeout: TimeInterval) {
        busy = true
        busyLabel = "\(verb)中…"
        lastError = nil
        opStart = Date()

        log.log(.info, "开始\(verb)模型…",
                detail: "lms " + args.joined(separator: " "))

        Task.detached(priority: .userInitiated) {
            let r = Self.run(args, timeout: timeout)
            await MainActor.run { [weak self] in
                guard let self else { return }
                let secs = self.opStart.map { Date().timeIntervalSince($0) } ?? 0
                self.busy = false
                self.busyLabel = ""
                if r.ok {
                    self.log.log(.success,
                                 String(format: "%@完成，耗时 %.1f 秒", verb, secs),
                                 detail: Self.trimOutput(r.output))
                } else {
                    let msg = Self.firstMeaningfulLine(r.output)
                    self.lastError = msg
                    self.log.log(.error,
                                 "\(verb)失败：\(msg)",
                                 detail: Self.trimOutput(r.output))
                }
                self.refresh()
            }
        }
    }

    func toggleServer() {
        let shouldStart = !serverOn
        busy = true
        busyLabel = shouldStart ? "启动服务…" : "停止服务…"
        lastError = nil
        log.log(.info, shouldStart ? "启动 LM Studio 服务…" : "停止 LM Studio 服务…")

        Task.detached(priority: .userInitiated) {
            let r = Self.run(["server", shouldStart ? "start" : "stop"])
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.busy = false
                self.busyLabel = ""
                if !r.ok {
                    let msg = Self.firstMeaningfulLine(r.output)
                    self.lastError = msg
                    self.log.log(.error, "服务操作失败：\(msg)", detail: Self.trimOutput(r.output))
                }
                self.refresh()
            }
        }
    }

    /// 命令输出可能很长（含进度动画残留），截断后入日志
    nonisolated static func trimOutput(_ s: String) -> String {
        let lines = s.split(separator: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !$0.hasPrefix("Loading") }
        return lines.suffix(12).joined(separator: "\n")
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

    nonisolated static func run(_ args: [String], timeout: TimeInterval = 15) -> CmdResult {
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
        // LM Studio 无响应时 lms 会一直不返回，而调用方占着后台线程：
        // 16 个线程卡满后整个应用（含推理服务面板）都停止刷新。到点结束它。
        let pid = p.processIdentifier
        let watchdog = DispatchWorkItem { kill(pid, SIGTERM) }
        DispatchQueue.global().asyncAfter(deadline: .now() + timeout, execute: watchdog)
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        watchdog.cancel()
        if p.terminationReason == .uncaughtSignal {
            return CmdResult(code: -1, output: "LM Studio 无响应（lms 超过 \(Int(timeout)) 秒未返回）")
        }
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
        var loaded: [LMSModel] = []
    }

    nonisolated static func parse(status: String, ps: String) -> Parsed {
        var r = Parsed()
        // "Server: ON (port: 1234)"
        if let line = status.split(separator: "\n").first(where: { $0.contains("Server:") }) {
            r.serverOn = line.uppercased().contains("ON")
        }
        r.loaded = models(ps)
        return r
    }

    /// lms ls / ps 的 --json 输出。没装 LM Studio 或命令报错时输出不是 JSON，按空列表处理
    nonisolated static func models(_ json: String) -> [LMSModel] {
        guard let arr = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [[String: Any]]
        else { return [] }
        return arr.compactMap { d in
            guard let key = d["modelKey"] as? String else { return nil }
            return LMSModel(key: key,
                            name: d["displayName"] as? String ?? key,
                            sizeGB: (d["sizeBytes"] as? Double ?? 0) / 1e9,
                            identifier: d["identifier"] as? String ?? "",
                            // JSON 里是小写（"idle"），与文本输出的 IDLE 统一成大写
                            status: (d["status"] as? String ?? "").uppercased(),
                            context: d["contextLength"] as? Int ?? 0)
        }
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

        // 本应用每 2 秒轮询一次服务，自己的连接不算客户端：
        // 否则日志里 97% 都是「客户端接入/断开：QwenToggle」
        let me = ProcessInfo.processInfo.processIdentifier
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
            guard cols.count >= 2, let pid = Int32(cols[1]), pid != me else { continue }
            let name = String(cols[0])
            agg[pid, default: (name, 0)].count += 1
        }

        return agg.map { pid, v in
            // lsof 的 COMMAND 只是可执行文件名，Claude Code 会显示成版本号（如 "2.1.233"），
            // 必须取完整命令行才能认出来
            let cmd = fullCommand(pid: pid)
            return ClientInfo(id: pid, rawName: v.name,
                              display: prettify(name: v.name, command: cmd),
                              conns: v.count)
        }
        .sorted { $0.id < $1.id }
    }

    /// ps -p <pid> -o command= 的完整命令行
    nonisolated static func fullCommand(pid: Int32) -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/ps")
        p.arguments = ["-p", String(pid), "-o", "command="]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return "" }
        let d = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(data: d, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    }

    /// 翻译成人看得懂的标签；Claude Code 附带 session 短 id 以区分多个会话
    nonisolated static func prettify(name: String, command: String) -> String {
        let c = command.lowercased()
        let n = name.lowercased()

        // 原生安装的 Claude Code，可执行文件名就是版本号（如 2.1.233），命令行以 claude 开头
        if c.hasPrefix("claude") || c.contains("/claude/versions/") || c.contains("/claude ")
            || n == "claude" || c.hasSuffix("/claude")
            || n.range(of: #"^\d+\.\d+\.\d+$"#, options: .regularExpression) != nil {
            if let sid = extract(flag: "--session-id", from: command) {
                return "Claude Code · " + String(sid.prefix(8))
            }
            return "Claude Code"
        }
        if n.hasPrefix("python") || c.contains("python") { return "Python 脚本" }
        if n.contains("node") { return "Node 程序" }
        if n.contains("curl") { return "curl" }
        if n.contains("lm studio") || n.contains("lmstudio") { return "LM Studio" }
        if c.contains("visual studio code") || c.contains("/code ") { return "VS Code" }
        return name
    }

    nonisolated static func extract(flag: String, from cmd: String) -> String? {
        let parts = cmd.split(separator: " ").map(String.init)
        guard let i = parts.firstIndex(of: flag), i + 1 < parts.count else { return nil }
        return parts[i + 1]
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
        // GiB，与面板上的总量（128）同单位
        return Double(stats.wire_count) * Double(pageSize) / 1_073_741_824
    }
}
