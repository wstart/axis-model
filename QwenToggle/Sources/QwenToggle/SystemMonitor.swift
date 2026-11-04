import Foundation
import Darwin
import SwiftUI

/// 一个正连着推理端口的客户端
struct ClientInfo: Identifiable, Sendable, Equatable {
    let id: Int32          // pid
    let rawName: String    // lsof 报的进程名
    let display: String    // 美化后的名字
    let conns: Int         // 连接数
}

/// 本机这一侧的观测：谁连着推理端口、系统 wired 内存。
/// 都不经过推理服务的接口，服务没起来时也照常更新。
@MainActor
final class SystemMonitor: ObservableObject {

    @Published var wiredGB: Double = 0
    @Published var totalGB: Double = 0
    @Published var clients: [ClientInfo] = []   // 谁在连推理端口

    private let log = LogStore.shared
    private var timer: Timer?
    private var refreshing = false
    // 面板关着时没人看客户端列表与内存：每 SLOW_EVERY 轮（15 秒）才跑一次 lsof，接入、断开的
    // 日志照记，只是晚几秒。一次 lsof 约 50ms CPU，每 3 秒一次相当于常年占着单核的近 2%
    private var panelOpen = false
    private var ticks = 0
    private static let slowEvery = 5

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
        log.log(.info, "应用启动")
        refresh()
        // Swift 5.9 严格并发下，闭包内不能再捕获 weak var 送进并发上下文，
        // 先在同步作用域取出强引用再用。
        timer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { [weak self] _ in
            guard let strongSelf = self else { return }
            Task { @MainActor in strongSelf.tick() }
        }
    }

    private func tick() {
        ticks += 1
        if panelOpen || ticks % Self.slowEvery == 0 { refresh() }
    }

    /// 面板打开时立刻刷新、之后每 3 秒一次；关上后回到慢速
    func setPanelOpen(_ open: Bool) {
        panelOpen = open
        if open { refresh() }
    }

    // MARK: - 状态刷新

    func refresh() {
        guard !refreshing else { return }   // 上一轮还没回来就不再叠一轮
        refreshing = true
        wiredGB = Self.wiredMemoryGB()

        Task.detached(priority: .utility) {
            let clients = Self.detectClients()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.refreshing = false
                self.applyClients(clients)
            }
        }
    }

    /// 客户端接入/断开只在变化时记日志，避免每 3 秒刷屏
    private func applyClients(_ newClients: [ClientInfo]) {
        guard clients != newClients else { return }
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

    // MARK: - 客户端探测

    /// 谁正连着推理端口。用 lsof 找出向服务端口发起连接的进程（监听的服务端自己不算）。
    nonisolated static func detectClients() -> [ClientInfo] {
        let port = Target.port
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
        // +c 0 显示完整进程名，否则会被截断成前 9 个字符
        p.arguments = ["-nP", "+c", "0", "-i", "TCP:\(port)"]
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
            // 只要"发起方"：箭头右侧是服务端口
            guard let arrow = line.range(of: "->") else { continue }
            let dest = line[arrow.upperBound...]
            guard dest.contains(":\(port) ") else { continue }      // 后面跟着「 (ESTABLISHED)」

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
