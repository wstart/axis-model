import Foundation
import SwiftUI

/// 推理服务此刻在干什么。由 /health、launchd 里的进程和本应用在途的操作一起推出：
/// 面板文案、按钮、菜单栏图标都只看它，免得各处各判各的、互相矛盾。
enum ServicePhase: Sendable, Equatable {
    case stopped
    case starting       // 进程在、模型加载中（旧服务此时还没开始监听端口）
    case switching
    case recovering     // 推理引擎崩溃后，服务端正在自动重启它
    case stopping       // 已发 unload，等进程把缓存写完退出
    case standby        // 服务在但没有模型
    case running

    /// - processAlive: :1234 连不上时 launchd 里有没有这个服务的进程
    /// - userStarting / userStopping / userSwitching: 本应用发起、还没见分晓的操作
    static func derive(health h: ServerAPI.Health, processAlive: Bool,
                       userStarting: Bool, userStopping: Bool, userSwitching: Bool) -> ServicePhase {
        if userStopping { return .stopping }
        if let l = h.loading {
            switch l.reason {
            case "switch":  return .switching
            case "recover": return .recovering
            default:        return .starting
            }
        }
        switch h.status {
        case .loading:
            return .starting
        case .ok, .standby:
            // 旧服务不报 loading：切换请求在途时，它先照常应答（检查、准备新模型），
            // 换模型的那几十秒里又报待命，都应显示为切换中
            if userSwitching { return .switching }
            return h.status == .ok ? .running : .standby
        case .down:
            // 旧服务加载模型期间还没开始监听。这时若当成「已停止」，用户点「启动」
            // 就会 kickstart 把正在加载的进程杀掉重来
            return processAlive || userStarting ? .starting : .stopped
        }
    }
}

/// 管理自建推理服务（启停 + 统计 + 参数）
@MainActor
final class MLXServerController: ObservableObject {

    @Published var running = false          // 模型已加载，/health 回 ok
    @Published var standby = false          // 服务在跑但没有模型（加载失败或还没下载）
    @Published var loadError = ""           // 待命原因，来自 /health 的 error
    @Published var starting = false         // 本应用点了启动，服务还没应答
    @Published var stopping = false         // 已发 unload，等进程写完缓存真正退出
    @Published private(set) var phase: ServicePhase = .stopped
    @Published private(set) var health = ServerAPI.Health()   // 最近一次 /health：加载中、等草稿的详情
    @Published var receipt: Receipt?        // 上一次模型操作的结果，留在面板上直到下一次操作
    @Published var stats = ServerStats()
    @Published var config = SamplingConfig()
    @Published var contexts: [RequestSummary] = []
    @Published var lastError: String?
    @Published var modelLoadSeconds: Double?
    @Published var models: [AvailableModel] = []
    @Published var currentModel: String = ""
    @Published var listCurrentPath = ""     // /models/available 报的当前模型路径
    @Published var switching = false
    @Published var download = DownloadState()

    /// 菜单栏图标与面板圆点共用的一个状态，四态各配一种颜色，
    /// 让「服务到底在不在跑」不用点开菜单就能看出来。
    enum State { case running, transition, standby, stopped }
    var state: State {
        switch phase {
        case .running: return .running
        case .standby: return .standby
        case .stopped: return .stopped
        case .starting, .switching, .recovering, .stopping: return .transition
        }
    }

    private var process: Process?
    private var timer: Timer?
    private let log = LogStore.shared
    private var startedAt: Date?
    private var stopRequestedAt: Date?
    private var switchTarget = ""
    private var processAlive = false        // :1234 连不上时，launchd 里还有没有服务进程
    private var polling = false
    private var pollSeq = 0                 // 每轮轮询的序号
    private var staleBefore = 0             // 序号小于它的轮询发出于上次切换完成前，结果作废
    private var observed = false            // 第一次探测只报现状，不算状态跃迁
    private var externalSwitch = false      // 这次切换不是本应用发起的（如等草稿后自动切换）
    private var awaitedPending: ServerAPI.Health.Pending?

    init() {
        Task { @MainActor in self.begin() }
    }

    private func begin() {
        // 可能上次的服务还在跑，先探一下
        poll()
        timer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let strongSelf = self else { return }
            Task { @MainActor in strongSelf.poll() }
        }
    }

    // MARK: - 启停

    /// 服务由 launchd 托管（KeepAlive），直接 kill 会被立刻拉起，
    /// 所以启停必须走 launchctl，否则按钮看起来「没反应」。
    static let plistPath = "\(NSHomeDirectory())/Library/LaunchAgents/com.local.mlxserver.plist"
    nonisolated static let label = "com.local.mlxserver"

    private var managedByLaunchd: Bool {
        FileManager.default.fileExists(atPath: Self.plistPath)
    }

    /// 跑一次 launchctl。会阻塞（unload 要等服务把缓存写完，可能几十秒），只能在后台线程调用
    nonisolated private static func launchctl(_ args: [String]) -> (ok: Bool, output: String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        p.arguments = args
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return (false, "") }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (p.terminationStatus == 0, String(decoding: data, as: UTF8.self))
    }

    /// launchd 里这个服务的进程号；没加载或进程没在跑时为 nil
    nonisolated static func launchdPID() -> Int32? {
        let r = launchctl(["list", label])
        return r.ok ? parseLaunchctlPID(r.output) : nil
    }

    /// `launchctl list <label>` 的输出里，进程在跑时有一行 "PID" = 92465;
    nonisolated static func parseLaunchctlPID(_ s: String) -> Int32? {
        guard let r = s.range(of: #""PID" = \d+;"#, options: .regularExpression) else { return nil }
        return Int32(s[r].filter(\.isNumber))
    }

    func start() {
        // 只在确实停着时启动：加载中再启动会走到 kickstart，把正在加载的进程杀掉重来
        guard phase == .stopped else { return }
        starting = true
        lastError = nil
        receipt = nil
        startedAt = Date()
        updatePhase()

        if managedByLaunchd {
            log.log(.info, "通过 launchctl 启动服务…", detail: Self.plistPath)
            let plist = Self.plistPath
            Task.detached(priority: .userInitiated) {
                // launchctl 会阻塞，放到后台线程跑，别卡住面板
                guard !Self.launchctl(["load", plist]).ok else { return }
                // 已经加载过时 load 会失败，改用 kickstart 拉起。不带 -k：它会先杀掉
                // 正在运行的实例，万一那是个正在加载模型的进程就前功尽弃
                _ = Self.launchctl(["kickstart", "gui/\(getuid())/\(Self.label)"])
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
            updatePhase()
            return
        }
        log.log(.info, "直接启动推理服务（未配置 launchd）…",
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
                    self.log.log(.warn, "推理服务已退出")
                }
                self.running = false
                self.starting = false
                self.updatePhase()
            }
        }

        do {
            try p.run()
            process = p
        } catch {
            starting = false
            lastError = "启动失败：\(error.localizedDescription)"
            log.log(.error, lastError!)
            updatePhase()
        }
    }

    func stop() {
        lastError = nil
        receipt = nil
        if managedByLaunchd {
            guard !stopping else { return }
            log.log(.info, "通过 launchctl 停止服务（缓存会先写盘，可能要几十秒）")
            // 进程要先把缓存写盘才退出，这段时间算过渡态（图标橙色），
            // 等 poll 探到进程真正退出再落定为已停止，别让面板抢先显示「已停止」
            stopping = true
            stopRequestedAt = Date()
            starting = false
            startedAt = nil
            updatePhase()
            let plist = Self.plistPath
            Task.detached(priority: .userInitiated) {
                // unload 要等服务把缓存写完才返回，在主线程上等会让面板卡住几十秒
                guard !Self.launchctl(["unload", plist]).ok else { return }
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.stopping = false
                    self.lastError = "停止失败：launchctl unload 出错，服务仍在运行"
                    self.log.log(.error, "launchctl unload 失败，服务仍在运行")
                    self.updatePhase()
                }
            }
            return
        }
        log.log(.info, "停止推理服务")
        process?.terminate()
        process = nil
        running = false
        starting = false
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

    private var lastDownloadStatus = ""

    private func applyDownload(_ d: DownloadState) {
        if download != d { download = d }
        // 状态跃迁时记一笔，下载完自动刷新可用模型列表
        if d.status != lastDownloadStatus {
            if d.status == "running" { downloadDismissed = false }
            if d.status == "done" {
                log.log(.success, "下载完成：\(d.repo)")
                refreshModels()
            } else if d.status == "stopped" && !lastDownloadStatus.isEmpty {
                log.log(.warn, "下载已停止：\(d.repo)（断点保留）")
                refreshModels()
            }
            lastDownloadStatus = d.status
        }
    }

    /// 面板、上下文窗口开着时每轮都取速度、缓存等详情；都关着时每 5 轮（10 秒）取一次：
    /// /health 与下载进度照旧每轮取（菜单栏图标与上面的百分比、服务中断的通知靠它们）
    private var panelOpen = false
    private var contextsOpen = false

    func setViewing(panel: Bool? = nil, contexts: Bool? = nil) {
        if let panel { panelOpen = panel }
        if let contexts { contextsOpen = contexts }
        if panelOpen || contextsOpen { poll() }
    }

    private func poll() {
        // 上一轮还没回来（服务忙、请求在等超时）就不再叠一轮，免得后台线程越堆越多
        guard !polling else { return }
        polling = true
        pollSeq += 1
        let seq = pollSeq
        let launchd = managedByLaunchd
        let details = panelOpen || contextsOpen || seq % 5 == 0
        Task.detached(priority: .utility) {
            let h = ServerAPI.health()
            let s = h.ready && details ? ServerAPI.stats() : nil
            let c = h.ready && details ? ServerAPI.config() : nil
            // 连不上时问 launchd 进程在不在：旧服务加载模型期间不监听端口
            let pid = launchd && !h.reachable ? Self.launchdPID() : nil
            // 待命态也要刷：下载第一个模型、切换模型全靠管理接口，它们此时照常可用
            let d = h.reachable ? ServerAPI.hubStatus() : nil
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.polling = false
                guard seq >= self.staleBefore else { return }
                self.apply(h, processAlive: pid != nil || self.process?.isRunning == true)
                if let s { self.stats = s }
                if let c, c != self.config { self.config = c }
                if let d { self.applyDownload(d) }
                if self.models.isEmpty && h.reachable { self.refreshModels() }
            }
        }
    }

    /// 落一次探测结果：先结掉在途的启停，再推出阶段
    private func apply(_ h: ServerAPI.Health, processAlive alive: Bool) {
        if h != health { health = h }
        processAlive = alive
        running = h.ready
        standby = h.status == .standby
        loadError = h.status == .standby ? h.error : ""

        if starting {
            if h.reachable {
                starting = false    // 服务应答了，接下来看它自己报什么
            } else if !alive, let t = startedAt, Date().timeIntervalSince(t) > 60 {
                // 一分钟都没有服务进程：plist 坏了或进程一起来就崩，别让按钮一直转圈
                starting = false
                startedAt = nil
                lastError = "推理服务没有起来，可在仓库目录运行 ./diagnose.sh 排查"
                log.log(.error, "启动超时：60 秒内没有服务进程")
            }
        }
        if stopping {
            if !h.reachable && !alive {
                // 以进程真正退出为准：从待命态停止时也要能落定，不能只盯着「运行中」
                stopping = false
                stopRequestedAt = nil
                log.log(.success, "服务已停止")
                Notifier.post("Axis Model 已停止", "推理服务已退出，缓存已写盘")
            } else if h.reachable, let t = stopRequestedAt, Date().timeIntervalSince(t) > 300 {
                // 缓存写盘最多给 300 秒（与 plist 的 ExitTimeOut 一致）。超过还在
                // 正常应答，多半是 launchd 没接管这个进程（比如手工起的），
                // 停不掉就把状态还回去，别让按钮一直转圈
                stopping = false
                log.log(.error, "停止超时，服务仍在运行（可能不是 launchd 起的）")
            }
        }

        let first = !observed
        updatePhase()
        if first {
            // 第一次探测只报现状，不当作状态跃迁（否则一打开应用就通知「服务已恢复」）
            observed = true
            switch phase {
            case .running: log.log(.info, "检测到推理服务已在运行")
            case .standby: log.log(.info, "检测到推理服务在待命（未加载模型）")
            case .starting, .switching, .recovering: log.log(.info, "检测到推理服务正在加载模型")
            default: break
            }
        }
        settlePending(h)
    }

    /// 用最近一次探测结果和本应用在途的操作重新推出阶段；有跃迁时记日志、发通知
    private func updatePhase() {
        let new = ServicePhase.derive(health: health, processAlive: processAlive,
                                      userStarting: starting, userStopping: stopping,
                                      userSwitching: switching)
        guard new != phase else { return }
        let old = phase
        phase = new
        if new == .switching { externalSwitch = !switching }
        if observed { announce(from: old, to: new) }
    }

    /// 服务被 launchd 拉起、崩溃重启、引擎自动恢复、等草稿后自动切换，这些时刻
    /// 用户多半不在看面板，只能靠日志和通知交代
    private func announce(from old: ServicePhase, to new: ServicePhase) {
        // 停止失败或超时、状态退回原样：stop / apply 里已经记过，别再报「服务已恢复」
        if old == .stopping && (new == .running || new == .standby) { return }
        let model = health.model
        let wasUp: Bool = [ServicePhase.running, .standby, .switching, .recovering].contains(old)
        switch new {
        case .running:
            if old == .switching {
                // 本应用发起的切换由回执记日志
                if externalSwitch { log.log(.success, "已切换到 \(model)") }
            } else if old == .recovering {
                log.log(.success, "推理引擎已恢复")
                Notifier.post("Axis Model 已恢复", model)
            } else if old == .standby {
                log.log(.success, "模型已加载：\(model)")
            } else if let t = startedAt {
                modelLoadSeconds = Date().timeIntervalSince(t)
                log.log(.success,
                    String(format: "推理服务就绪，耗时 %.1f 秒", modelLoadSeconds ?? 0))
                Notifier.post("Axis Model 已启动",
                              String(format: "%@ · 加载耗时 %.0f 秒", model, modelLoadSeconds ?? 0))
            } else {
                // 非用户发起的重启（launchd 拉起、手动 kickstart）此前不记日志，
                // 于是中断时那句报错永远停在日志末尾，看起来像一直没恢复。
                log.log(.success, "服务已恢复")
                Notifier.post("Axis Model 已就绪", model)
            }
            startedAt = nil
            refreshModels()     // 当前模型可能变了，菜单里的勾跟着走
        case .standby:
            if old == .running {
                log.log(.warn, "模型已卸载，服务转入待命", detail: loadError)
            } else if !loadError.isEmpty {
                log.log(.error, "模型加载失败，服务待命中", detail: loadError)
                Notifier.post("Axis Model 待命中", "模型加载失败，请在面板里换一个模型")
            } else {
                log.log(.info, "服务已启动，未加载模型")
                Notifier.post("Axis Model 待命中", "服务已启动但没有模型，可在「模型库」下载")
            }
            startedAt = nil
            refreshModels()
        case .starting, .stopped:
            // 从停止中落定、启动超时都已在 apply 里记过；这里只管服务自己掉线
            // （崩溃、被 launchd 重新拉起）。服务还应答着（待命时加载模型，新服务可能
            // 报 startup）不算中断
            if wasUp && !health.reachable {
                // 更新脚本重启服务是预期之内的，面板上的更新进度已经说明，不再弹通知
                if UpdateProgress.read()?.alive == true {
                    log.log(.info, "更新中：推理服务重启")
                } else {
                    log.log(.warn, "服务连接中断", detail: "正在重启或已停止，恢复后会自动接上")
                    Notifier.post("Axis Model 连接中断", "服务已退出或正在重启，恢复后会自动接上")
                }
            }
        case .switching:
            if externalSwitch { log.log(.info, "正在切换模型 → \(loadingModel)") }
        case .recovering:
            log.log(.warn, "推理引擎异常退出，服务端正在自动恢复",
                    detail: health.error.isEmpty ? nil : health.error)
            Notifier.post("Axis Model 正在恢复", "推理引擎异常退出，服务端正在重启它")
        case .stopping:
            break
        }
    }

    /// 等草稿的模型有了下文：服务端下完草稿已自动切过去，或用户改选了别的模型。
    /// 只更新回执，日志由阶段跃迁记
    private func settlePending(_ h: ServerAPI.Health) {
        if let p = h.pending { awaitedPending = p; return }
        guard let p = awaitedPending, phase == .running || phase == .standby else { return }
        awaitedPending = nil
        guard receipt?.kind == .pending else { return }
        let switched = h.modelPath.isEmpty ? h.model == p.model : ServerAPI.samePath(h.modelPath, p.path)
        receipt = switched ? Receipt(kind: .ok, text: "草稿模型已下好，已切换到 \(p.model)") : nil
    }

    /// 正在加载 / 切换到的模型名，面板副标题用
    var loadingModel: String {
        if let m = health.loading?.model, !m.isEmpty { return m }
        if switching { return switchTarget }
        return health.status == .loading ? health.model : ""
    }

    /// 终态横幅被用户收起。新下载一开始会自动复位。
    @Published var downloadDismissed = false

    /// 主面板要不要显示下载横幅
    var showDownload: Bool { download.active && !downloadDismissed }

    func dismissDownload() { downloadDismissed = true }

    /// variant：GGUF 仓库只下这一个量化版本（「继续」时沿用原来的版本）
    func startDownload(_ repo: String, variant: String = "") {
        downloadDismissed = false
        log.log(.info, "开始下载 \(repo)" + (variant.isEmpty ? "" : "（\(variant)）"),
                detail: "优先走 ModelScope，其余走 hf-mirror.com，aria2c 多线程")
        Task.detached(priority: .userInitiated) {
            let msg = ServerAPI.hubDownload(repo, variant: variant)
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
    func loadFromPath(_ path: String, completion: @escaping (Receipt) -> Void) {
        guard !switching else { completion(Receipt(kind: .failed, text: "正在切换中，请稍候")); return }
        beginSwitch((path as NSString).lastPathComponent)
        log.log(.info, "检查模型目录", detail: path)
        Task.detached(priority: .userInitiated) {
            let info = ServerAPI.inspectDir(path)
            if !info.ok {
                let r = Receipt(kind: .failed, text: "目录不可用：\(info.error ?? "无法识别为模型目录")")
                await MainActor.run { [weak self] in
                    self?.finishSwitch(r)
                    completion(r)
                }
                return
            }
            await MainActor.run { [weak self] in
                // GGUF 目录可能没有量化、MoE 这些字段，空的不写
                let parts = [String(format: "%.1f GB", info.sizeGB), info.quant, info.moe]
                    .filter { !$0.isEmpty }
                self?.log.log(.info, "加载 \(info.id)（\(parts.joined(separator: " · "))）")
            }
            let r = ServerAPI.switchModel(path: info.path, id: info.id, timeout: 900)
            await MainActor.run { [weak self] in
                self?.finishSwitch(r)
                completion(r)
            }
        }
    }

    private var refreshingModels = false
    private var modelsStale = false

    func refreshModels() {
        // 新服务要逐个检查模型能否加载，一次可能要几秒：在途时只记一笔，回来后再刷一次
        guard !refreshingModels else { modelsStale = true; return }
        refreshingModels = true
        Task.detached(priority: .utility) {
            let list = ServerAPI.availableModels()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.refreshingModels = false
                // 没拿到（服务正在重启等）就保留旧列表，免得菜单闪成「—」
                if let list {
                    self.currentModel = list.current
                    self.listCurrentPath = list.currentPath
                    if self.models != list.models { self.models = list.models }
                }
                if self.modelsStale {
                    self.modelsStale = false
                    self.refreshModels()
                }
            }
        }
    }

    /// 当前模型的路径：/health 报的最新；旧服务不报时用模型列表里的
    var currentPath: String { health.modelPath.isEmpty ? listCurrentPath : health.modelPath }

    /// 没加载模型（待命）时谁都不是当前模型：旧服务卸载后仍报原来的 id
    func isCurrent(_ m: AvailableModel) -> Bool {
        running && ServerAPI.isCurrent(m, path: currentPath, id: currentModel)
    }

    /// 面板上显示的当前模型名。优先取列表里路径对得上的那一项（目录名）：
    /// 服务端报的 id 可能是启动参数里的 "local"
    var currentName: String {
        guard running else { return "" }
        if let m = models.first(where: isCurrent) { return m.id }
        return health.model.isEmpty ? currentModel : health.model
    }

    /// 手工切换模型。缓存会清空，首次请求需重建。
    func switchTo(_ m: AvailableModel) {
        // 点当前模型什么都不做：重载一遍要几十秒，缓存还会清空
        guard !switching, m.supported, !isCurrent(m) else { return }
        beginSwitch(m.id)
        log.log(.info, "切换模型 → \(ServerPanel.shortModelName(m.id))",
                detail: "\(m.path)\n约 \(String(format: "%.1f", m.sizeGB)) GB；切换后缓存清空，首次请求需重建")
        Task.detached(priority: .userInitiated) {
            let r = ServerAPI.switchModel(path: m.path, id: m.id, timeout: 600)
            await MainActor.run { [weak self] in self?.finishSwitch(r) }
        }
    }

    private func beginSwitch(_ name: String) {
        switching = true
        switchTarget = name
        receipt = nil
        lastError = nil
        updatePhase()
    }

    private func finishSwitch(_ r: Receipt) {
        switching = false
        switchTarget = ""
        receipt = r
        log.log(r.kind == .failed ? .error : r.kind == .pending ? .info : .success, r.text)
        // 在途那轮轮询发出于切换完成之前（旧服务换模型期间报待命），结果作废，
        // 免得把刚切好的模型误报成「加载失败」；阶段等下一轮新鲜结果再定
        staleBefore = pollSeq + 1
        poll()
        refreshModels()
    }

    func refreshContexts() {
        Task.detached(priority: .utility) {
            let list = ServerAPI.contexts()
            await MainActor.run { [weak self] in self?.contexts = list }
        }
    }

    // MARK: - 网页界面

    /// 用默认浏览器打开网页界面（dsh）。登录网址带着本次启动的令牌，浏览器拿它换一个 30 天
    /// 有效的 Cookie；网页界面没在运行时没有这个文件，就打开首页，由服务说明原因。
    func openWeb() {
        let saved = (try? String(contentsOfFile: Target.webLoginFile, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        // 只认指向本服务的网址
        let link = saved.hasPrefix(ServerAPI.base + "/") ? saved : ServerAPI.base + "/"
        guard let url = URL(string: link) else { return }
        NSWorkspace.shared.open(url)
        if link != saved {
            log.log(.warn, "网页界面没有在运行", detail: health.webError.isEmpty ? nil : health.webError)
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
}
