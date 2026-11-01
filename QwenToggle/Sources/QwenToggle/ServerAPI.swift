import Foundation

/// 推理服务的运行时数据
struct ServerStats: Sendable, Equatable {
    var totalRequests: Int = 0
    var totalIn: Int = 0
    var totalOut: Int = 0
    var uptime: Double = 0
    // splash 的 Metal 分配不计入系统 wired，必须读它自己的计数。单位 GiB（解析时已统一）
    var mlxActiveGB: Double = 0     // 模型权重 + 草稿 + KV cache
    var mlxPeakGB: Double = 0       // 历史峰值
    var systemTotalGB: Double = 0
    // 以下按累计或最近若干次请求算，空闲时保留上次的值，不像 60 秒窗口那样一闲就归零。
    // 旧服务没有这些字段，为 nil 时面板显示「—」
    var cacheHitRateTotal: Double?  // 累计缓存命中率 %
    var decodeTps: Double?          // 最近请求的生成速度（不含预填）
    var ttftP50: Double?            // 最近请求首字延迟的中位数（秒）
    var prefillTps: Double?         // 最近请求的预填速度，用来估算预填还剩多久
    var active: [ActiveRequest] = []
    var thermalState: String?       // ProcessInfo 的 nominal / fair / serious / critical
    var memoryPressure: String?     // normal / warn / critical

    /// 有请求在处理时的一行进度，如「预填 9,216/14,352 · 约剩 20s」。
    /// Claude Code 一次请求动辄上万 token，预填要等十几秒，不显示进度看起来像卡死了
    var activityText: String? {
        guard let a = active.first(where: { $0.phase != "queued" }) ?? active.first else { return nil }
        var text: String
        if a.phase == "queued" {
            text = "排队中"
        } else if a.promptTokens > 0 && a.promptProcessed < a.promptTokens {
            text = "预填 \(Self.grouped(a.promptProcessed))/\(Self.grouped(a.promptTokens))"
            if let tps = prefillTps, tps > 0 {
                let left = Int((Double(a.promptTokens - a.promptProcessed) / tps).rounded(.up))
                text += " · 约剩 " + (left < 60 ? "\(left)s" : String(format: "%dm%02ds", left / 60, left % 60))
            }
        } else {
            text = "生成中 · 已生成 \(Self.grouped(a.generated)) token"
        }
        if active.count > 1 { text += " · 另有 \(active.count - 1) 个请求" }
        return text
    }

    /// 过热降频、内存吃紧都会让推理明显变慢，而用户只会觉得「模型变慢了」。
    /// fair 是推理时的常态，不提示
    var pressureWarning: String? {
        var parts: [String] = []
        switch thermalState?.lowercased() {
        case "serious":  parts.append("机器偏热，推理可能降速")
        case "critical": parts.append("机器过热，推理明显降速")
        default: break
        }
        switch memoryPressure?.lowercased() {
        case nil, "", "normal", "nominal": break
        case "critical": parts.append("内存严重不足，可能大量换页")
        default:         parts.append("内存紧张")
        }
        return parts.isEmpty ? nil : parts.joined(separator: "；")
    }

    /// 千分位写死用英文格式：中文环境下 formatted() 也是逗号，但不该依赖系统设置
    private static func grouped(_ n: Int) -> String {
        n.formatted(.number.locale(Locale(identifier: "en_US")))
    }
}

/// 一个正在处理的请求（/stats 的 active）
struct ActiveRequest: Sendable, Equatable {
    var phase: String = ""
    var promptTokens: Int = 0
    var promptProcessed: Int = 0
    var generated: Int = 0
}

struct SamplingConfig: Sendable, Equatable {
    var temperature: Double = 0.7
    var topP: Double = 0.8
    var topK: Int = 20
    var minP: Double = 0.0
    var maxTokens: Int = 4096
    /// 与服务端默认值保持一致，否则首次同步会互相覆盖
    var enableThinking: Bool = false

    var asJSON: [String: Any] {
        [
            "temperature": temperature,
            "top_p": topP,
            "top_k": topK,
            "min_p": minP,
            "max_tokens": maxTokens,
            "enable_thinking": enableThinking,
        ]
    }
}

/// 可切换的本地模型
struct AvailableModel: Identifiable, Sendable, Equatable {
    let id: String
    let path: String
    let sizeGB: Double
    // 以下旧服务不报：不报时按能用处理，详情留空
    var format = ""             // mlx / gguf
    var family = ""             // splash 判定的模型家族，如 Qwen3.6-35B-A3B
    var supported = true
    var reason = ""             // 不能用的原因
    var draftReady: Bool?       // 配套草稿模型是否已下好；没下好时首次切换要先下 1–4 GB
    var vision = false          // 能看图

    /// 菜单里模型名后面那串说明，如「GGUF · 17.6GB · Qwen3.8-27B · 能看图 · 草稿就绪」
    var detailText: String {
        var parts: [String] = []
        if !format.isEmpty { parts.append(format.uppercased()) }
        parts.append(String(format: "%.1fGB", sizeGB))
        if !family.isEmpty { parts.append(family) }
        if vision { parts.append("能看图") }
        if let d = draftReady { parts.append(d ? "草稿就绪" : "草稿待下载") }
        return parts.joined(separator: " · ")
    }
}

/// /models/available 的结果
struct ModelList: Sendable, Equatable {
    var current = ""
    var currentPath = ""
    var models: [AvailableModel] = []
}

/// 一次模型操作（切换、从目录加载）的结果，留在面板上直到下一次操作
struct Receipt: Sendable, Equatable {
    enum Kind: Sendable, Equatable { case ok, pending, failed }
    var kind: Kind
    var text: String
}

/// 任意目录的模型信息（用于「从目录加载」）
struct ModelDirInfo: Sendable, Equatable {
    var ok = false
    var path = ""
    var id = ""
    var sizeGB: Double = 0
    var shards = 0
    var arch = ""
    var quant = ""
    var moe = ""
    var context = 0
    var error: String?
}

/// 一次请求的摘要
struct RequestSummary: Identifiable, Sendable, Equatable {
    let id: String
    let time: Double
    let inputTokens: Int
    let outputTokens: Int
    let cachedTokens: Int
    let duration: Double
    let ttft: Double?          // 首字延迟（秒）；旧服务没有、或没生成就结束时为 nil
    let decodeTps: Double?     // 纯生成阶段的速度，不含预填
    let nMessages: Int
    let nTools: Int
    let stopReason: String
    let preview: String
}

enum ServerAPI {
    static let base = "http://127.0.0.1:\(Target.port)"

    private static func get(_ path: String, timeout: TimeInterval = 3) -> [String: Any]? {
        guard let url = URL(string: base + path) else { return nil }
        var req = URLRequest(url: url)
        req.timeoutInterval = timeout
        let sem = DispatchSemaphore(value: 0)
        var result: [String: Any]?
        URLSession.shared.dataTask(with: req) { data, _, _ in
            if let data, let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                result = j
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + timeout + 1)
        return result
    }

    @discardableResult
    private static func post(_ path: String, _ body: [String: Any],
                             timeout: TimeInterval = 5) -> [String: Any]? {
        postDetailed(path, body, timeout: timeout).json
    }

    /// 带诊断信息的 POST：失败时能说清是超时、连不上、还是返回体解析不了，
    /// 而不是统统返回 nil 让上层只能报「无响应」。
    static func postDetailed(_ path: String, _ body: [String: Any],
                             timeout: TimeInterval = 5)
        -> (json: [String: Any]?, error: String?) {
        guard let url = URL(string: base + path) else { return (nil, "URL 非法") }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = timeout
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)

        let sem = DispatchSemaphore(value: 0)
        var result: [String: Any]?
        var errText: String?
        URLSession.shared.dataTask(with: req) { data, resp, err in
            defer { sem.signal() }
            if let e = err { errText = Self.describe(e); return }
            guard let data else { errText = "响应为空"; return }
            if let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                result = j
            } else {
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                let body = String(data: data.prefix(200), encoding: .utf8) ?? ""
                errText = "HTTP \(code) 返回非 JSON：\(body)"
            }
        }.resume()

        // 等待上限比请求超时多 5 秒：URLSession 自身超时后还要回调
        if sem.wait(timeout: .now() + timeout + 5) == .timedOut {
            return (nil, "等待超时（\(Int(timeout))秒）")
        }
        return (result, errText)
    }

    /// URLSession 的系统文案（「无法连接到服务器」）不告诉用户该做什么。
    /// 连接类错误绝大多数是服务正在重启（加载 35B 模型要几十秒），提示等待即可。
    private static func describe(_ e: Error) -> String {
        let ns = e as NSError
        guard ns.domain == NSURLErrorDomain else { return e.localizedDescription }
        switch ns.code {
        case NSURLErrorCannotConnectToHost, NSURLErrorNetworkConnectionLost,
             NSURLErrorNotConnectedToInternet:
            return "服务未运行或正在重启（加载模型约需 30 秒），稍候重试"
        case NSURLErrorTimedOut:
            return "服务无响应（可能正忙于推理），稍后重试"
        default:
            return e.localizedDescription
        }
    }

    /// /health 的结果。旧服务只报 ok / standby，且加载模型期间还没开始监听（探到的是 down）；
    /// 新服务加载期间照常应答 loading，并说明在加载什么、为什么加载。
    /// 加载失败后服务照常监听但没有模型，是 standby（error 说明原因）。
    struct Health: Sendable, Equatable {
        enum Status: Sendable, Equatable { case down, standby, loading, ok }
        struct Loading: Sendable, Equatable {
            var model = ""
            var reason = ""         // startup / switch / recover
        }
        /// 缺草稿模型时，服务端先在后台下草稿，下完自动切到这个模型
        struct Pending: Sendable, Equatable {
            var model = ""
            var path = ""
            var draftRepo = ""
        }

        var status: Status = .down
        var model = ""
        var modelPath = ""
        var error = ""
        var loading: Loading?
        var pending: Pending?
        /// 网页界面（dsh）：running / starting / stopped / missing / failed / off；旧服务不报时为空
        var web = ""
        var webError = ""

        /// 服务进程在、管理接口（下载、切模型）可用
        var reachable: Bool { status != .down }
        /// 模型已加载，可以推理
        var ready: Bool { status == .ok }
    }

    static func health() -> Health {
        parseHealth(get("/health", timeout: 2))
    }

    static func parseHealth(_ j: [String: Any]?) -> Health {
        // 没有 status 的 JSON 不是本服务的应答（比如 1234 端口被别的程序占着），按连不上处理
        guard let j, let status = j["status"] as? String else { return Health() }
        var h = Health()
        switch status {
        case "ok":      h.status = .ok
        case "loading": h.status = .loading
        default:        h.status = .standby
        }
        h.model = j["model"] as? String ?? ""
        h.modelPath = j["model_path"] as? String ?? ""
        h.error = j["error"] as? String ?? ""
        if let l = j["loading"] as? [String: Any] {
            h.loading = .init(model: l["model"] as? String ?? "", reason: l["reason"] as? String ?? "")
        }
        if let p = j["pending"] as? [String: Any] {
            h.pending = .init(model: p["model"] as? String ?? "", path: p["path"] as? String ?? "",
                              draftRepo: p["draft_repo"] as? String ?? "")
        }
        if let w = j["web"] as? [String: Any] {
            h.web = w["status"] as? String ?? ""
            h.webError = w["error"] as? String ?? ""
        }
        return h
    }

    /// 本机内存（GiB）。面板上的内存一律按 GiB 显示：128GB 的机器显示 128，而不是十进制的 137
    static let physicalGiB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824

    static func stats() -> ServerStats? {
        guard let j = get("/stats") else { return nil }
        return parseStats(j, physicalGiB: physicalGiB)
    }

    static func parseStats(_ j: [String: Any], physicalGiB: Double) -> ServerStats {
        var s = ServerStats()
        s.totalRequests = j["total_requests"] as? Int ?? 0
        s.totalIn = j["total_in"] as? Int ?? 0
        s.totalOut = j["total_out"] as? Int ?? 0
        s.uptime = j["uptime"] as? Double ?? 0
        // 旧服务按十进制 GB 报内存（总量 137.4），新服务按 GiB（128）。按它自报的总量
        // 折算到本机 GiB，新旧两种都显示成「/ 128」
        let total = j["system_total_gb"] as? Double ?? 0
        let scale = total > 0 ? physicalGiB / total : 1
        s.mlxActiveGB = (j["mlx_active_gb"] as? Double ?? 0) * scale
        s.mlxPeakGB = (j["mlx_peak_gb"] as? Double ?? 0) * scale
        s.systemTotalGB = physicalGiB
        if let r = j["cache_hit_rate_total"] as? Double {
            s.cacheHitRateTotal = r
        } else if s.totalIn > 0, let cached = j["total_cached"] as? Int {
            // 旧服务没有累计命中率，用累计命中 token / 累计输入折算
            s.cacheHitRateTotal = Double(cached) / Double(s.totalIn) * 100
        }
        let recent = j["recent"] as? [String: Any] ?? [:]
        s.decodeTps = recent["decode_tps"] as? Double
        s.ttftP50 = recent["ttft_p50"] as? Double
        s.prefillTps = recent["prefill_tps"] as? Double
        s.active = ((j["active"] as? [[String: Any]]) ?? []).map { d in
            ActiveRequest(phase: d["phase"] as? String ?? "",
                          promptTokens: d["prompt_tokens"] as? Int ?? 0,
                          promptProcessed: d["prompt_processed"] as? Int ?? 0,
                          generated: d["generated"] as? Int ?? 0)
        }
        s.thermalState = j["thermal_state"] as? String
        s.memoryPressure = j["memory_pressure"] as? String
        return s
    }

    static func config() -> SamplingConfig? {
        guard let j = get("/config") else { return nil }
        var c = SamplingConfig()
        c.temperature = j["temperature"] as? Double ?? c.temperature
        c.topP = j["top_p"] as? Double ?? c.topP
        c.topK = j["top_k"] as? Int ?? c.topK
        c.minP = j["min_p"] as? Double ?? c.minP
        c.maxTokens = j["max_tokens"] as? Int ?? c.maxTokens
        c.enableThinking = j["enable_thinking"] as? Bool ?? c.enableThinking
        return c
    }

    /// 返回变更说明，便于写日志
    static func updateConfig(_ c: SamplingConfig) -> [String] {
        guard let j = post("/config", c.asJSON) else { return [] }
        return j["changed"] as? [String] ?? []
    }

    /// 扫描到的可用模型 + 当前在用的。拿不到时为 nil，调用方保留旧列表。
    /// 新服务要逐个检查模型能否加载，给足超时
    static func availableModels() -> ModelList? {
        guard let j = get("/models/available", timeout: 15) else { return nil }
        return parseModels(j)
    }

    static func parseModels(_ j: [String: Any]) -> ModelList {
        var l = ModelList()
        l.current = j["current"] as? String ?? ""
        l.currentPath = j["current_path"] as? String ?? ""
        l.models = ((j["models"] as? [[String: Any]]) ?? []).compactMap { d in
            guard let id = d["id"] as? String, let p = d["path"] as? String else { return nil }
            var m = AvailableModel(id: id, path: p, sizeGB: d["size_gb"] as? Double ?? 0)
            m.format = d["format"] as? String ?? ""
            m.family = d["family"] as? String ?? ""
            m.supported = d["supported"] as? Bool ?? true
            m.reason = d["reason"] as? String ?? ""
            m.draftReady = d["draft_ready"] as? Bool
            m.vision = d["vision"] as? Bool ?? false
            return m
        }
        return l
    }

    /// 当前模型以路径为准：服务端曾一直把 id 报成启动参数里的 "local"，按 id 比永远对不上，
    /// 点当前模型还会白白重载一遍。服务端没报路径时才退回按 id 比
    static func isCurrent(_ m: AvailableModel, path: String, id: String) -> Bool {
        if !path.isEmpty { return samePath(m.path, path) }
        return !id.isEmpty && m.id == id
    }

    static func samePath(_ a: String, _ b: String) -> Bool {
        (a as NSString).standardizingPath == (b as NSString).standardizingPath
    }

    /// 切换模型（path 可以不在扫描目录内）。加载要几十秒，超时给足
    static func switchModel(path: String, id: String, timeout: TimeInterval) -> Receipt {
        let r = postDetailed("/model/switch", ["path": path, "model_id": id], timeout: timeout)
        return parseSwitch(r.json, error: r.error)
    }

    /// 成败只看 ok / pending 字段，不在文案里找「失败」：服务端措辞一变，
    /// 成功会被标成失败（或反过来）
    static func parseSwitch(_ j: [String: Any]?, error: String?) -> Receipt {
        guard let j else { return Receipt(kind: .failed, text: "切换失败：\(error ?? "服务无响应")") }
        let msg = j["message"] as? String ?? j["error"] as? String ?? ""
        if j["pending"] as? Bool == true {
            return Receipt(kind: .pending, text: msg.isEmpty ? "缺少配套的草稿模型，已开始下载，下完自动切换" : msg)
        }
        let ok = j["ok"] as? Bool ?? false
        return Receipt(kind: ok ? .ok : .failed,
                       text: msg.isEmpty ? (ok ? "已切换" : "切换失败（服务端未说明原因）") : msg)
    }

    /// 检查任意目录能否作为模型加载
    static func inspectDir(_ path: String) -> ModelDirInfo {
        let r = postDetailed("/model/inspect", ["path": path], timeout: 20)
        guard let j = r.json else {
            var i = ModelDirInfo(); i.error = r.error ?? "服务无响应"; return i
        }
        var i = ModelDirInfo()
        i.ok = j["ok"] as? Bool ?? false
        i.error = j["error"] as? String
        i.path = j["path"] as? String ?? path
        i.id = j["id"] as? String ?? ""
        i.sizeGB = j["size_gb"] as? Double ?? 0
        i.shards = j["shards"] as? Int ?? 0
        i.arch = j["arch"] as? String ?? ""
        i.quant = j["quant"] as? String ?? ""
        i.moe = j["moe"] as? String ?? ""
        i.context = j["context"] as? Int ?? 0
        return i
    }

    static func contexts() -> [RequestSummary] {
        guard let j = get("/contexts", timeout: 5),
              let arr = j["contexts"] as? [[String: Any]] else { return [] }
        return arr.compactMap { d in
            guard let id = d["id"] as? String else { return nil }
            return RequestSummary(
                id: id,
                time: d["time"] as? Double ?? 0,
                inputTokens: d["input_tokens"] as? Int ?? 0,
                outputTokens: d["output_tokens"] as? Int ?? 0,
                cachedTokens: d["cached_tokens"] as? Int ?? 0,
                duration: d["duration"] as? Double ?? 0,
                ttft: d["ttft"] as? Double,
                decodeTps: d["decode_tps"] as? Double,
                nMessages: d["n_messages"] as? Int ?? 0,
                nTools: d["n_tools"] as? Int ?? 0,
                stopReason: d["stop_reason"] as? String ?? "",
                preview: d["preview"] as? String ?? ""
            )
        }.reversed()
    }

    /// 某次请求的完整上下文（原样 JSON 文本，供查看）
    static func contextDetail(_ id: String) -> String? {
        guard let url = URL(string: base + "/contexts/" + id) else { return nil }
        var req = URLRequest(url: url)
        req.timeoutInterval = 8
        let sem = DispatchSemaphore(value: 0)
        var text: String?
        URLSession.shared.dataTask(with: req) { data, _, _ in
            if let data,
               let obj = try? JSONSerialization.jsonObject(with: data),
               let pretty = try? JSONSerialization.data(withJSONObject: obj,
                                                        options: [.prettyPrinted, .withoutEscapingSlashes]) {
                text = String(data: pretty, encoding: .utf8)
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 9)
        return text
    }
}

// MARK: - HuggingFace 搜索与下载
// 搜索走官方 API（hf-mirror 对 /api/* 只会 308 重定向回官方，镜像不了），
// 下载优先走 ModelScope（sha256 与 HuggingFace 一致的文件），其余走 hf-mirror，aria2c 多线程。

struct HubModel: Identifiable, Sendable, Equatable {
    let id: String
    let downloads: Int
    let likes: Int
    let updated: String
    var shortName: String { id.split(separator: "/").last.map(String.init) ?? id }
}

struct HubRepoInfo: Sendable, Equatable {
    var sizeGB: Double = 0
    var files: Int = 0
    var mlxReady: Bool = false
    var format = ""                  // mlx / gguf；旧服务不报
    var variants: [GGUFVariant] = [] // GGUF 仓库里的各量化版本
    var hasMMProj = false            // 带视觉投影，下载后能看图
}

/// GGUF 仓库里的一个量化版本（如 UD-Q4_K_XL）。一个仓库通常放十几个版本，
/// 整仓下载动辄上百 GB，只能选一个下
struct GGUFVariant: Identifiable, Sendable, Equatable {
    let name: String
    let sizeGB: Double
    let supported: Bool
    let reason: String
    var id: String { name }
}

struct DownloadState: Sendable, Equatable {
    var status: String = "idle"      // idle / running / done / stopped
    var repo: String = ""
    var variant: String = ""         // 只下 GGUF 仓库里的一个版本时的版本名
    var sizeGB: Double = 0
    var totalGB: Double = 0
    var percent: Double = 0
    var speedMBps: Double = 0
    var elapsed: Int = 0
    var stalled: Int = 0
    var warning: String?
    var log: String = ""             // hfgrab 的原始输出，用于展示明细
    var running: Bool { status == "running" }
    /// 有内容可展示：下载中，或刚结束还没被用户关掉
    var active: Bool { status != "idle" && !repo.isEmpty }

    var name: String {
        let n = repo.split(separator: "/").last.map(String.init) ?? repo
        return variant.isEmpty ? n : "\(n) · \(variant)"
    }

    /// hfgrab 最后一行有效输出，比百分比更能说明"此刻在干什么"
    var lastLogLine: String {
        log.split(separator: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .last { !$0.isEmpty } ?? ""
    }

    /// 按当前速度估算剩余时间。速度为 0 时不猜。
    var etaText: String? {
        guard running, speedMBps > 0.05, totalGB > 0 else { return nil }
        let remainMB = max(0, (totalGB - sizeGB)) * 1024
        let sec = Int(remainMB / speedMBps)
        guard sec > 0, sec < 86400 * 2 else { return nil }
        if sec < 60 { return "剩余 \(sec) 秒" }
        if sec < 3600 { return "剩余 \(sec / 60) 分" }
        return "剩余 \(sec / 3600) 小时 \(sec % 3600 / 60) 分"
    }

    var elapsedText: String {
        if elapsed < 60 { return "\(elapsed) 秒" }
        if elapsed < 3600 { return "\(elapsed / 60) 分 \(elapsed % 60) 秒" }
        return "\(elapsed / 3600) 小时 \(elapsed % 3600 / 60) 分"
    }
}

extension ServerAPI {
    static func hubSearch(_ q: String, mlxOnly: Bool = true) -> [HubModel] {
        let esc = q.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? q
        guard let j = get("/hub/search?q=\(esc)&mlx=\(mlxOnly ? 1 : 0)", timeout: 30),
              let arr = j["results"] as? [[String: Any]] else { return [] }
        return arr.compactMap { d in
            guard let id = d["id"] as? String else { return nil }
            return HubModel(id: id,
                            downloads: d["downloads"] as? Int ?? 0,
                            likes: d["likes"] as? Int ?? 0,
                            updated: d["updated"] as? String ?? "")
        }
    }

    static func hubInfo(_ repo: String) -> HubRepoInfo {
        guard let j = get("/hub/info/\(repo)", timeout: 30) else { return HubRepoInfo() }
        return HubRepoInfo(sizeGB: j["size_gb"] as? Double ?? 0,
                           files: j["files"] as? Int ?? 0,
                           mlxReady: j["mlx_ready"] as? Bool ?? false)
    }

    /// 解析粘贴的链接/仓库名，返回体积等信息（不下载）
    static func hubResolve(_ text: String) -> (repo: String, info: HubRepoInfo, error: String?) {
        let r = postDetailed("/hub/resolve", ["repo": text], timeout: 30)
        guard let j = r.json else {
            return ("", HubRepoInfo(), r.error ?? "服务无响应（确认推理服务在运行）")
        }
        return parseResolve(j)
    }

    static func parseResolve(_ j: [String: Any]) -> (repo: String, info: HubRepoInfo, error: String?) {
        if let err = j["error"] as? String { return ("", HubRepoInfo(), err) }
        var info = HubRepoInfo(sizeGB: j["size_gb"] as? Double ?? 0,
                               files: j["files"] as? Int ?? 0,
                               mlxReady: j["mlx_ready"] as? Bool ?? false)
        info.format = j["format"] as? String ?? ""
        info.variants = ((j["variants"] as? [[String: Any]]) ?? []).compactMap { d in
            guard let name = d["name"] as? String else { return nil }
            return GGUFVariant(name: name, sizeGB: d["size_gb"] as? Double ?? 0,
                               supported: d["supported"] as? Bool ?? true,
                               reason: d["reason"] as? String ?? "")
        }
        // 视觉投影文件：服务端给文件名或明细，有值即算
        switch j["mmproj"] {
        case let s as String:          info.hasMMProj = !s.isEmpty
        case let b as Bool:            info.hasMMProj = b
        case let a as [Any]:           info.hasMMProj = !a.isEmpty
        case is [String: Any]:         info.hasMMProj = true
        default:                       info.hasMMProj = false
        }
        return (j["repo"] as? String ?? "", info, nil)
    }

    /// variant：只下 GGUF 仓库里的这一个量化版本
    static func hubDownload(_ repo: String, variant: String = "") -> String {
        // 用 postDetailed：普通 post 把超时、连不上、返回非 JSON 三类失败
        // 统统变成 nil，上层只能报「无响应」，出问题毫无线索。
        var body: [String: Any] = ["repo": repo]
        if !variant.isEmpty { body["variant"] = variant }
        let r = postDetailed("/hub/download", body, timeout: 60)
        guard let j = r.json else {
            return "启动失败：\(r.error ?? "服务无响应，确认推理服务在运行")"
        }
        if (j["ok"] as? Bool) == true {
            return "已开始下载 \(repo)" + (variant.isEmpty ? "" : "（\(variant)）")
        }
        return (j["error"] as? String) ?? "下载启动失败（服务端未说明原因）"
    }

    static func hubStop() -> String {
        guard let j = post("/hub/stop", [:], timeout: 30) else { return "无响应" }
        return (j["message"] as? String) ?? (j["error"] as? String) ?? ""
    }

    static func hubStatus() -> DownloadState {
        guard let j = get("/hub/status", timeout: 10) else { return DownloadState() }
        var s = DownloadState()
        s.status = j["status"] as? String ?? "idle"
        s.repo = j["repo"] as? String ?? ""
        s.variant = j["variant"] as? String ?? ""
        s.sizeGB = j["size_gb"] as? Double ?? 0
        s.totalGB = j["total_gb"] as? Double ?? 0
        s.percent = j["percent"] as? Double ?? 0
        s.speedMBps = j["speed_mbps"] as? Double ?? 0
        s.elapsed = j["elapsed_s"] as? Int ?? 0
        s.stalled = j["stalled_s"] as? Int ?? 0
        s.warning = j["warning"] as? String
        s.log = j["log"] as? String ?? ""
        return s
    }
}
