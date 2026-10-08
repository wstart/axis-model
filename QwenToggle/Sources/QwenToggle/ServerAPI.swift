import Foundation

/// 自建 MLX 服务的运行时数据
struct ServerStats: Sendable, Equatable {
    var rpm: Double = 0
    var tpmIn: Int = 0
    var tpmOut: Int = 0
    var tpmTotal: Int = 0
    var cacheHitRate: Double = 0
    var cacheHits: Int = 0
    var cacheMisses: Int = 0
    var totalRequests: Int = 0
    var totalIn: Int = 0
    var totalOut: Int = 0
    var uptime: Double = 0
    var windowRequests: Int = 0
    var cacheSlots: Int = 0        // 已占用的缓存槽
    var cacheMaxSlots: Int = 0     // 槽位上限
    var cacheEvictions: Int = 0
    var cachedTokensTotal: Int = 0
    // MLX 用统一内存，分配不计入系统 wired，必须读服务进程内部的计数
    var mlxActiveGB: Double = 0     // 模型权重 + KV cache
    var mlxCacheGB: Double = 0      // 分配器缓存，可回收
    var mlxPeakGB: Double = 0       // 历史峰值
    var processRssGB: Double = 0
    var systemTotalGB: Double = 0
}

struct SamplingConfig: Sendable, Equatable {
    var temperature: Double = 0.7
    var topP: Double = 0.8
    var topK: Int = 20
    var minP: Double = 0.0
    var repetitionPenalty: Double = 1.05
    var maxTokens: Int = 4096
    /// 与服务端默认值保持一致，否则首次同步会互相覆盖
    var enableThinking: Bool = false
    var includeThinking: Bool = false

    var asJSON: [String: Any] {
        [
            "temperature": temperature,
            "top_p": topP,
            "top_k": topK,
            "min_p": minP,
            "repetition_penalty": repetitionPenalty,
            "max_tokens": maxTokens,
            "enable_thinking": enableThinking,
            "include_thinking": includeThinking,
        ]
    }
}

/// 可切换的本地模型
struct AvailableModel: Identifiable, Sendable, Equatable {
    let id: String
    let path: String
    let sizeGB: Double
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
    let tps: Double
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

    /// /health 的三种结果。模型加载期间服务还没开始监听，探到的是 down；
    /// 加载失败后服务照常监听但没有模型，是 standby（error 说明原因）。
    enum Health: Sendable, Equatable {
        case down
        case standby(error: String)
        case ok(model: String)

        /// 服务进程在、管理接口（下载、切模型）可用
        var reachable: Bool { if case .down = self { return false }; return true }
        /// 模型已加载，可以推理
        var ready: Bool { if case .ok = self { return true }; return false }
    }

    static func health() -> Health {
        guard let j = get("/health", timeout: 2) else { return .down }
        if (j["status"] as? String) == "ok" {
            return .ok(model: j["model"] as? String ?? "")
        }
        return .standby(error: j["error"] as? String ?? "")
    }

    static func stats() -> ServerStats? {
        guard let j = get("/stats") else { return nil }
        var s = ServerStats()
        s.rpm = j["rpm"] as? Double ?? 0
        s.tpmIn = j["tpm_in"] as? Int ?? 0
        s.tpmOut = j["tpm_out"] as? Int ?? 0
        s.tpmTotal = j["tpm_total"] as? Int ?? 0
        s.cacheHitRate = j["cache_hit_rate"] as? Double ?? 0
        s.cacheHits = j["cache_hits"] as? Int ?? 0
        s.cacheMisses = j["cache_misses"] as? Int ?? 0
        s.totalRequests = j["total_requests"] as? Int ?? 0
        s.totalIn = j["total_in"] as? Int ?? 0
        s.totalOut = j["total_out"] as? Int ?? 0
        s.uptime = j["uptime"] as? Double ?? 0
        s.windowRequests = j["window_requests"] as? Int ?? 0
        s.cacheSlots = j["cache_slots"] as? Int ?? 0
        s.cacheMaxSlots = j["cache_max_slots"] as? Int ?? 0
        s.cacheEvictions = j["cache_evictions"] as? Int ?? 0
        s.cachedTokensTotal = j["cached_tokens_in_cache"] as? Int ?? 0
        s.mlxActiveGB = j["mlx_active_gb"] as? Double ?? 0
        s.mlxCacheGB = j["mlx_cache_gb"] as? Double ?? 0
        s.mlxPeakGB = j["mlx_peak_gb"] as? Double ?? 0
        s.processRssGB = j["process_rss_gb"] as? Double ?? 0
        s.systemTotalGB = j["system_total_gb"] as? Double ?? 0
        return s
    }

    static func config() -> SamplingConfig? {
        guard let j = get("/config") else { return nil }
        var c = SamplingConfig()
        c.temperature = j["temperature"] as? Double ?? c.temperature
        c.topP = j["top_p"] as? Double ?? c.topP
        c.topK = j["top_k"] as? Int ?? c.topK
        c.minP = j["min_p"] as? Double ?? c.minP
        c.repetitionPenalty = j["repetition_penalty"] as? Double ?? c.repetitionPenalty
        c.maxTokens = j["max_tokens"] as? Int ?? c.maxTokens
        c.enableThinking = j["enable_thinking"] as? Bool ?? c.enableThinking
        c.includeThinking = j["include_thinking"] as? Bool ?? c.includeThinking
        return c
    }

    /// 返回变更说明，便于写日志
    static func updateConfig(_ c: SamplingConfig) -> [String] {
        guard let j = post("/config", c.asJSON) else { return [] }
        return j["changed"] as? [String] ?? []
    }

    static func clearCache() -> Bool {
        post("/cache/clear", [:])?["ok"] as? Bool ?? false
    }

    /// 把前缀缓存写盘，重启后可直接恢复
    static func saveCache() -> Bool {
        post("/cache/save", [:], timeout: 120)?["ok"] as? Bool ?? false
    }

    /// 扫描到的可用模型 + 当前在用的
    static func availableModels() -> (current: String, models: [AvailableModel]) {
        guard let j = get("/models/available", timeout: 5) else { return ("", []) }
        let cur = j["current"] as? String ?? ""
        let arr = (j["models"] as? [[String: Any]]) ?? []
        return (cur, arr.compactMap { d in
            guard let id = d["id"] as? String, let p = d["path"] as? String else { return nil }
            return AvailableModel(id: id, path: p, sizeGB: d["size_gb"] as? Double ?? 0)
        })
    }

    /// 切换模型。加载要几十秒，超时给足。
    static func switchModel(_ m: AvailableModel) -> String {
        let j = post("/model/switch", ["path": m.path, "model_id": m.id], timeout: 600)
        return (j?["message"] as? String) ?? "切换失败（无响应）"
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

    /// 按绝对路径切换模型（不要求在扫描目录内）
    static func switchToPath(_ path: String, id: String) -> String {
        let j = post("/model/switch", ["path": path, "model_id": id], timeout: 900)
        return (j?["message"] as? String) ?? "切换失败（无响应）"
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
                tps: d["tps"] as? Double ?? 0,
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
}

struct DownloadState: Sendable, Equatable {
    var status: String = "idle"      // idle / running / done / stopped
    var repo: String = ""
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

    var name: String { repo.split(separator: "/").last.map(String.init) ?? repo }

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
            return ("", HubRepoInfo(), r.error ?? "服务无响应（确认 MLX 服务在运行）")
        }
        if let err = j["error"] as? String { return ("", HubRepoInfo(), err) }
        return (j["repo"] as? String ?? "",
                HubRepoInfo(sizeGB: j["size_gb"] as? Double ?? 0,
                            files: j["files"] as? Int ?? 0,
                            mlxReady: j["mlx_ready"] as? Bool ?? false),
                nil)
    }

    static func hubDownload(_ repo: String) -> String {
        // 用 postDetailed：普通 post 把超时、连不上、返回非 JSON 三类失败
        // 统统变成 nil，上层只能报「无响应」，出问题毫无线索。
        let r = postDetailed("/hub/download", ["repo": repo], timeout: 60)
        guard let j = r.json else {
            return "启动失败：\(r.error ?? "服务无响应，确认 MLX 服务在运行")"
        }
        if (j["ok"] as? Bool) == true { return "已开始下载 \(repo)" }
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
