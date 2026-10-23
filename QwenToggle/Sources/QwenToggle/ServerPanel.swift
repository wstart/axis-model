import SwiftUI
import AppKit

/// 菜单栏里的推理服务面板：状态 + 实时指标
struct ServerPanel: View {
    @ObservedObject var s: MLXServerController
    @Environment(\.openWindow) private var openWindow
    @State private var loadMessage: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 8) {
                Circle()
                    .fill(dotColor)
                    .frame(width: 7, height: 7)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Splash 推理服务")
                        .font(.system(size: 12, weight: .medium))
                    Text(subtitle)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                if s.starting || s.stopping {
                    ProgressView().controlSize(.small)
                } else {
                    // 待命态服务进程在跑，按钮应当是「停止」而不是「启动」
                    Button(s.running || s.standby ? "停止" : "启动") {
                        s.running || s.standby ? s.stop() : s.start()
                    }
                    .controlSize(.small)
                }
            }

            if s.showDownload {
                DownloadBanner(s: s, compact: true)
            }

            if s.standby {
                // 待命：服务活着但没模型。把原因摆出来，并给出选模型的入口
                VStack(alignment: .leading, spacing: 6) {
                    if !s.loadError.isEmpty {
                        Text(s.loadError)
                            .font(.system(size: 10))
                            .foregroundStyle(.orange)
                            .lineLimit(3)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    modelPicker
                }
            }

            if s.running {
                modelPicker
                if let m = loadMessage {
                    Text(m)
                        .font(.system(size: 10))
                        .foregroundStyle(m.contains("失败") || m.contains("不") ? .orange : .green)
                        .lineLimit(3)
                        .fixedSize(horizontal: false, vertical: true)
                }
                metrics
            }
        }
    }

    private var dotColor: Color {
        switch s.state {
        case .running:    return .green
        case .transition: return .orange
        case .standby:    return .yellow
        case .stopped:    return .secondary.opacity(0.4)
        }
    }

    private var subtitle: String {
        if s.stopping { return "停止中，正在把缓存写盘…" }
        if s.starting { return "启动中，加载模型…" }
        if s.standby { return "待命 · 未加载模型" }
        guard s.running else { return "已停止" }
        var parts = ["运行中"]
        if s.stats.uptime > 0 { parts.append("已运行 " + Self.uptimeText(s.stats.uptime)) }
        if !s.config.enableThinking { parts.append("思考已关") }
        return parts.joined(separator: " · ")
    }

    static func uptimeText(_ secs: Double) -> String {
        let m = Int(secs) / 60
        if m < 60 { return "\(m) 分钟" }
        if m < 60 * 24 { return String(format: "%.1f 小时", Double(m) / 60) }
        return String(format: "%.1f 天", Double(m) / 1440)
    }

    // 模型选择：手工切换，切换会清空缓存
    private var modelPicker: some View {
        HStack(spacing: 6) {
            Image(systemName: "shippingbox")
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
            if s.switching {
                Text("切换中…").font(.system(size: 11)).foregroundStyle(.orange)
                ProgressView().controlSize(.small)
            } else if s.models.isEmpty {
                Text(s.currentModel.isEmpty ? "—" : s.currentModel)
                    .font(.system(size: 11)).lineLimit(1)
            } else {
                Menu {
                    ForEach(s.models) { m in
                        Button {
                            if m.id != s.currentModel { s.switchTo(m) }
                        } label: {
                            HStack {
                                if m.id == s.currentModel { Image(systemName: "checkmark") }
                                // 菜单里空间宽松，给完整名 + 体积
                                Text("\(m.id)  ·  \(String(format: "%.1f", m.sizeGB))GB")
                            }
                        }
                    }
                    Divider()
                    Button("从目录加载…") { pickDirectory() }
                    Button("刷新列表") { s.refreshModels() }
                } label: {
                    Text(Self.shortModelName(s.currentModel))
                        .font(.system(size: 11))
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .menuStyle(.borderlessButton)
                .frame(maxWidth: 210, alignment: .leading)   // 不再 fixedSize，避免撑破面板
                .help(s.currentModel)                        // 完整名放悬停提示
            }
            Spacer(minLength: 0)
        }
    }

    /// 打开系统目录选择器，选中后校验并加载。
    /// 服务端本就支持任意路径，这里只是补上入口——模型未必都放在扫描目录里。
    private func pickDirectory() {
        let panel = NSOpenPanel()
        panel.title = "选择模型目录"
        panel.message = "选择包含 config.json 与 .safetensors 的 MLX 模型目录"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = URL(fileURLWithPath: Target.modelRoot)
        NSApp.activate(ignoringOtherApps: true)
        guard panel.runModal() == .OK, let url = panel.url else { return }
        s.loadFromPath(url.path) { msg in
            loadMessage = msg
            DispatchQueue.main.asyncAfter(deadline: .now() + 8) { loadMessage = nil }
        }
    }

    /// 模型名可能很长（如 Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-mlx-8bit），
    /// 直接显示会把菜单撑破。保留最能区分的部分：系列 + 规模 + 量化 + 关键标记。
    static func shortModelName(_ raw: String) -> String {
        if raw.isEmpty { return "选择模型" }
        if raw.count <= 26 { return raw }

        let lower = raw.lowercased()
        var parts: [String] = []

        // 系列与规模，如 Qwen3.6-35B-A3B
        if let m = raw.range(of: #"[Qq]wen[\d.]+-\d+B(-A\d+B)?"#, options: .regularExpression) {
            parts.append(String(raw[m]))
        } else {
            parts.append(String(raw.prefix(14)))
        }
        // 关键标记
        if lower.contains("abliterated") || lower.contains("uncensored") { parts.append("去围栏") }
        if lower.contains("instruct") { parts.append("Inst") }
        // 量化档位
        if let q = raw.range(of: #"(?i)(\d+(\.\d+)?bit|bf16|mxfp\d|oQ\d|OptiQ[-\w]*)"#,
                             options: .regularExpression) {
            parts.append(String(raw[q]))
        }
        let short = parts.joined(separator: "·")
        return short.count < raw.count ? short : String(raw.prefix(24)) + "…"
    }

    // 指标区。生成速度、首字延迟取最近若干次请求，命中率取累计：空闲时保留上次的值，
    // 不再像 60 秒窗口那样一闲就全是 0
    private var metrics: some View {
        VStack(spacing: 6) {
            HStack(spacing: 0) {
                stat("生成 tok/s", s.stats.decodeTps.map { String(format: "%.0f", $0) } ?? "—", .accentColor)
                divider
                stat("首字延迟", s.stats.ttftP50.map(Self.secondsText) ?? "—", .blue)
                divider
                stat("累计缓存命中", s.stats.cacheHitRateTotal.map { String(format: "%.0f%%", $0) } ?? "—",
                     cacheColor)
            }
            .padding(.vertical, 7)
            .background(Color.secondary.opacity(0.07))
            .clipShape(RoundedRectangle(cornerRadius: 6))

            if let w = s.stats.pressureWarning {
                Label(w, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 9.5))
                    .foregroundStyle(.orange)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            // 有请求在处理时这一行换成进度，位置不变，指标格子不会上下跳
            HStack {
                if let a = s.stats.activityText {
                    Text(a)
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(.blue)
                        .lineLimit(1)
                } else {
                    Text("累计 \(s.stats.totalRequests) 次请求")
                        .font(.system(size: 9))
                        .foregroundStyle(.tertiary)
                }
                Spacer()
            }
        }
    }

    /// 还没有请求时没有命中率可言，用中性色；低于一半才标橙
    private var cacheColor: Color {
        guard let r = s.stats.cacheHitRateTotal else { return .secondary }
        return r >= 50 ? .green : .orange
    }

    static func secondsText(_ t: Double) -> String {
        String(format: t < 10 ? "%.2fs" : "%.1fs", t)
    }

    private var divider: some View {
        Rectangle().fill(Color.secondary.opacity(0.15)).frame(width: 1, height: 22)
    }

    private func stat(_ label: String, _ value: String, _ color: Color) -> some View {
        VStack(spacing: 2) {
            Text(value)
                .font(.system(size: 13, weight: .semibold, design: .rounded))
                .foregroundStyle(color)
            Text(label)
                .font(.system(size: 8))
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
    }
}

// MARK: - 设置窗口

struct SettingsView: View {
    @ObservedObject var s: MLXServerController
    @State private var draft = SamplingConfig()
    @State private var loaded = false
    @State private var loginItemOn = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("采样参数")
                    .font(.system(size: 14, weight: .semibold))

                Toggle(isOn: $draft.enableThinking) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("启用思考模式")
                        Text("关闭后模型不再生成 <think> 段。实测同一问题 47→2 token、2.8→0.4 秒，答案一致；复杂推理任务建议开启。会覆盖客户端自己的思考设置，网页聊天同样生效。")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                Divider()

                slider("Temperature", value: $draft.temperature, range: 0...2, step: 0.05,
                       hint: "越低越确定。Qwen 建议：思考模式 0.6，普通 0.7")
                slider("Top P", value: $draft.topP, range: 0.05...1, step: 0.05,
                       hint: "核采样。Qwen 建议：思考模式 0.95，普通 0.8")
                stepperRow("Top K", value: $draft.topK, range: 0...200, step: 5,
                           hint: "候选词数量，Qwen 建议 20。0 表示不限制")
                // 这两项 Claude Code 用不上：Anthropic 协议没有 min_p，它每次又都自带 max_tokens
                slider("Min P", value: $draft.minP, range: 0...0.5, step: 0.01,
                       hint: "最小概率阈值，0 为关闭。仅对 OpenAI 协议客户端（dsh 等）生效")
                stepperRow("默认 max_tokens", value: $draft.maxTokens, range: 256...32768, step: 256,
                           hint: "客户端未指定时的输出上限。仅对 OpenAI 协议客户端（dsh 等）生效")

                HStack {
                    Button("恢复 Qwen 推荐值") {
                        // Qwen 官方推荐随思考模式而不同
                        draft.temperature = draft.enableThinking ? 0.6 : 0.7
                        draft.topP = draft.enableThinking ? 0.95 : 0.8
                        draft.topK = 20
                        draft.minP = 0
                    }
                    .help(draft.enableThinking ? "思考模式：0.6 / 0.95 / 20" : "非思考模式：0.7 / 0.8 / 20")
                    Spacer()
                    Button("应用") { s.apply(draft) }
                        .buttonStyle(.borderedProminent)
                        .disabled(draft == s.config)
                }
                .padding(.top, 4)

                if !s.running {
                    Text("服务未运行，修改不会生效")
                        .font(.system(size: 10))
                        .foregroundStyle(.orange)
                }

                Divider()

                // 推理服务由 launchd 开机自启，但菜单栏应用不是——没有它就看不到状态、
                // 停不了服务。首次启动已自动注册，这里给个开关让用户能关掉。
                Toggle(isOn: $loginItemOn) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("登录时启动菜单栏应用")
                        Text("推理服务本身随登录自动启动；关掉这项后，登录时不会出现菜单栏图标")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .onChange(of: loginItemOn) { _, on in
                    // 打开窗口时同步现状也会触发这里，状态没变就别再注册一遍
                    if on != LoginItem.enabled && !LoginItem.set(on) { loginItemOn = LoginItem.enabled }
                }
            }
            .padding(18)
        }
        .frame(width: 460, height: 560)
        .onAppear {
            if !loaded { draft = s.config; loaded = true }
            loginItemOn = LoginItem.enabled
        }
        .onChange(of: s.config) { _, new in if draft == SamplingConfig() { draft = new } }
    }

    private func slider(_ label: String, value: Binding<Double>,
                        range: ClosedRange<Double>, step: Double, hint: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(label).font(.system(size: 12))
                Spacer()
                Text(String(format: "%.2f", value.wrappedValue))
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range, step: step)
            Text(hint).font(.system(size: 9)).foregroundStyle(.tertiary)
        }
    }

    private func stepperRow(_ label: String, value: Binding<Int>,
                            range: ClosedRange<Int>, step: Int, hint: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(label).font(.system(size: 12))
                Spacer()
                Text("\(value.wrappedValue)")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(.secondary)
                Stepper("", value: value, in: range, step: step).labelsHidden()
            }
            Text(hint).font(.system(size: 9)).foregroundStyle(.tertiary)
        }
    }
}
