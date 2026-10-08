import SwiftUI
import AppKit

struct MenuView: View {
    @ObservedObject var c: LMSController
    @ObservedObject var s: MLXServerController
    @ObservedObject var u: Updater
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            if u.behind > 0 || u.updating {
                updateBanner.padding(.top, 10)
            }
            Divider().padding(.vertical, 10)
            ServerPanel(s: s)
            Divider().padding(.vertical, 10)
            // 系统级功能入口，做成图标格子，比一行小字醒目得多
            ActionGrid(s: s)
            Divider().padding(.vertical, 10)
            clientsSection
            Divider().padding(.vertical, 10)
            memoryRow
            Divider().padding(.vertical, 10)
            lmStudioSection
            Divider().padding(.vertical, 10)
            loginItemRow
            Divider().padding(.vertical, 10)
            footer
        }
        .padding(14)
        .frame(width: 330)
        .onAppear { loginItemOn = LoginItem.enabled }
    }

    // MARK: 登录项

    @State private var loginItemOn = false

    /// 推理服务由 launchd 开机自启，但菜单栏应用不是——没有它就看不到状态、
    /// 停不了服务。首次启动已自动注册，这里给个开关让用户能关掉。
    private var loginItemRow: some View {
        HStack {
            Text("登录时启动菜单栏应用")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Spacer()
            Toggle("", isOn: $loginItemOn)
                .toggleStyle(.switch)
                .controlSize(.mini)
                .labelsHidden()
                .onChange(of: loginItemOn) { _, on in
                    if !LoginItem.set(on) { loginItemOn = LoginItem.enabled }
                }
        }
    }

    // MARK: 更新

    /// 有新版本时紧贴标题显示，比藏在底部一行小字醒目；点「更新」会重启服务与本应用
    private var updateBanner: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Image(systemName: "arrow.down.circle.fill")
                    .foregroundStyle(.blue)
                VStack(alignment: .leading, spacing: 1) {
                    Text(u.updating ? "正在更新…" : "有新版本 · 落后 \(u.behind) 个提交")
                        .font(.system(size: 11.5, weight: .medium))
                    Text(u.updating ? "服务与本应用稍后会自动重启"
                                    : "更新会重启推理服务（缓存先存盘），正在跑的请求会中断")
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                if u.updating {
                    ProgressView().controlSize(.small)
                } else {
                    Button("更新") { u.update() }
                        .controlSize(.small)
                        .buttonStyle(.borderedProminent)
                }
            }
            if !u.summary.isEmpty && !u.updating {
                ForEach(u.summary.prefix(3), id: \.self) { line in
                    Text("· " + line)
                        .font(.system(size: 9.5))
                        .foregroundStyle(.tertiary)
                        .lineLimit(1)
                }
            }
        }
        .padding(9)
        .background(RoundedRectangle(cornerRadius: 7).fill(Color.blue.opacity(0.08)))
    }

    // MARK: 标题

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: "cpu")
                .foregroundStyle(.secondary)
            Text("本地模型")
                .font(.system(size: 13, weight: .semibold))
            Spacer()
            if c.busy {
                ProgressView().controlSize(.small)
            }
        }
    }

    // MARK: LM Studio（备选后端，默认折叠）

    @State private var showLMStudio = false

    private var lmStudioSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) { showLMStudio.toggle() }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: showLMStudio ? "chevron.down" : "chevron.right")
                        .font(.system(size: 8))
                    Text("LM Studio（备选）")
                        .font(.system(size: 11))
                    if c.serverOn || c.modelLoaded {
                        Circle().fill(Color.orange).frame(width: 5, height: 5)
                    }
                    Spacer()
                }
                .foregroundStyle(.secondary)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if showLMStudio {
                serverRow
                modelCard
                if s.running && (c.serverOn || c.modelLoaded) {
                    Text("两个后端都占着 1234 端口，同时开会冲突")
                        .font(.system(size: 9))
                        .foregroundStyle(.orange)
                }
            }
        }
    }

    private var serverRow: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(c.serverOn ? Color.green : Color.secondary.opacity(0.4))
                .frame(width: 7, height: 7)
            VStack(alignment: .leading, spacing: 1) {
                Text("LM Studio 服务")
                    .font(.system(size: 11, weight: .medium))
                Text(c.serverOn ? "运行中 · 端口 1234" : "已停止")
                    .font(.system(size: 9))
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button(c.serverOn ? "停止" : "启动") { c.toggleServer() }
                .controlSize(.small)
                .disabled(c.busy)
        }
    }

    // MARK: 模型卡片

    private var modelCard: some View {
        VStack(alignment: .leading, spacing: 9) {
            if c.loaded.isEmpty {
                HStack(spacing: 8) {
                    Circle()
                        .fill(Color.secondary.opacity(0.4))
                        .frame(width: 7, height: 7)
                    Text("未加载模型")
                        .font(.system(size: 12, weight: .medium))
                    Spacer()
                }
            }
            ForEach(c.loaded) { m in
                HStack(spacing: 8) {
                    Circle()
                        .fill(statusColor(m.status))
                        .frame(width: 7, height: 7)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(m.name)
                            .font(.system(size: 12, weight: .medium))
                            .lineLimit(1)
                        Text(subtitle(m))
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    Spacer()
                    Button { c.unload(m) } label: {
                        Image(systemName: "eject.fill").font(.system(size: 9))
                    }
                    .controlSize(.small)
                    .disabled(c.busy)
                    .help("卸载")
                }
            }

            // 列表就是 LM Studio 里已有的模型（lms ls），这里不另行指定
            Menu {
                ForEach(c.available) { m in
                    let on = c.loaded.contains { $0.key == m.key }
                    Button { c.load(m) } label: {
                        HStack {
                            if on { Image(systemName: "checkmark") }
                            Text("\(m.name)  ·  \(m.sizeText)")
                        }
                    }
                    .disabled(on)
                }
                if c.available.isEmpty {
                    Text("LM Studio 里还没有模型")
                }
                Divider()
                Button("刷新列表") { c.refreshAvailable() }
            } label: {
                Label(c.busy ? c.busyLabel : "加载模型", systemImage: "play.fill")
                    .font(.system(size: 12, weight: .medium))
            }
            .menuStyle(.button)
            .disabled(c.busy || !c.serverOn)

            if !c.serverOn {
                Text("需要先启动 LM Studio 服务")
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
            }
        }
    }

    private func statusColor(_ status: String) -> Color {
        switch status {
        case "GENERATING", "PROCESSINGPROMPT": return .blue
        default: return .green
        }
    }

    private func subtitle(_ m: LMSModel) -> String {
        var parts = [m.sizeText]
        switch m.status {
        case "GENERATING": parts.append("生成中")
        case "PROCESSINGPROMPT": parts.append("处理提示中")
        default: parts.append("就绪")
        }
        if m.context > 0 {
            parts.append("\(m.context / 1024)K 上下文")
        }
        return parts.joined(separator: " · ")
    }

    // MARK: 错误

    private func errorRow(_ msg: String) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 10))
                .foregroundStyle(.orange)
            Text(msg)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .lineLimit(3)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.top, 8)
    }

    // MARK: 谁在用

    private var clientsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("连接的客户端")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(c.clients.count)")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(c.clients.isEmpty ? .secondary : .primary)
            }

            if c.clients.isEmpty {
                Text("当前无人连接")
                    .font(.system(size: 10))
                    .foregroundStyle(.tertiary)
            } else {
                ForEach(c.clients) { cl in
                    HStack(spacing: 6) {
                        Circle()
                            .fill(busyClient(cl) ? Color.blue : Color.green.opacity(0.7))
                            .frame(width: 5, height: 5)
                        Text(cl.display)
                            .font(.system(size: 11))
                            .lineLimit(1)
                        if cl.conns > 1 {
                            Text("×\(cl.conns)")
                                .font(.system(size: 9))
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text("PID \(cl.id)")
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.tertiary)
                    }
                }
            }
        }
    }

    /// 模型正在忙且只有这一个客户端时，认为就是它在占用
    private func busyClient(_ cl: ClientInfo) -> Bool {
        (c.modelStatus == "GENERATING" || c.modelStatus == "PROCESSINGPROMPT")
            && c.clients.count == 1
    }

    // MARK: 内存

    private var memoryRow: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(s.running ? "模型内存" : "系统 wired")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                if s.running && s.stats.mlxCacheGB > 0.1 {
                    Text("+\(String(format: "%.1f", s.stats.mlxCacheGB))G 可回收")
                        .font(.system(size: 9))
                        .foregroundStyle(.tertiary)
                }
                Spacer()
                Text(memText)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.secondary.opacity(0.15))
                    Capsule()
                        .fill(memColor)
                        .frame(width: max(2, geo.size.width * ratio))
                }
            }
            .frame(height: 4)
        }
    }

    /// 服务在跑时显示 MLX 的真实占用；否则退回系统 wired。
    /// 系统 wired 不反映 MLX 的统一内存分配，只能当粗略参考。
    private var memText: String {
        if s.running, s.stats.mlxActiveGB > 0 {
            let total = s.stats.systemTotalGB > 0 ? s.stats.systemTotalGB : c.totalGB
            return String(format: "%.1f / %.0f GB", s.stats.mlxActiveGB, total)
        }
        return String(format: "%.1f / %.0f GB", c.wiredGB, c.totalGB)
    }

    private var ratio: Double {
        if s.running, s.stats.mlxActiveGB > 0 {
            let total = s.stats.systemTotalGB > 0 ? s.stats.systemTotalGB : c.totalGB
            return total > 0 ? min(1, s.stats.mlxActiveGB / total) : 0
        }
        guard c.totalGB > 0 else { return 0 }
        return min(1, c.wiredGB / c.totalGB)
    }

    private var memColor: Color {
        ratio > 0.85 ? .orange : .accentColor
    }

    // MARK: 底部

    private var updateHelp: String {
        if let e = u.error { return "上次检查失败：\(e)" }
        guard let t = u.lastChecked else { return "每 6 小时自动检查一次" }
        let f = DateFormatter(); f.dateFormat = "HH:mm"
        return u.behind > 0 ? "上次检查 \(f.string(from: t))" : "已是最新 · 上次检查 \(f.string(from: t))"
    }

    private var footer: some View {
        HStack {
            Button {
                c.refresh()
                s.refreshModels()
            } label: {
                Label("刷新", systemImage: "arrow.clockwise")
                    .font(.system(size: 11))
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)

            if u.available {
                Button {
                    u.check()
                } label: {
                    Label(u.checking ? "检查中…" : "检查更新", systemImage: "arrow.triangle.2.circlepath")
                        .font(.system(size: 11))
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .disabled(u.checking || u.updating)
                .padding(.leading, 10)
                .help(updateHelp)
            }

            Spacer()

            Text(AppVersion.display)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.tertiary)
                .help(AppVersion.detail)
                .textSelection(.enabled)

            Spacer()

            Button {
                NSApplication.shared.terminate(nil)
            } label: {
                Label("退出", systemImage: "power")
                    .font(.system(size: 11))
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
        }
    }

}
