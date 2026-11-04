import SwiftUI
import AppKit

struct MenuView: View {
    @ObservedObject var c: SystemMonitor
    @ObservedObject var s: MLXServerController
    @ObservedObject var u: Updater
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            if u.behind > 0 || u.updating || u.progress != nil {
                updateBanner.padding(.top, 10)
            }
            Divider().padding(.vertical, 10)
            ServerPanel(s: s)
            if let e = s.lastError { errorRow(e) }
            Divider().padding(.vertical, 10)
            // 系统级功能入口，做成图标格子，比一行小字醒目得多
            ActionGrid(s: s)
            Divider().padding(.vertical, 10)
            clientsSection
            Divider().padding(.vertical, 10)
            memoryRow
            Divider().padding(.vertical, 10)
            footer
        }
        .padding(14)
        .frame(width: 330)
        // 面板开着时刷得勤，关上后慢下来（见 SystemMonitor、MLXServerController 的轮询）
        .onAppear { c.setPanelOpen(true); s.setViewing(panel: true) }
        .onDisappear { c.setPanelOpen(false); s.setViewing(panel: false) }
    }

    // MARK: 更新

    /// 紧贴标题显示，比藏在底部一行小字醒目。三种样子：有新版本（点「更新」）、
    /// 更新中（第几步 + 进度条）、更新结束（成功，或失败原因 +「查看日志」「重试」）
    @ViewBuilder
    private var updateBanner: some View {
        if u.updating, let p = u.progress {
            updateRunning(p)
        } else if let p = u.progress, p.state != .running {
            updateResult(p)
        } else {
            updateAvailable
        }
    }

    private var updateAvailable: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Image(systemName: "arrow.down.circle.fill")
                    .foregroundStyle(.blue)
                VStack(alignment: .leading, spacing: 1) {
                    Text("有新版本 · 落后 \(u.behind) 个提交")
                        .font(.system(size: 11.5, weight: .medium))
                    Text("更新会重启推理服务（缓存先存盘），正在跑的请求会中断")
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Button("更新") { u.update() }
                    .controlSize(.small)
                    .buttonStyle(.borderedProminent)
            }
            ForEach(u.summary.prefix(3), id: \.self) { line in
                Text("· " + line)
                    .font(.system(size: 9.5))
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
            }
        }
        .padding(9)
        .background(RoundedRectangle(cornerRadius: 7).fill(Color.blue.opacity(0.08)))
    }

    private func updateRunning(_ p: UpdateProgress) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                VStack(alignment: .leading, spacing: 1) {
                    Text(p.step > 0 ? "正在更新 · 第 \(p.step)/\(p.total) 步" : "正在更新…")
                        .font(.system(size: 11.5, weight: .medium))
                    Text(p.title)
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Button("日志") { u.openLog() }
                    .controlSize(.small)
            }
            // 已做完的步数；当前这步做到一半算半步，进度条不会停在 0
            ProgressView(value: Double(max(p.step, 1)) - 0.5, total: Double(max(p.total, 1)))
                .progressViewStyle(.linear)
            Text("菜单栏应用会在编译完后自动重启一次，之后接着显示进度")
                .font(.system(size: 9))
                .foregroundStyle(.tertiary)
        }
        .padding(9)
        .background(RoundedRectangle(cornerRadius: 7).fill(Color.blue.opacity(0.08)))
    }

    private func updateResult(_ p: UpdateProgress) -> some View {
        let failed = p.state == .failed
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: failed ? "xmark.octagon.fill" : "checkmark.circle.fill")
                    .foregroundStyle(failed ? .red : .green)
                VStack(alignment: .leading, spacing: 2) {
                    Text(failed ? (p.step > 0 ? "更新失败（第 \(p.step)/\(p.total) 步）" : "更新失败")
                                : "更新完成 · \(AppVersion.display)")
                        .font(.system(size: 11.5, weight: .medium))
                    Text(p.message)
                        .font(.system(size: 9.5))
                        .foregroundStyle(failed ? .primary : .secondary)
                        .lineLimit(5)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
                Spacer()
                Button {
                    u.dismiss()
                } label: {
                    Image(systemName: "xmark").font(.system(size: 9, weight: .semibold))
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .help("关闭")
            }
            if failed {
                HStack(spacing: 8) {
                    Button("查看日志") { u.openLog() }
                    Button("重试") { u.update(force: true) }
                        .buttonStyle(.borderedProminent)
                }
                .controlSize(.small)
            }
        }
        .padding(9)
        .background(RoundedRectangle(cornerRadius: 7)
            .fill((failed ? Color.red : Color.green).opacity(0.08)))
    }

    // MARK: 标题

    private var header: some View { PanelHeader() }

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
                            .fill(Color.green.opacity(0.7))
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

    // MARK: 内存

    private var memoryRow: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(s.running ? "模型内存" : "系统 wired")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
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

    /// 服务在跑时显示 splash 的真实占用；否则退回系统 wired。
    /// 系统 wired 不反映 Metal 的统一内存分配，只能当粗略参考。
    /// 一律按 GiB：128GB 的机器总量显示 128，十进制会显示成 137
    private var memText: String {
        if s.running, s.stats.mlxActiveGB > 0 {
            let total = s.stats.systemTotalGB > 0 ? s.stats.systemTotalGB : c.totalGB
            return String(format: "%.1f / %.0f GiB", s.stats.mlxActiveGB, total)
        }
        return String(format: "%.1f / %.0f GiB", c.wiredGB, c.totalGB)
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

/// 面板标题：应用图标与名字，和访达里的图标、网页界面的标志是同一套
struct PanelHeader: View {
    var icon: NSImage?          // 不给就用应用自己的图标（在 body 里取：旧 SDK 上默认值不在主线程隔离里）
    @State private var copied = false

    var body: some View {
        HStack(spacing: 8) {
            Image(nsImage: icon ?? NSApp.applicationIconImage)
                .resizable()
                .frame(width: 22, height: 22)
            VStack(alignment: .leading, spacing: 0) {
                Text("Axis Model")
                    .font(.system(size: 13, weight: .semibold))
                Text("本地模型")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            Spacer()
            // 复制 Claude Code 等客户端的接入配置，免得回头翻安装输出或 README
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(Target.clientConfig(), forType: .string)
                copied = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
            } label: {
                Label(copied ? "已复制" : "接入配置", systemImage: copied ? "checkmark" : "link")
                    .font(.system(size: 11))
            }
            .buttonStyle(.plain)
            .foregroundStyle(copied ? AnyShapeStyle(.green) : AnyShapeStyle(.secondary))
            .help("复制 Claude Code、OpenAI 兼容客户端接入本服务的配置")
        }
    }
}
