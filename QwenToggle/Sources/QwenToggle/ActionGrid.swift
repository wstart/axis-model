import SwiftUI

/// 系统级功能入口。
/// 之前是一行 10pt 纯文本，既不显眼也不好点；改成图标+文字的等宽格子，
/// 有明确的点击区域和悬停反馈。
struct ActionGrid: View {
    @ObservedObject var s: MLXServerController
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        HStack(spacing: 6) {
            // 打开的是浏览器，不把本应用拉回前台
            item("网页", "globe", .teal, caption: webCaption, activate: false) {
                s.openWeb()
            }
            item("模型库", "shippingbox.fill", .orange,
                 progress: s.download.running ? s.download.percent / 100 : nil,
                 caption: downloadCaption) {
                openWindow(id: "hub")
            }
            item("上下文", "doc.text.magnifyingglass", .blue) {
                s.refreshContexts()
                openWindow(id: "contexts")
            }
            item("设置", "slider.horizontal.3", .purple) {
                openWindow(id: "settings")
            }
            item("日志", "list.bullet.rectangle.portrait", .green) {
                openWindow(id: "log")
            }
        }
    }

    /// 网页界面没就绪时在格子下方说一声；服务连不上、旧服务不报时不显示
    private var webCaption: String? {
        switch s.health.web {
        case "", "running": return nil
        case "starting":    return "启动中"
        case "stuck":       return "无响应"
        default:            return s.health.reachable ? "未运行" : nil
        }
    }

    /// 下载中在格子下方显示「45% · 8.2MB/s」，卡住时改显示警示
    private var downloadCaption: String? {
        guard s.download.running else { return nil }
        if s.download.warning != nil { return "疑似卡住" }
        let pct = s.download.percent
        let spd = s.download.speedMBps
        if pct <= 0 { return "准备中…" }
        return String(format: "%.0f%% · %.1fMB/s", pct, spd)
    }

    private func item(_ title: String, _ icon: String, _ tint: Color,
                      progress: Double? = nil, caption: String? = nil, activate: Bool = true,
                      action: @escaping () -> Void) -> some View {
        ActionButton(title: title, icon: icon, tint: tint,
                     progress: progress, caption: caption) {
            action()
            if activate { NSApp.activate(ignoringOtherApps: true) }
        }
    }
}

private struct ActionButton: View {
    let title: String
    let icon: String
    let tint: Color
    var progress: Double?      // 0…1，有值时图标外圈画进度环
    var caption: String?       // 图标下方的一行状态，如「45% · 8.2MB/s」
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            VStack(spacing: 3) {
                ZStack {
                    if let p = progress {
                        // 进度环绕着图标，不遮挡，余光就能看到进展
                        Circle()
                            .stroke(tint.opacity(0.18), lineWidth: 2)
                            .frame(width: 24, height: 24)
                        Circle()
                            .trim(from: 0, to: max(0.02, min(1, p)))
                            .stroke(tint, style: StrokeStyle(lineWidth: 2, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                            .frame(width: 24, height: 24)
                            .animation(.easeInOut(duration: 0.3), value: p)
                    }
                    Image(systemName: icon)
                        .font(.system(size: progress == nil ? 15 : 12))
                        .foregroundStyle(tint)
                }
                .frame(height: 26)

                Text(title)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(.primary)

                if let c = caption {
                    Text(c)
                        .font(.system(size: 8.5, weight: .medium, design: .rounded))
                        .foregroundStyle(tint)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, caption == nil ? 9 : 7)
            .background(
                RoundedRectangle(cornerRadius: 7)
                    .fill(hovering ? tint.opacity(0.16) : Color.secondary.opacity(0.08))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 7)
                    .stroke(hovering ? tint.opacity(0.45) : Color.clear, lineWidth: 1)
            )
            .contentShape(RoundedRectangle(cornerRadius: 7))
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
    }
}
