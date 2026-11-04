import SwiftUI
import AppKit

/// 请求上下文查看器：左侧列表，右侧完整 JSON
struct ContextsView: View {
    @ObservedObject var s: MLXServerController
    @State private var selected: String?
    @State private var detail: String = ""
    @State private var loading = false
    @State private var copied = false

    var body: some View {
        HSplitView {
            list
                .frame(minWidth: 250, idealWidth: 300, maxWidth: 380)
            detailPane
                .frame(minWidth: 420)
        }
        .frame(minWidth: 780, minHeight: 480)
        .onAppear { s.refreshContexts(); s.setViewing(contexts: true) }
        .onDisappear { s.setViewing(contexts: false) }
        // 累计请求数随 2 秒一次的轮询更新：变了就说明有请求刚完成，窗口开着时自动跟上
        .onChange(of: s.stats.totalRequests) { _, _ in s.refreshContexts() }
    }

    // MARK: 列表

    private var list: some View {
        VStack(spacing: 0) {
            HStack {
                Text("最近请求")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                Button {
                    s.refreshContexts()
                } label: {
                    Image(systemName: "arrow.clockwise").font(.system(size: 10))
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            Divider()

            if s.contexts.isEmpty {
                VStack(spacing: 6) {
                    Spacer()
                    Image(systemName: "tray").font(.system(size: 22)).foregroundStyle(.tertiary)
                    Text("还没有请求记录").font(.system(size: 11)).foregroundStyle(.secondary)
                    Text("服务运行后，客户端每次调用都会记录在这里")
                        .font(.system(size: 10)).foregroundStyle(.tertiary)
                        .multilineTextAlignment(.center).padding(.horizontal, 20)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(s.contexts) { c in
                            row(c)
                                .background(selected == c.id ? Color.accentColor.opacity(0.15) : .clear)
                                .contentShape(Rectangle())
                                .onTapGesture { select(c.id) }
                            Divider().opacity(0.3)
                        }
                    }
                }
            }
        }
    }

    private func row(_ c: RequestSummary) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text(timeText(c.time))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                if c.stopReason == "tool_use" {
                    Text("工具")
                        .font(.system(size: 8))
                        .padding(.horizontal, 4).padding(.vertical, 1)
                        .background(Color.purple.opacity(0.2))
                        .clipShape(Capsule())
                }
                Spacer()
                Text(String(format: "%.1fs", c.duration))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.tertiary)
            }
            HStack(spacing: 8) {
                Label("\(c.inputTokens)", systemImage: "arrow.down")
                    .font(.system(size: 9)).foregroundStyle(.blue)
                if c.cachedTokens > 0 {
                    Text("缓存 \(pct(c))%")
                        .font(.system(size: 9)).foregroundStyle(.green)
                }
                Label("\(c.outputTokens)", systemImage: "arrow.up")
                    .font(.system(size: 9)).foregroundStyle(.purple)
                // 首字时间和纯生成速度分开看：总 t/s 把预填也算进去，长上下文时看不出是哪段慢
                if let t = c.ttft {
                    Text("首字 " + ServerPanel.secondsText(t))
                        .font(.system(size: 9)).foregroundStyle(.tertiary)
                }
                if let d = c.decodeTps {
                    Text(String(format: "生成 %.0f t/s", d))
                        .font(.system(size: 9)).foregroundStyle(.tertiary)
                }
            }
            Text(c.preview.replacingOccurrences(of: "\n", with: " ").prefix(70) + "…")
                .font(.system(size: 9))
                .foregroundStyle(.tertiary)
                .lineLimit(1)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
    }

    private func pct(_ c: RequestSummary) -> Int {
        c.inputTokens > 0 ? Int(Double(c.cachedTokens) / Double(c.inputTokens) * 100) : 0
    }

    private func timeText(_ t: Double) -> String {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f.string(from: Date(timeIntervalSince1970: t))
    }

    // MARK: 详情

    private var detailPane: some View {
        VStack(spacing: 0) {
            HStack {
                Text(selected == nil ? "完整上下文" : "完整上下文 · " + String(selected!.prefix(8)))
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                if loading { ProgressView().controlSize(.small) }
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(detail, forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                } label: {
                    Label(copied ? "已复制" : "复制", systemImage: copied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 11))
                }
                .disabled(detail.isEmpty)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            Divider()

            if detail.isEmpty {
                VStack(spacing: 6) {
                    Spacer()
                    Image(systemName: "doc.text.magnifyingglass")
                        .font(.system(size: 24)).foregroundStyle(.tertiary)
                    Text("选择左侧的请求查看完整内容")
                        .font(.system(size: 11)).foregroundStyle(.secondary)
                    Text("包含客户端发来的原始 messages / system / tools 与模型原始输出")
                        .font(.system(size: 10)).foregroundStyle(.tertiary)
                        .multilineTextAlignment(.center)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
            } else {
                ScrollView {
                    Text(detail)
                        .font(.system(size: 10.5, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                }
            }
        }
    }

    private func select(_ id: String) {
        selected = id
        loading = true
        detail = ""
        Task.detached(priority: .userInitiated) {
            let text = ServerAPI.contextDetail(id) ?? "(读取失败)"
            await MainActor.run {
                detail = text
                loading = false
            }
        }
    }
}
