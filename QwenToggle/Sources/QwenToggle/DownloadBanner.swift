import SwiftUI

/// 下载进度条。
///
/// 此前它只存在于「模型库」对话框里，且仅在 running 时渲染——关掉对话框
/// 就完全看不到进度，下载结束也没有任何交代。现在抽成独立视图放进主面板
/// 常驻，并保留 done / stopped 的终态，用户始终知道下载到哪一步了。
struct DownloadBanner: View {
    @ObservedObject var s: MLXServerController
    /// 主面板里紧凑显示，对话框里可以宽松些
    var compact: Bool = false
    @State private var showLog = false

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            header
            if s.download.running {
                bar
                Text(detailLine)
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            if let w = s.download.warning {
                Label(w, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 9.5))
                    .foregroundStyle(.orange)
            }
            if !s.download.log.isEmpty {
                logSection
            }
        }
        .padding(.horizontal, compact ? 0 : 14)
        .padding(.vertical, compact ? 6 : 9)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(tint.opacity(0.08))
                .padding(.horizontal, compact ? -6 : 8)
        )
    }

    // MARK: 头部：图标 + 名称 + 操作

    private var header: some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.system(size: 10))
                .foregroundStyle(tint)
            Text(s.download.name)
                .font(.system(size: 11, weight: .medium))
                .lineLimit(1).truncationMode(.middle)
                .help(s.download.repo)
            Spacer(minLength: 4)
            Text(statusText)
                .font(.system(size: 9.5))
                .foregroundStyle(.secondary)
            if s.download.running {
                Button("停止") { s.stopDownload() }
                    .controlSize(.small)
            } else {
                // 断点保留着，一键接着下；完成的则直接收起。GGUF 沿用原来选的版本，
                // 不然会变成整仓下载
                if s.download.status == "stopped" {
                    Button("继续") { s.startDownload(s.download.repo, variant: s.download.variant) }
                        .controlSize(.small)
                }
                Button {
                    s.dismissDownload()
                } label: {
                    Image(systemName: "xmark").font(.system(size: 8))
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .help("收起")
            }
        }
    }

    /// 子进程的原始输出。停止时默认展开：那是最需要看到原因的时刻。
    private var logSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 4) {
                Button {
                    showLog.toggle()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: expanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 7))
                        Text("下载明细")
                            .font(.system(size: 9.5))
                    }
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                if !expanded {
                    Text(s.download.lastLogLine)
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.tertiary)
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 0)
            }
            if expanded {
                ScrollView {
                    Text(s.download.log)
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: compact ? 96 : 150)
                .padding(6)
                .background(RoundedRectangle(cornerRadius: 4)
                    .fill(Color.secondary.opacity(0.08)))
            }
        }
    }

    private var expanded: Bool { showLog || s.download.status == "stopped" }

    private var bar: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.secondary.opacity(0.15))
                Capsule().fill(tint)
                    .frame(width: max(2, g.size.width * min(1, s.download.percent / 100)))
            }
        }
        .frame(height: 4)
    }

    // MARK: 文案

    private var icon: String {
        switch s.download.status {
        case "done":    return "checkmark.circle.fill"
        case "stopped": return "pause.circle.fill"
        default:        return "arrow.down.circle.fill"
        }
    }

    private var tint: Color {
        switch s.download.status {
        case "done":    return .green
        case "stopped": return .orange
        default:        return s.download.warning == nil ? .accentColor : .orange
        }
    }

    private var statusText: String {
        switch s.download.status {
        case "done":
            return "已完成 · \(size(s.download.sizeGB)) · 用时 " + s.download.elapsedText
        case "stopped":
            return "已停止 · 已下 \(size(s.download.sizeGB))（断点保留）"
        default:
            return String(format: "%.1f%%", s.download.percent)
        }
    }

    /// 不足 1 GB 时用 MB：小模型显示成 "0.0 / 0.3 GB" 等于什么都没说
    private func size(_ gb: Double) -> String {
        gb < 1 ? String(format: "%.0f MB", gb * 1024) : String(format: "%.1f GB", gb)
    }

    /// 下载中那行数字：进度、速度、预计剩余
    private var detailLine: String {
        var parts = ["\(size(s.download.sizeGB)) / \(size(s.download.totalGB))"]
        if s.download.speedMBps > 0 {
            parts.append(String(format: "%.1f MB/s", s.download.speedMBps))
        }
        if let eta = s.download.etaText { parts.append(eta) }
        parts.append("已用 " + s.download.elapsedText)
        return parts.joined(separator: " · ")
    }
}
