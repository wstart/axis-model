import SwiftUI
import AppKit

/// 模型库：粘贴 hf-mirror / HuggingFace / ModelScope 的模型链接直接下载。
///
/// 不做站内搜索——hf-mirror 对 /api/* 只回 308 重定向、并不真正承载查询，
/// 与其做个绕回官方的半吊子搜索，不如让用户在镜像站上搜好了把链接贴过来。
struct HubView: View {
    @ObservedObject var s: MLXServerController
    @State private var input = ""
    @State private var message: String?
    @State private var isError = false
    @State private var localResult: Receipt?

    private let presets: [(String, String, String)] = [
        ("Qwen3.6-35B-A3B-8bit", "mlx-community/Qwen3.6-35B-A3B-8bit", "37 GB · MoE 激活3B · 推荐"),
        ("Qwen3.6-35B-A3B-4bit", "mlx-community/Qwen3.6-35B-A3B-4bit", "20 GB · 内存紧张时选"),
        ("Qwen3.8-27B-4bit", "mlx-community/Qwen3.8-27B-4bit", "16 GB · dense，较慢但新"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if s.download.active { DownloadBanner(s: s); Divider() }
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    pasteSection
                    Divider()
                    presetSection
                    Divider()
                    localSection
                    Divider()
                    tipSection
                }
                .padding(18)
            }
        }
        .frame(minWidth: 560, minHeight: 460)
    }

    // MARK: 粘贴区

    private var pasteSection: some View {
        VStack(alignment: .leading, spacing: 9) {
            Label("下载模型", systemImage: "arrow.down.circle")
                .font(.system(size: 13, weight: .semibold))
            Text("输入模型名或粘贴 hf-mirror / ModelScope 链接，回车直接开始下载")
                .font(.system(size: 11)).foregroundStyle(.secondary)

            HStack(spacing: 8) {
                TextField("mlx-community/Qwen3.6-35B-A3B-8bit", text: $input)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
                    .onSubmit { startDownload() }
                Button {
                    if let c = NSPasteboard.general.string(forType: .string) {
                        input = c.trimmingCharacters(in: .whitespacesAndNewlines)
                        startDownload()
                    }
                } label: { Image(systemName: "doc.on.clipboard") }
                    .help("粘贴并立即下载")
                Button("下载") { startDownload() }
                    .buttonStyle(.borderedProminent)
                    .disabled(input.trimmingCharacters(in: .whitespaces).isEmpty
                              || s.download.running)
            }

            if s.download.running {
                Text("已有下载在进行，完成后再试")
                    .font(.system(size: 10)).foregroundStyle(.secondary)
            }
            if let m = message {
                Text(m)
                    .font(.system(size: 11))
                    .foregroundStyle(isError ? .orange : .green)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: 常用模型

    private var presetSection: some View {
        VStack(alignment: .leading, spacing: 9) {
            Label("常用模型", systemImage: "star")
                .font(.system(size: 13, weight: .semibold))
            ForEach(presets, id: \.1) { name, repo, desc in
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(name).font(.system(size: 12, weight: .medium))
                        Text(desc).font(.system(size: 10)).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("下载") { input = repo; startDownload() }
                        .controlSize(.small)
                        .disabled(s.download.running)
                }
                .padding(.vertical, 3)
            }
        }
    }

    // MARK: 本地目录

    private var localSection: some View {
        VStack(alignment: .leading, spacing: 9) {
            Label("从本地目录加载", systemImage: "folder")
                .font(.system(size: 13, weight: .semibold))
            Text("模型不在默认扫描目录（~/Desktop/model）时，可直接指定路径")
                .font(.system(size: 11)).foregroundStyle(.secondary)
            HStack(spacing: 8) {
                Button {
                    pickAndLoad()
                } label: {
                    Label("选择目录…", systemImage: "folder.badge.plus")
                }
                .disabled(s.switching)
                if s.switching { ProgressView().controlSize(.small) }
                Spacer()
            }
            if let r = localResult {
                // 颜色看服务端给的 ok / pending，不在文案里找「失败」
                Text(r.text)
                    .font(.system(size: 11))
                    .foregroundStyle(r.kind == .failed ? Color.orange : r.kind == .pending ? .blue : .green)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func pickAndLoad() {
        let panel = NSOpenPanel()
        panel.title = "选择模型目录"
        panel.message = "选择包含 config.json 与 .safetensors 的 MLX 模型目录"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = URL(fileURLWithPath: NSHomeDirectory() + "/Desktop")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        localResult = Receipt(kind: .pending, text: "检查中…")
        s.loadFromPath(url.path) { r in localResult = r }
    }

    // MARK: 说明

    private var tipSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("怎么找模型", systemImage: "info.circle")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(.secondary)
            Button {
                NSWorkspace.shared.open(URL(string: "https://hf-mirror.com/mlx-community")!)
            } label: {
                Label("打开 hf-mirror.com/mlx-community", systemImage: "safari")
                    .font(.system(size: 11))
            }
            .buttonStyle(.link)
            Text("""
            在镜像站搜索时加上 mlx 关键词，只有 MLX 格式（含 config.json 与 \
            safetensors）才能被本服务加载。GGUF 格式不支持。

            选量化档位：内存 64GB 以上选 8bit，代码任务质量明显好于 4bit；\
            MoE 架构（名字里带 A3B）比同尺寸 dense 快数倍。

            下载优先走 ModelScope 国内 CDN（只用 sha256 与 HuggingFace 一致的文件），\
            其余走 hf-mirror，aria2c 多线程；关闭窗口不影响后台继续下载。
            """)
            .font(.system(size: 10.5))
            .foregroundStyle(.tertiary)
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: 下载进度

    private func stat(_ k: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(v).font(.system(size: 12, weight: .medium))
            Text(k).font(.system(size: 9)).foregroundStyle(.secondary)
        }
    }

    // MARK: 动作

    /// 直接开下，不做前置校验——hfgrab 自己会查元数据、算体积、
    /// 遇到卡死会重启续传；仓库不存在时它也会报错，没必要多一次往返。
    private func startDownload() {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        message = "正在启动…"
        isError = false
        LogStore.shared.log(.info, "开始下载：\(text)")
        Task.detached(priority: .userInitiated) {
            let r = ServerAPI.hubDownload(text)
            await MainActor.run {
                message = r
                isError = !r.contains("已开始")
                LogStore.shared.log(isError ? .error : .success, r)
            }
        }
    }

}
