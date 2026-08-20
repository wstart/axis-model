import SwiftUI
import AppKit

/// 模型库：粘贴 hf-mirror / HuggingFace 的模型链接直接下载。
///
/// 不做站内搜索——hf-mirror 对 /api/* 只回 308 重定向、并不真正承载查询，
/// 与其做个绕回官方的半吊子搜索，不如让用户在镜像站上搜好了把链接贴过来。
struct HubView: View {
    @ObservedObject var s: MLXServerController
    @State private var input = ""
    @State private var resolved: (repo: String, info: HubRepoInfo)?
    @State private var resolving = false
    @State private var message: String?
    @State private var isError = false
    @State private var localMessage: String?

    private let presets: [(String, String, String)] = [
        ("Qwen3.6-35B-A3B-8bit", "mlx-community/Qwen3.6-35B-A3B-8bit", "37 GB · MoE 激活3B · 推荐"),
        ("Qwen3.6-35B-A3B-4bit", "mlx-community/Qwen3.6-35B-A3B-4bit", "20 GB · 内存紧张时选"),
        ("Qwen3.8-27B-4bit", "mlx-community/Qwen3.8-27B-4bit", "16 GB · dense，较慢但新"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if s.download.running { downloadBar; Divider() }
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
            Label("粘贴模型链接", systemImage: "link")
                .font(.system(size: 13, weight: .semibold))
            Text("在 hf-mirror.com 找到模型后，把地址栏或仓库名粘贴到这里")
                .font(.system(size: 11)).foregroundStyle(.secondary)

            HStack(spacing: 8) {
                TextField("https://hf-mirror.com/mlx-community/…  或  owner/name",
                          text: $input)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
                    .onSubmit { resolve() }
                Button {
                    if let s = NSPasteboard.general.string(forType: .string) {
                        input = s.trimmingCharacters(in: .whitespacesAndNewlines)
                        resolve()
                    }
                } label: { Image(systemName: "doc.on.clipboard") }
                    .help("从剪贴板粘贴并解析")
                Button("查询") { resolve() }
                    .disabled(input.trimmingCharacters(in: .whitespaces).isEmpty || resolving)
                if resolving { ProgressView().controlSize(.small) }
            }

            if let r = resolved {
                resultCard(r.repo, r.info)
            }
            if let m = message {
                Text(m)
                    .font(.system(size: 11))
                    .foregroundStyle(isError ? .orange : .green)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func resultCard(_ repo: String, _ info: HubRepoInfo) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(repo)
                .font(.system(size: 12, weight: .medium))
                .textSelection(.enabled)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 16) {
                stat("体积", String(format: "%.1f GB", info.sizeGB))
                stat("文件", "\(info.files)")
                stat("格式", info.mlxReady ? "MLX ✓" : "非 MLX ✗")
            }
            if !info.mlxReady {
                Text("缺少 config.json 或 safetensors，本服务无法加载。请在 hf-mirror 上找 mlx-community 的版本。")
                    .font(.system(size: 10)).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Button {
                download(repo)
            } label: {
                Label("下载到本地", systemImage: "arrow.down.circle.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(s.download.running || !info.mlxReady)
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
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
                    Button("查询") { input = repo; resolve() }
                        .controlSize(.small)
                        .disabled(resolving)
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
            if let m = localMessage {
                Text(m)
                    .font(.system(size: 11))
                    .foregroundStyle(m.contains("失败") || m.contains("缺少") || m.contains("不")
                                     ? .orange : .green)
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
        localMessage = "检查中…"
        s.loadFromPath(url.path) { msg in localMessage = msg }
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

            下载走 hf-mirror + aria2c 多线程，关闭窗口不影响后台继续下载。
            """)
            .font(.system(size: 10.5))
            .foregroundStyle(.tertiary)
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: 下载进度

    private var downloadBar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text(s.download.repo.split(separator: "/").last.map(String.init) ?? "")
                    .font(.system(size: 11, weight: .medium))
                    .lineLimit(1).truncationMode(.middle)
                    .frame(maxWidth: 220, alignment: .leading)
                    .help(s.download.repo)
                Spacer()
                Text(String(format: "%.1f / %.1f GB · %.1f MB/s",
                            s.download.sizeGB, s.download.totalGB, s.download.speedMBps))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                Button("停止") { s.stopDownload() }.controlSize(.small)
            }
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.secondary.opacity(0.15))
                    Capsule().fill(Color.accentColor)
                        .frame(width: max(2, g.size.width * min(1, s.download.percent / 100)))
                }
            }
            .frame(height: 4)
            if let w = s.download.warning {
                Text(w).font(.system(size: 10)).foregroundStyle(.orange)
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 9)
    }

    private func stat(_ k: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(v).font(.system(size: 12, weight: .medium))
            Text(k).font(.system(size: 9)).foregroundStyle(.secondary)
        }
    }

    // MARK: 动作

    private func resolve() {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        resolving = true
        resolved = nil
        message = nil
        LogStore.shared.log(.info, "查询模型：\(text)")
        Task.detached(priority: .userInitiated) {
            let r = ServerAPI.hubResolve(text)
            await MainActor.run {
                resolving = false
                if let e = r.error {
                    isError = true
                    message = "查询失败：\(e)"
                    LogStore.shared.log(.error, "查询失败：\(e)", detail: text)
                } else {
                    resolved = (r.repo, r.info)
                    LogStore.shared.log(.success,
                        String(format: "%@ · %.1f GB · %@", r.repo, r.info.sizeGB,
                               r.info.mlxReady ? "MLX ✓" : "非 MLX ✗"))
                }
            }
        }
    }

    private func download(_ repo: String) {
        message = "正在启动…"
        isError = false
        Task.detached(priority: .userInitiated) {
            let r = ServerAPI.hubDownload(repo)
            await MainActor.run {
                message = r
                isError = !r.contains("已开始")
            }
        }
    }
}
