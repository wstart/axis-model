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
    @State private var resolving = false
    @State private var choice: VariantChoice?
    @State private var localResult: Receipt?

    /// splash 能跑的模型，按推荐顺序：(名称, 仓库, GGUF 版本, 说明)。版本为空的是 MLX 仓库
    private let presets: [(String, String, String, String)] = [
        ("Qwen3.8-27B · UD-Q4_K_XL", "unsloth/Qwen3.8-27B-GGUF", "UD-Q4_K_XL",
         "Unsloth 27B · 17.6GB · 能看图 · 推荐"),
        ("Qwen3.6-35B-A3B-8bit", "mlx-community/Qwen3.6-35B-A3B-8bit", "", "更快 · 36.8GB"),
    ]

    /// 粘贴的是 GGUF 仓库时，待用户挑选的量化版本
    private struct VariantChoice: Equatable {
        let repo: String
        let variants: [GGUFVariant]
        let hasMMProj: Bool
    }

    private var busy: Bool { resolving || s.download.running }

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
            Text("输入模型名或粘贴 hf-mirror / ModelScope 链接，回车开始下载。GGUF 仓库会先列出各量化版本供选择；配套的草稿模型会自动下载")
                .font(.system(size: 11)).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            HStack(spacing: 8) {
                TextField("mlx-community/Qwen3.6-35B-A3B-8bit", text: $input)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
                    .onSubmit { submit(input) }
                Button {
                    if let c = NSPasteboard.general.string(forType: .string) {
                        input = c.trimmingCharacters(in: .whitespacesAndNewlines)
                        submit(input)
                    }
                } label: { Image(systemName: "doc.on.clipboard") }
                    .help("粘贴并立即下载")
                Button("下载") { submit(input) }
                    .buttonStyle(.borderedProminent)
                    .disabled(input.trimmingCharacters(in: .whitespaces).isEmpty || busy)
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
            if let ch = choice {
                variantList(ch)
            }
        }
    }

    /// GGUF 仓库的量化版本列表：标出体积，splash 不支持的置灰并写明原因
    private func variantList(_ ch: VariantChoice) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("这是 GGUF 仓库，选一个量化版本下载"
                 + (ch.hasMMProj ? "（带视觉投影 mmproj，下载后能看图）" : ""))
                .font(.system(size: 11, weight: .medium))
            ForEach(ch.variants) { v in
                HStack(spacing: 10) {
                    Text(v.name)
                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                    Text(String(format: "%.1f GB", v.sizeGB))
                        .font(.system(size: 10)).foregroundStyle(.secondary)
                    if !v.supported {
                        Text(v.reason.isEmpty ? "splash 不支持" : v.reason)
                            .font(.system(size: 10)).foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.tail)
                    }
                    Spacer()
                    Button("下载") { download(ch.repo, variant: v.name) }
                        .controlSize(.small)
                        .disabled(!v.supported || busy)
                }
                .opacity(v.supported ? 1 : 0.45)
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.07)))
    }

    // MARK: 推荐模型

    private var presetSection: some View {
        VStack(alignment: .leading, spacing: 9) {
            Label("推荐模型", systemImage: "star")
                .font(.system(size: 13, weight: .semibold))
            ForEach(presets, id: \.1) { name, repo, variant, desc in
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(name).font(.system(size: 12, weight: .medium))
                        Text(desc).font(.system(size: 10)).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("下载") { input = repo; submit(repo, preferVariant: variant) }
                        .controlSize(.small)
                        .disabled(busy)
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
        panel.message = "选择模型目录：MLX 含 config.json 与 .safetensors，GGUF 含 .gguf 文件"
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
            MLX 格式（含 config.json 与 safetensors）和 GGUF 格式都能加载。GGUF 仓库通常把\
            十几个量化版本放在一起，粘贴链接后只选一个下载，不会整仓拉取。能否运行以 splash \
            是否支持该模型家族为准，模型列表里不支持的会置灰并写明原因。

            每个模型家族要配一个专门的草稿模型（1–4 GB）做推测解码：第一次加载时自动下载，\
            下完自动切换，不用自己找。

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

    /// 先问服务端仓库是什么格式：GGUF 仓库通常放着十几个量化版本，整仓下载动辄上百 GB，
    /// 必须先选一个。MLX 仓库照旧直接开下。
    /// preferVariant：推荐列表里指定的版本，查到且支持就直接下这个
    private func submit(_ raw: String, preferVariant: String = "") {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        choice = nil
        message = "正在查询仓库…"
        isError = false
        resolving = true
        Task.detached(priority: .userInitiated) {
            let r = ServerAPI.hubResolve(text)
            await MainActor.run {
                resolving = false
                if r.error == nil && r.info.format == "gguf" {
                    if let v = r.info.variants.first(where: {
                        $0.supported && $0.name.caseInsensitiveCompare(preferVariant) == .orderedSame
                    }) {
                        download(r.repo, variant: v.name)
                    } else if r.info.variants.isEmpty {
                        download(r.repo, variant: "")       // 仓库里只有一个版本
                    } else {
                        choice = VariantChoice(repo: r.repo, variants: r.info.variants,
                                               hasMMProj: r.info.hasMMProj)
                        message = nil
                    }
                } else if !preferVariant.isEmpty {
                    // 推荐的是 GGUF 版本，却没拿到版本列表：旧版服务不认识 GGUF，
                    // 这时不带版本去下，会把仓库里所有量化都拉下来
                    message = r.error ?? "当前推理服务不支持 GGUF，请先更新到最新版"
                    isError = true
                } else {
                    // MLX 仓库、旧版服务（不报格式）或查询失败（网络抖动）：照旧直接开下。
                    // hfgrab 自己会查元数据、算体积，仓库不存在时它也会报错
                    download(r.error == nil && !r.repo.isEmpty ? r.repo : text, variant: "")
                }
            }
        }
    }

    private func download(_ repo: String, variant: String) {
        message = "正在启动…"
        isError = false
        LogStore.shared.log(.info, "开始下载：\(repo)" + (variant.isEmpty ? "" : "（\(variant)）"))
        Task.detached(priority: .userInitiated) {
            let r = ServerAPI.hubDownload(repo, variant: variant)
            await MainActor.run {
                message = r
                isError = !r.contains("已开始")
                if !isError { choice = nil }
                LogStore.shared.log(isError ? .error : .success, r)
            }
        }
    }

}
