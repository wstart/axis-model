import SwiftUI

/// 模型库：搜索 HuggingFace、查看体积、一键下载（走 hf-mirror + aria2c）
struct HubView: View {
    @ObservedObject var s: MLXServerController
    @State private var query = "Qwen3.6-35B"
    @State private var mlxOnly = true
    @State private var results: [HubModel] = []
    @State private var searching = false
    @State private var selected: String?
    @State private var info: HubRepoInfo?
    @State private var loadingInfo = false
    @State private var message = ""

    var body: some View {
        VStack(spacing: 0) {
            searchBar
            Divider()
            if s.download.running { downloadBar; Divider() }
            HSplitView {
                resultList.frame(minWidth: 300, idealWidth: 360)
                detailPane.frame(minWidth: 260)
            }
        }
        .frame(minWidth: 660, minHeight: 420)
        .onAppear { if results.isEmpty { runSearch() } }
    }

    // MARK: 搜索栏

    private var searchBar: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 11)).foregroundStyle(.secondary)
            TextField("搜索模型，如 Qwen3.6 / Llama / DeepSeek", text: $query)
                .textFieldStyle(.plain)
                .font(.system(size: 12))
                .onSubmit { runSearch() }
            Toggle("仅 MLX", isOn: $mlxOnly)
                .toggleStyle(.checkbox)
                .font(.system(size: 11))
                .onChange(of: mlxOnly) { _, _ in runSearch() }
            Button("搜索") { runSearch() }
                .controlSize(.small)
                .disabled(searching || query.trimmingCharacters(in: .whitespaces).isEmpty)
            if searching { ProgressView().controlSize(.small) }
        }
        .padding(.horizontal, 12).padding(.vertical, 8)
    }

    // MARK: 下载进度条

    private var downloadBar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text(s.download.repo.split(separator: "/").last.map(String.init) ?? "")
                    .font(.system(size: 11, weight: .medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(maxWidth: 240, alignment: .leading)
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
        .padding(.horizontal, 12).padding(.vertical, 8)
    }

    // MARK: 结果列表

    private var resultList: some View {
        Group {
            if results.isEmpty {
                VStack(spacing: 6) {
                    Spacer()
                    Image(systemName: "cube.box").font(.system(size: 22)).foregroundStyle(.tertiary)
                    Text(searching ? "搜索中…" : "没有结果")
                        .font(.system(size: 11)).foregroundStyle(.secondary)
                    Spacer()
                }.frame(maxWidth: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(results) { m in
                            row(m)
                                .background(selected == m.id ? Color.accentColor.opacity(0.15) : .clear)
                                .contentShape(Rectangle())
                                .onTapGesture { select(m) }
                            Divider().opacity(0.3)
                        }
                    }
                }
            }
        }
    }

    private func row(_ m: HubModel) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(m.shortName)
                .font(.system(size: 12))
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
                .help(m.id)
            HStack(spacing: 8) {
                Label("\(fmt(m.downloads))", systemImage: "arrow.down.circle")
                    .font(.system(size: 9)).foregroundStyle(.secondary)
                if m.likes > 0 {
                    Label("\(m.likes)", systemImage: "heart")
                        .font(.system(size: 9)).foregroundStyle(.secondary)
                }
                Text(m.updated).font(.system(size: 9)).foregroundStyle(.tertiary)
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
    }

    // MARK: 详情

    private var detailPane: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let id = selected {
                Text(id)
                    .font(.system(size: 12, weight: .semibold))
                    .textSelection(.enabled)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
                if loadingInfo {
                    HStack { ProgressView().controlSize(.small); Text("读取仓库信息…").font(.system(size: 11)) }
                } else if let i = info {
                    HStack(spacing: 14) {
                        stat("体积", String(format: "%.1f GB", i.sizeGB))
                        stat("文件", "\(i.files)")
                        stat("MLX", i.mlxReady ? "✓ 可直接加载" : "✗ 非 MLX")
                    }
                    if !i.mlxReady {
                        Text("缺少 config.json 或 safetensors，本服务无法直接加载")
                            .font(.system(size: 10)).foregroundStyle(.orange)
                    }
                    Button {
                        message = "正在启动…"
                        Task.detached(priority: .userInitiated) {
                            let r = ServerAPI.hubDownload(id)
                            await MainActor.run { message = r }
                        }
                    } label: {
                        Label("下载到本地", systemImage: "arrow.down.circle.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(s.download.running || !i.mlxReady)
                    if s.download.running {
                        Text("已有下载任务在进行").font(.system(size: 10)).foregroundStyle(.secondary)
                    }
                }
                if !message.isEmpty {
                    Text(message)
                        .font(.system(size: 10))
                        .foregroundStyle(message.contains("已开始") || message.contains("正在")
                                         ? Color.green : Color.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }
            } else {
                Spacer()
                Text("选择左侧模型查看详情").font(.system(size: 11)).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity)
                Spacer()
            }
            Spacer()
            Text("搜索走官方 API，下载走 hf-mirror.com + aria2c 8 线程")
                .font(.system(size: 9)).foregroundStyle(.tertiary)
        }
        .padding(14)
    }

    private func stat(_ k: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(v).font(.system(size: 12, weight: .medium))
            Text(k).font(.system(size: 9)).foregroundStyle(.secondary)
        }
    }

    private func fmt(_ n: Int) -> String {
        n >= 10000 ? String(format: "%.1fw", Double(n) / 10000) : "\(n)"
    }

    // MARK: 动作

    private func runSearch() {
        let q = query.trimmingCharacters(in: .whitespaces)
        guard !q.isEmpty else { return }
        searching = true
        let only = mlxOnly
        Task.detached(priority: .userInitiated) {
            let r = ServerAPI.hubSearch(q, mlxOnly: only)
            await MainActor.run { results = r; searching = false }
        }
    }

    private func select(_ m: HubModel) {
        selected = m.id
        info = nil
        loadingInfo = true
        message = ""
        Task.detached(priority: .userInitiated) {
            let i = ServerAPI.hubInfo(m.id)
            await MainActor.run { info = i; loadingInfo = false }
        }
    }
}
