import SwiftUI
import AppKit

struct LogView: View {
    @ObservedObject var store: LogStore
    @State private var filter: LogStore.Level? = nil
    @State private var copied = false

    private var shown: [LogStore.Entry] {
        guard let f = filter else { return store.entries }
        return store.entries.filter { $0.level == f }
    }

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            logList
            Divider()
            statusBar
        }
        .frame(minWidth: 620, minHeight: 400)
    }

    // MARK: 工具栏

    private var toolbar: some View {
        HStack(spacing: 10) {
            Picker("", selection: $filter) {
                Text("全部").tag(LogStore.Level?.none)
                Text("成功").tag(LogStore.Level?.some(.success))
                Text("警告").tag(LogStore.Level?.some(.warn))
                Text("错误").tag(LogStore.Level?.some(.error))
            }
            .pickerStyle(.segmented)
            .frame(width: 260)

            Toggle("显示详情", isOn: $store.showDetails)
                .toggleStyle(.checkbox)
                .font(.system(size: 11))

            Spacer()

            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(store.plainText(), forType: .string)
                copied = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
            } label: {
                Label(copied ? "已复制" : "复制", systemImage: copied ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11))
            }

            Button {
                store.clear()
            } label: {
                Label("清空", systemImage: "trash")
                    .font(.system(size: 11))
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    // MARK: 日志列表

    private var logList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(shown) { e in
                        row(e)
                        Divider().opacity(0.3)
                    }
                    Color.clear.frame(height: 1).id("bottom")
                }
            }
            .onChange(of: store.entries.count) { _, _ in
                withAnimation { proxy.scrollTo("bottom", anchor: .bottom) }
            }
        }
    }

    private func row(_ e: LogStore.Entry) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .top, spacing: 8) {
                Text(store.timeString(e.time))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.tertiary)
                    .frame(width: 58, alignment: .leading)

                Image(systemName: e.level.symbol)
                    .font(.system(size: 8))
                    .foregroundStyle(e.level.color)
                    .padding(.top, 3)

                Text(e.text)
                    .font(.system(size: 12))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)

                Spacer(minLength: 0)
            }

            if store.showDetails, let d = e.detail, !d.isEmpty {
                Text(d)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.secondary.opacity(0.08))
                    .clipShape(RoundedRectangle(cornerRadius: 5))
                    .padding(.leading, 66)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 5)
    }

    // MARK: 状态栏

    private var statusBar: some View {
        HStack {
            Text("\(shown.count) 条" + (filter == nil ? "" : " / 共 \(store.entries.count)"))
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            Spacer()
            Button {
                NSWorkspace.shared.selectFile(store.logFilePath,
                                              inFileViewerRootedAtPath: "")
            } label: {
                Text(store.logFilePath)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
                    .truncationMode(.head)
            }
            .buttonStyle(.plain)
            .help("在访达中显示日志文件")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }
}
