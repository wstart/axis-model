import Foundation
import SwiftUI

@MainActor
final class LogStore: ObservableObject {
    static let shared = LogStore()

    enum Level: String, Sendable {
        case info    = "信息"
        case success = "成功"
        case warn    = "警告"
        case error   = "错误"

        var color: Color {
            switch self {
            case .info:    return .secondary
            case .success: return .green
            case .warn:    return .orange
            case .error:   return .red
            }
        }
        var symbol: String {
            switch self {
            case .info:    return "circle.fill"
            case .success: return "checkmark.circle.fill"
            case .warn:    return "exclamationmark.triangle.fill"
            case .error:   return "xmark.circle.fill"
            }
        }
    }

    struct Entry: Identifiable, Sendable {
        let id = UUID()
        let time: Date
        let level: Level
        let text: String
        let detail: String?      // 命令原始输出等，折叠显示
    }

    @Published private(set) var entries: [Entry] = []
    @Published var showDetails = false

    private let maxEntries = 800
    private let fileURL: URL? = {
        let dir = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask).first?
            .appendingPathComponent("Logs", isDirectory: true)
        guard let dir else { return nil }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("QwenToggle.log")
    }()

    private static let stamp: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()
    private static let fullStamp: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return f
    }()

    func log(_ level: Level, _ text: String, detail: String? = nil) {
        let e = Entry(time: Date(), level: level, text: text, detail: detail)
        entries.append(e)
        if entries.count > maxEntries {
            entries.removeFirst(entries.count - maxEntries)
        }
        appendToFile(e)
    }

    func clear() {
        entries.removeAll()
        log(.info, "日志已清空")
    }

    func timeString(_ d: Date) -> String { Self.stamp.string(from: d) }

    /// 导出为纯文本，供复制
    func plainText() -> String {
        entries.map { e in
            var s = "[\(Self.fullStamp.string(from: e.time))] [\(e.level.rawValue)] \(e.text)"
            if let d = e.detail, !d.isEmpty {
                s += "\n    " + d.replacingOccurrences(of: "\n", with: "\n    ")
            }
            return s
        }.joined(separator: "\n")
    }

    var logFilePath: String { fileURL?.path ?? "(不可用)" }

    private func appendToFile(_ e: Entry) {
        guard let fileURL else { return }
        var line = "[\(Self.fullStamp.string(from: e.time))] [\(e.level.rawValue)] \(e.text)\n"
        if let d = e.detail, !d.isEmpty {
            line += "    " + d.replacingOccurrences(of: "\n", with: "\n    ") + "\n"
        }
        guard let data = line.data(using: .utf8) else { return }
        if let h = try? FileHandle(forWritingTo: fileURL) {
            defer { try? h.close() }
            _ = try? h.seekToEnd()
            try? h.write(contentsOf: data)
        } else {
            try? data.write(to: fileURL)
        }
    }
}
