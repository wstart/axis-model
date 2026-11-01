import SwiftUI
import AppKit

@main
struct QwenToggleApp: App {
    @StateObject private var monitor = SystemMonitor()
    @StateObject private var server = MLXServerController()
    @StateObject private var updater = Updater()
    @StateObject private var logStore = LogStore.shared

    init() {
        LoginItem.handleCommandLine()          // uninstall.sh 用的 --unregister-login-item
        SingleInstance.quitOlder()
        LoginItem.configureOnFirstLaunch()
        Notifier.requestAuthorization()
    }

    var body: some Scene {
        MenuBarExtra {
            MenuView(c: monitor, s: server, u: updater)
                .onAppear { monitor.start() }
        } label: {
            // 下载中直接把百分比写在菜单栏上：这是唯一不用点开就能看到的
            // 位置，否则用户得先点开菜单才知道下载到哪了。
            if server.download.running {
                HStack(spacing: 2) {
                    Image(systemName: "arrow.down.circle.fill")
                    Text(String(format: "%.0f%%", server.download.percent))
                }
            } else {
                Image(nsImage: StatusIcon.image(for: server.state))
            }
        }
        .menuBarExtraStyle(.window)

        Window("运行日志", id: "log") {
            LogView(store: logStore)
        }
        .defaultSize(width: 720, height: 460)

        Window("请求上下文", id: "contexts") {
            ContextsView(s: server)
        }
        .defaultSize(width: 900, height: 560)

        Window("模型库", id: "hub") {
            HubView(s: server)
        }
        .defaultSize(width: 760, height: 480)

        Window("设置", id: "settings") {
            SettingsView(s: server)
        }
        .defaultSize(width: 460, height: 560)
        .windowResizability(.contentSize)
    }
}

/// 菜单栏图标：按服务状态着色。
///
/// MenuBarExtra 的 label 里 SF Symbol 默认按模板图渲染成单色，
/// .foregroundStyle 不起作用；要变色只能自己生成 NSImage 并关掉 isTemplate。
/// 颜色约定与面板圆点、install.sh 结尾的提示一致：
/// 绿=运行中 · 橙=启动/停止中 · 黄=待命（无模型）· 灰=已停止。
enum StatusIcon {
    @MainActor private static var cache: [MLXServerController.State: NSImage] = [:]

    @MainActor
    static func image(for state: MLXServerController.State) -> NSImage {
        if let img = cache[state] { return img }
        let (name, color): (String, NSColor) = {
            switch state {
            case .running:    return ("cpu.fill", .systemGreen)
            case .transition: return ("cpu.fill", .systemOrange)
            case .standby:    return ("cpu", .systemYellow)
            case .stopped:    return ("cpu", .systemGray)
            }
        }()
        let cfg = NSImage.SymbolConfiguration(pointSize: 15, weight: .regular)
            .applying(.init(paletteColors: [color]))
        let img = NSImage(systemSymbolName: name, accessibilityDescription: "Axis Model")!
            .withSymbolConfiguration(cfg)!
        img.isTemplate = false
        cache[state] = img
        return img
    }
}
