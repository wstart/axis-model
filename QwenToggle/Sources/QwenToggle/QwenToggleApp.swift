import SwiftUI
import AppKit

@main
struct QwenToggleApp: App {
    @StateObject private var controller = LMSController()
    @StateObject private var server = MLXServerController()
    @StateObject private var logStore = LogStore.shared

    var body: some Scene {
        MenuBarExtra {
            MenuView(c: controller, s: server)
                .onAppear { controller.start() }
        } label: {
            // 下载中直接把百分比写在菜单栏上：这是唯一不用点开就能看到的
            // 位置，否则用户得先点开菜单才知道下载到哪了。
            if server.download.running {
                HStack(spacing: 2) {
                    Image(systemName: "arrow.down.circle.fill")
                    Text(String(format: "%.0f%%", server.download.percent))
                }
            } else {
                Image(systemName: (server.running || controller.modelLoaded)
                      ? "cpu.fill" : "cpu")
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

        Window("采样参数", id: "settings") {
            SettingsView(s: server)
        }
        .defaultSize(width: 460, height: 560)
        .windowResizability(.contentSize)
    }
}
