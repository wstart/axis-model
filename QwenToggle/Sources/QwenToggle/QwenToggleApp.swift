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
            // 下载中换成下载图标，菜单收起时也知道有任务在跑；
            // 否则服务在跑显示实心 cpu
            Image(systemName: server.download.running
                  ? "arrow.down.circle.fill"
                  : ((server.running || controller.modelLoaded) ? "cpu.fill" : "cpu"))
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
