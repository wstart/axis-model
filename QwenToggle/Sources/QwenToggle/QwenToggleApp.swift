import SwiftUI
import AppKit

@main
struct QwenToggleApp: App {
    @StateObject private var controller = LMSController()
    @StateObject private var logStore = LogStore.shared

    var body: some Scene {
        MenuBarExtra {
            MenuView(c: controller)
                .onAppear { controller.start() }
        } label: {
            // 已加载时图标填充，未加载时空心，一眼看出状态
            Image(systemName: controller.modelLoaded ? "cpu.fill" : "cpu")
        }
        .menuBarExtraStyle(.window)

        Window("运行日志", id: "log") {
            LogView(store: logStore)
        }
        .defaultSize(width: 720, height: 460)
        .windowResizability(.contentMinSize)
    }
}
