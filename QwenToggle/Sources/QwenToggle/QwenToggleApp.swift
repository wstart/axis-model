import SwiftUI

@main
struct QwenToggleApp: App {
    @StateObject private var controller = LMSController()

    var body: some Scene {
        MenuBarExtra {
            MenuView(c: controller)
                .onAppear { controller.start() }
        } label: {
            // 已加载时图标填充，未加载时空心，一眼看出状态
            Image(systemName: controller.modelLoaded
                  ? "cpu.fill"
                  : "cpu")
        }
        .menuBarExtraStyle(.window)
    }
}
