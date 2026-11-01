import Foundation
import AppKit
import ServiceManagement
import UserNotifications

/// 服务启停的系统通知。
///
/// 菜单栏图标变色只有盯着看才能发现；服务被 launchd 拉起、崩溃重启、
/// 或者用户点了停止后过了几十秒才真正退出（要先把缓存写盘），这些时刻
/// 用户多半在别的窗口里，通知是唯一能主动告诉他的渠道。
@MainActor
enum Notifier {
    /// UNUserNotificationCenter 只能在 .app 包里用，裸可执行文件（swift run）
    /// 调用会直接崩溃，先判断再用。
    private static let usable: Bool = {
        Bundle.main.bundleIdentifier != nil && Bundle.main.bundlePath.hasSuffix(".app")
    }()

    private static var authorized = false

    static func requestAuthorization() {
        guard usable else { return }
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { ok, _ in
            Task { @MainActor in authorized = ok }
        }
    }

    static func post(_ title: String, _ body: String) {
        guard usable, authorized else { return }
        let c = UNMutableNotificationContent()
        c.title = title
        c.body = body
        // 同一类事件只留最新一条，避免服务反复重启时通知中心刷屏
        let req = UNNotificationRequest(identifier: "axis.server.state", content: c, trigger: nil)
        UNUserNotificationCenter.current().add(req)
    }
}

/// 同一个应用只留一个实例。仓库编译目录、另一个克隆里也各有一份同 ID 的 Axis Model.app，
/// 从那里启动的实例脚本按路径结束不掉，更新后菜单栏就会出现两个图标：新启动的让比它早
/// 启动的退出。只管比自己早的，两个同时启动时不会互相结束。
@MainActor
enum SingleInstance {
    static func quitOlder() {
        let me = NSRunningApplication.current
        guard let id = Bundle.main.bundleIdentifier else { return }
        let mine = me.launchDate ?? Date()
        let older = NSRunningApplication.runningApplications(withBundleIdentifier: id).filter {
            $0.processIdentifier != me.processIdentifier && ($0.launchDate ?? .distantPast) <= mine
        }
        guard !older.isEmpty else { return }
        older.forEach { $0.terminate() }
        // 卡住、不响应退出请求的，3 秒后强制结束
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
            older.filter { !$0.isTerminated }.forEach { $0.forceTerminate() }
        }
        LogStore.shared.log(.info, "已让另外 \(older.count) 个在运行的 Axis Model 退出",
                            detail: older.compactMap { $0.bundleURL?.path }.joined(separator: "\n"))
    }
}

/// 登录项：用 SMAppService 而不是 AppleScript 改 System Events，
/// 不触发「终端想控制系统事件」的授权弹窗，且在系统设置的登录项里以应用名显示。
@MainActor
enum LoginItem {
    private static let configuredKey = "loginItemConfigured"

    static var enabled: Bool {
        SMAppService.mainApp.status == .enabled
    }

    /// 首次启动自动开启。用 defaults 记一个标记，之后尊重用户在面板里的选择，
    /// 不再每次启动都重新注册。
    static func configureOnFirstLaunch() {
        let d = UserDefaults.standard
        guard !d.bool(forKey: configuredKey) else { return }
        d.set(true, forKey: configuredKey)
        set(true)
    }

    @discardableResult
    static func set(_ on: Bool) -> Bool {
        do {
            if on { try SMAppService.mainApp.register() }
            else { try SMAppService.mainApp.unregister() }
            return true
        } catch {
            LogStore.shared.log(.warn, "登录项\(on ? "开启" : "关闭")失败：\(error.localizedDescription)")
            return false
        }
    }

    /// uninstall.sh 删 .app 之前调用，否则系统设置里会残留一条失效的登录项
    static func handleCommandLine() {
        guard CommandLine.arguments.contains("--unregister-login-item") else { return }
        try? SMAppService.mainApp.unregister()
        exit(0)
    }
}
