import XCTest
@testable import QwenToggle

/// 只测纯函数：接口解析（含旧服务缺字段时的降级）、阶段推导、面板文案。
/// 不碰 MLXServerController / SystemMonitor 实例——它们一创建就会轮询线上服务、跑 lsof。
@MainActor
final class StatusLogicTests: XCTestCase {

    /// 输入一律走 JSONSerialization，和线上一样拿到 NSNumber / NSNull，
    /// 免得 Swift 字面量的类型（Int 与 Double）跟真实响应不一致
    private func json(_ s: String) -> [String: Any] {
        try! JSONSerialization.jsonObject(with: Data(s.utf8)) as! [String: Any]
    }

    // MARK: /health

    func testHealthOldServer() {
        // 线上旧服务的原样应答
        let ok = ServerAPI.parseHealth(json(#"{"status": "ok", "model": "Qwen3.8-27B-oQ4", "error": ""}"#))
        XCTAssertEqual(ok.status, .ok)
        XCTAssertTrue(ok.ready)
        XCTAssertNil(ok.loading)
        XCTAssertNil(ok.pending)
        XCTAssertEqual(ok.modelPath, "")

        let standby = ServerAPI.parseHealth(json(#"{"status": "standby", "model": "", "error": "加载失败：x"}"#))
        XCTAssertEqual(standby.status, .standby)
        XCTAssertTrue(standby.reachable)
        XCTAssertFalse(standby.ready)
        XCTAssertEqual(standby.error, "加载失败：x")
    }

    func testHealthV2LoadingAndPending() {
        let h = ServerAPI.parseHealth(json(#"""
            {"status": "loading", "model": "", "model_path": "", "format": "gguf", "vision": true,
             "error": "", "loading": {"model": "Qwen3.8-27B-GGUF", "reason": "switch", "since": 1792764469.7},
             "pending": null}
            """#))
        XCTAssertEqual(h.status, .loading)
        XCTAssertEqual(h.loading, .init(model: "Qwen3.8-27B-GGUF", reason: "switch"))
        XCTAssertNil(h.pending)

        let p = ServerAPI.parseHealth(json(#"""
            {"status": "ok", "model": "A", "model_path": "/m/A", "loading": null,
             "pending": {"model": "B", "path": "/m/B", "draft_repo": "z-lab/B-DFlash"}}
            """#))
        XCTAssertEqual(p.pending, .init(model: "B", path: "/m/B", draftRepo: "z-lab/B-DFlash"))
        XCTAssertNil(p.loading)
        XCTAssertEqual(p.modelPath, "/m/A")
    }

    func testHealthWebInterface() {
        let h = ServerAPI.parseHealth(json(#"""
            {"status": "ok", "model": "A", "web": {"status": "failed", "error": "进程已退出",
             "url": "http://127.0.0.1:1234/"}}
            """#))
        XCTAssertEqual(h.web, "failed")
        XCTAssertEqual(h.webError, "进程已退出")
        // 加网页界面之前的服务不报这一项
        XCTAssertEqual(ServerAPI.parseHealth(json(#"{"status": "ok", "model": "A"}"#)).web, "")
    }

    // MARK: 接入配置

    func testClientConfigUsesThePort() {
        let c = Target.clientConfig(port: 1240)
        XCTAssertTrue(c.contains("export ANTHROPIC_BASE_URL=http://127.0.0.1:1240\n"))
        XCTAssertTrue(c.contains("export ANTHROPIC_AUTH_TOKEN=dummy\n"))
        XCTAssertTrue(c.contains("export ANTHROPIC_MODEL=axis_model\n"))
        XCTAssertTrue(c.contains("http://127.0.0.1:1240/v1"))
        XCTAssertFalse(c.contains("1234"))
    }

    // MARK: 更新进度

    func testUpdateProgressParse() {
        // update.sh 的 status() 原样写出的格式；失败原因里带 = 也不能截断
        let p = UpdateProgress.parse("""
            state=failed
            step=4
            total=5
            title=重编译菜单栏应用（约 1 分钟）
            message=编译失败，见 /Users/x/.axis_log/build.log（a=b）
            pid=4242
            time=1793520000
            """)
        XCTAssertEqual(p?.state, .failed)
        XCTAssertEqual(p?.step, 4)
        XCTAssertEqual(p?.total, 5)
        XCTAssertEqual(p?.title, "重编译菜单栏应用（约 1 分钟）")
        XCTAssertEqual(p?.message, "编译失败，见 /Users/x/.axis_log/build.log（a=b）")
        XCTAssertEqual(p?.pid, 4242)
        XCTAssertEqual(p?.time, Date(timeIntervalSince1970: 1793520000))

        XCTAssertNil(UpdateProgress.parse("step=1\n"))              // 没有 state
        XCTAssertNil(UpdateProgress.parse("state=paused\n"))        // 不认识的 state
    }

    func testUpdateProgressAlive() {
        var p = UpdateProgress(state: .running, pid: getpid())
        XCTAssertTrue(p.alive)
        p.state = .done
        XCTAssertFalse(p.alive)                                      // 结束了就不算在跑
        XCTAssertFalse(UpdateProgress(state: .running, pid: 0).alive)
    }

    func testHealthNotOurServer() {
        // 连不上，或 1234 端口被别的程序占着、回的 JSON 没有 status
        XCTAssertEqual(ServerAPI.parseHealth(nil).status, .down)
        XCTAssertEqual(ServerAPI.parseHealth(json(#"{"error": "Unexpected endpoint"}"#)).status, .down)
    }

    // MARK: 阶段推导

    private func phase(_ h: ServerAPI.Health, alive: Bool = false, starting: Bool = false,
                       stopping: Bool = false, switching: Bool = false) -> ServicePhase {
        ServicePhase.derive(health: h, processAlive: alive, userStarting: starting,
                            userStopping: stopping, userSwitching: switching)
    }

    func testPhaseDownUsesLaunchdProcess() {
        let down = ServerAPI.Health()
        // 旧服务加载模型时不监听端口，但 launchd 里有进程：是启动中，不能给「启动」按钮
        XCTAssertEqual(phase(down, alive: true), .starting)
        XCTAssertEqual(phase(down), .stopped)
        XCTAssertEqual(phase(down, starting: true), .starting)
        XCTAssertEqual(phase(down, alive: true, stopping: true), .stopping)
    }

    func testPhaseFromLoadingReason() {
        var h = ServerAPI.Health()
        h.status = .loading
        XCTAssertEqual(phase(h), .starting)                 // 没给 loading 详情
        h.loading = .init(model: "X", reason: "startup")
        XCTAssertEqual(phase(h), .starting)
        h.loading = .init(model: "X", reason: "switch")
        XCTAssertEqual(phase(h), .switching)
        h.loading = .init(model: "X", reason: "recover")
        XCTAssertEqual(phase(h), .recovering)
    }

    func testPhaseOldServerSwitch() {
        // 旧服务切换期间先照常应答 ok、换模型时报待命：本应用的切换请求在途时都算切换中
        var h = ServerAPI.Health()
        h.status = .ok
        XCTAssertEqual(phase(h), .running)
        XCTAssertEqual(phase(h, switching: true), .switching)
        h.status = .standby
        XCTAssertEqual(phase(h), .standby)
        XCTAssertEqual(phase(h, switching: true), .switching)
        XCTAssertEqual(phase(h, stopping: true), .stopping)
    }

    func testLaunchctlPID() {
        // launchctl list com.local.mlxserver 的原样输出
        let running = """
            {
            \t"LimitLoadToSessionType" = "Aqua";
            \t"Label" = "com.local.mlxserver";
            \t"OnDemand" = false;
            \t"LastExitStatus" = 0;
            \t"PID" = 92465;
            \t"Program" = "/usr/bin/python3";
            };
            """
        XCTAssertEqual(MLXServerController.parseLaunchctlPID(running), 92465)
        let idle = running.replacingOccurrences(of: "\t\"PID\" = 92465;\n", with: "")
        XCTAssertNil(MLXServerController.parseLaunchctlPID(idle))
        XCTAssertNil(MLXServerController.parseLaunchctlPID(""))
    }

    // MARK: /model/switch

    func testSwitchReceipt() {
        XCTAssertEqual(ServerAPI.parseSwitch(json(#"{"ok": true, "pending": false, "message": "已切换到 A（12.3s）"}"#),
                                             error: nil),
                       Receipt(kind: .ok, text: "已切换到 A（12.3s）"))
        XCTAssertEqual(ServerAPI.parseSwitch(json(#"{"ok": false, "pending": true, "message": "缺少草稿，已开始下载"}"#),
                                             error: nil).kind, .pending)
        // 成败只看字段：文案里没有「失败」也是失败，带「失败」字样的成功也是成功
        XCTAssertEqual(ServerAPI.parseSwitch(json(#"{"ok": false, "message": "已回滚到 A"}"#), error: nil).kind,
                       .failed)
        XCTAssertEqual(ServerAPI.parseSwitch(json(#"{"ok": true, "message": "首次失败，重试后已切换"}"#), error: nil).kind,
                       .ok)
        // 400：只有 error
        XCTAssertEqual(ServerAPI.parseSwitch(json(#"{"ok": false, "error": "需要 path 或已知的 id"}"#), error: nil),
                       Receipt(kind: .failed, text: "需要 path 或已知的 id"))
        // 连不上
        let r = ServerAPI.parseSwitch(nil, error: "服务未运行或正在重启")
        XCTAssertEqual(r.kind, .failed)
        XCTAssertTrue(r.text.contains("服务未运行或正在重启"))
    }

    // MARK: /models/available

    func testModelsOldServerDegrades() {
        let l = ServerAPI.parseModels(json(#"""
            {"current": "local", "current_path": "/Users/u/Desktop/model/Qwen3.8-27B-oQ4",
             "models": [{"id": "Qwen3.8-27B-oQ4", "path": "/Users/u/Desktop/model/Qwen3.8-27B-oQ4",
                         "size_gb": 16.6}]}
            """#))
        let m = l.models[0]
        XCTAssertTrue(m.supported)          // 旧服务不报，列出来的都当能用
        XCTAssertNil(m.draftReady)
        XCTAssertEqual(m.detailText, "16.6GB")
        // 服务端把 id 报成 "local" 时按路径仍认得出当前模型
        XCTAssertTrue(ServerAPI.isCurrent(m, path: l.currentPath, id: l.current))
        XCTAssertTrue(ServerAPI.isCurrent(m, path: l.currentPath + "/", id: ""))
        XCTAssertFalse(ServerAPI.isCurrent(m, path: "/Users/u/Desktop/model/Other", id: "Qwen3.8-27B-oQ4"))
        // 服务端没报路径时才按 id
        XCTAssertTrue(ServerAPI.isCurrent(m, path: "", id: "Qwen3.8-27B-oQ4"))
        XCTAssertFalse(ServerAPI.isCurrent(m, path: "", id: ""))
    }

    func testModelsV2Fields() {
        let l = ServerAPI.parseModels(json(#"""
            {"current": "A", "current_path": "/m/A", "models": [
              {"id": "Qwen3.8-27B-GGUF", "path": "/m/g", "size_gb": 17.6, "format": "gguf",
               "family": "Qwen3.8-27B", "supported": true, "reason": "", "draft_ready": false, "vision": true},
              {"id": "Qwen3-0.6B-4bit", "path": "/m/s", "size_gb": 0.3, "format": "mlx", "family": "",
               "supported": false, "reason": "splash 不支持这个模型家族", "draft_ready": null, "vision": false}
            ]}
            """#))
        XCTAssertEqual(l.models[0].detailText, "GGUF · 17.6GB · Qwen3.8-27B · 能看图 · 草稿待下载")
        XCTAssertFalse(l.models[1].supported)
        XCTAssertEqual(l.models[1].reason, "splash 不支持这个模型家族")
        XCTAssertNil(l.models[1].draftReady)
    }

    // MARK: /stats

    func testStatsOldServerDegrades() {
        // 线上旧服务的原样应答：十进制 GB、60 秒窗口，没有累计命中率与 recent
        let s = ServerAPI.parseStats(json(#"""
            {"rpm": 0.0, "tpm_in": 0, "tpm_out": 0, "tpm_total": 0, "window_requests": 0,
             "window_seconds": 60, "cache_hit_rate": 0.0, "total_requests": 16, "total_in": 164154,
             "total_out": 12792, "total_cached": 144544, "uptime": 8814.8, "model": "Qwen3.8-27B-oQ4",
             "mlx_active_gb": 23.25, "mlx_peak_gb": 23.25, "system_total_gb": 137.4}
            """#), physicalGiB: 128)
        XCTAssertEqual(s.systemTotalGB, 128)
        XCTAssertEqual(s.mlxActiveGB, 21.66, accuracy: 0.01)     // 23.25 GB ≈ 21.65 GiB
        XCTAssertEqual(s.cacheHitRateTotal ?? -1, 88.05, accuracy: 0.01)   // 空闲时不再是 0
        XCTAssertNil(s.decodeTps)
        XCTAssertNil(s.ttftP50)
        XCTAssertNil(s.activityText)
        XCTAssertNil(s.pressureWarning)
    }

    func testStatsV2() {
        let s = ServerAPI.parseStats(json(#"""
            {"total_requests": 3, "total_in": 0, "mlx_active_gb": 21.7, "system_total_gb": 128,
             "cache_hit_rate_total": 92.5,
             "recent": {"requests": 3, "ttft_p50": 0.42, "decode_tps": 38.2, "prefill_tps": null},
             "context_limit": 65536, "active": [], "thermal_state": "nominal", "memory_pressure": "normal"}
            """#), physicalGiB: 128)
        XCTAssertEqual(s.mlxActiveGB, 21.7, accuracy: 0.001)    // 新服务已是 GiB，不再折算
        XCTAssertEqual(s.cacheHitRateTotal, 92.5)
        XCTAssertEqual(s.decodeTps, 38.2)
        XCTAssertEqual(s.ttftP50, 0.42)
        XCTAssertNil(s.prefillTps)
        XCTAssertNil(s.pressureWarning)

        // 还没有任何请求：没有命中率可言，而不是 0%
        let fresh = ServerAPI.parseStats(json(#"{"total_in": 0, "total_cached": 0}"#), physicalGiB: 128)
        XCTAssertNil(fresh.cacheHitRateTotal)

        let busy = ServerAPI.parseStats(json(#"""
            {"recent": {"prefill_tps": 260.0},
             "active": [{"phase": "prefill", "prompt_tokens": 14352, "prompt_processed": 9216,
                         "generated": 0, "age_s": 35.2}]}
            """#), physicalGiB: 128)
        XCTAssertEqual(busy.activityText, "预填 9,216/14,352 · 约剩 20s")
    }

    func testActivityText() {
        var s = ServerStats()
        s.active = [ActiveRequest(phase: "prefill", promptTokens: 14352, promptProcessed: 9216, generated: 0)]
        XCTAssertEqual(s.activityText, "预填 9,216/14,352")     // 不知道预填速度就不估时间
        s.prefillTps = 100
        s.active[0].promptProcessed = 0
        XCTAssertEqual(s.activityText, "预填 0/14,352 · 约剩 2m24s")
        s.active = [ActiveRequest(phase: "decode", promptTokens: 14352, promptProcessed: 14352, generated: 312),
                    ActiveRequest(phase: "queued", promptTokens: 900, promptProcessed: 0, generated: 0)]
        XCTAssertEqual(s.activityText, "生成中 · 已生成 312 token · 另有 1 个请求")
        s.active = [ActiveRequest(phase: "queued", promptTokens: 900, promptProcessed: 0, generated: 0)]
        XCTAssertEqual(s.activityText, "排队中")
    }

    func testPressureWarning() {
        var s = ServerStats()
        s.thermalState = "fair"
        XCTAssertNil(s.pressureWarning)        // 推理时的常态
        s.thermalState = "serious"
        XCTAssertEqual(s.pressureWarning, "机器偏热，推理可能降速")
        s.memoryPressure = "warn"
        XCTAssertEqual(s.pressureWarning, "机器偏热，推理可能降速；内存紧张")
    }

    // MARK: 模型库

    func testResolveGGUF() {
        let r = ServerAPI.parseResolve(json(#"""
            {"ok": true, "repo": "unsloth/Qwen3.8-27B-GGUF", "size_gb": 300.1, "files": 40,
             "mlx_ready": false, "format": "gguf", "mmproj": "mmproj-F16.gguf",
             "variants": [
               {"name": "UD-Q4_K_XL", "files": ["Qwen3.8-27B-UD-Q4_K_XL.gguf"], "size_gb": 17.6,
                "supported": true, "reason": ""},
               {"name": "IQ1_S", "files": 1, "size_gb": 6.2, "supported": false, "reason": "量化类型不支持"}
             ]}
            """#))
        XCTAssertNil(r.error)
        XCTAssertEqual(r.repo, "unsloth/Qwen3.8-27B-GGUF")
        XCTAssertEqual(r.info.format, "gguf")
        XCTAssertTrue(r.info.hasMMProj)
        XCTAssertEqual(r.info.variants.map(\.name), ["UD-Q4_K_XL", "IQ1_S"])
        XCTAssertEqual(r.info.variants[0].sizeGB, 17.6)
        XCTAssertFalse(r.info.variants[1].supported)

        // 旧服务：没有 format / variants，照旧直接下载
        let old = ServerAPI.parseResolve(json(#"""
            {"ok": true, "repo": "mlx-community/X", "size_gb": 36.8, "files": 12, "mlx_ready": true}
            """#))
        XCTAssertEqual(old.info.format, "")
        XCTAssertTrue(old.info.variants.isEmpty)
        XCTAssertFalse(old.info.hasMMProj)

        XCTAssertEqual(ServerAPI.parseResolve(json(#"{"error": "仓库不存在"}"#)).error, "仓库不存在")
        XCTAssertFalse(ServerAPI.parseResolve(json(#"{"format": "gguf", "mmproj": null}"#)).info.hasMMProj)
        XCTAssertFalse(ServerAPI.parseResolve(json(#"{"format": "gguf", "mmproj": false}"#)).info.hasMMProj)
    }

    func testPendingText() {
        let p = ServerAPI.Health.Pending(model: "Qwen3.8-27B-GGUF", path: "/m/g",
                                         draftRepo: "z-lab/Qwen3.8-27B-DFlash")
        var d = DownloadState()
        XCTAssertEqual(ServerPanel.pendingText(p, download: d), "等草稿下载 · 下完切到 Qwen3.8-27B-GGUF")
        d.status = "running"; d.repo = "z-lab/Qwen3.8-27B-DFlash"; d.percent = 45.3
        XCTAssertEqual(ServerPanel.pendingText(p, download: d), "等草稿下载 45% · 下完切到 Qwen3.8-27B-GGUF")
        d.status = "done"
        XCTAssertEqual(ServerPanel.pendingText(p, download: d), "草稿已下完 · 正在切到 Qwen3.8-27B-GGUF")
        // 下载条里是别的仓库：不拿它的进度冒充草稿进度
        d.status = "running"; d.repo = "mlx-community/Other"
        XCTAssertEqual(ServerPanel.pendingText(p, download: d), "等草稿下载 · 下完切到 Qwen3.8-27B-GGUF")
    }

    func testDownloadNameWithVariant() {
        var d = DownloadState()
        d.repo = "unsloth/Qwen3.8-27B-GGUF"
        XCTAssertEqual(d.name, "Qwen3.8-27B-GGUF")
        d.variant = "UD-Q4_K_XL"
        XCTAssertEqual(d.name, "Qwen3.8-27B-GGUF · UD-Q4_K_XL")
    }

    func testShortModelNameKeepsGGUFQuant() {
        XCTAssertEqual(ServerPanel.shortModelName("Huihui-Qwen3.8-27B-abliterated-GGUF-UD-Q4_K_XL"),
                       "Qwen3.8-27B·去围栏·UD-Q4_K_XL")
        // 原有 MLX 命名不受影响
        XCTAssertEqual(ServerPanel.shortModelName("Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-mlx-8bit"),
                       "Qwen3.6-35B-A3B·去围栏·8bit")
    }

    // MARK: 客户端识别

    func testClaudeCodeRecognized() {
        // 原生安装的 Claude Code：lsof 报的进程名是版本号，命令行以 claude 开头
        XCTAssertEqual(SystemMonitor.prettify(name: "2.1.234", command: "claude --dangerously-skip-permissions"),
                       "Claude Code")
        XCTAssertEqual(SystemMonitor.prettify(name: "2.1.233", command: ""), "Claude Code")
        XCTAssertEqual(SystemMonitor.prettify(name: "claude", command: "claude --session-id 1234abcd-ef"),
                       "Claude Code · 1234abcd")
        XCTAssertEqual(SystemMonitor.prettify(name: "python3.12", command: "/usr/bin/python3 dsh.py"),
                       "Python 脚本")
    }
}
