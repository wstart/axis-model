"""双引擎架构（splash 优先 + Strata 兜底/可选）调度、回滚、看门狗、持久化与 HTTP/转发集成测试。

通过 monkeypatch 隔离 splash_backend 与 strata_backend，不依赖外部引擎或真实权重落盘。
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend
import proxy
import server
import splash_backend
from conftest import make_backend, request
from splash_backend import SplashError
from test_backend import make_gguf_model, make_model
from test_strata_backend import _free_port, _write_minimal_tokenizer

strata_backend = backend.strata_backend
StrataError = backend.StrataError


# ---------- 公共双引擎夹具 ----------

class _Proc:
    def __init__(self, code: int | None = None):
        self.returncode = code

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode = -9


@pytest.fixture
def dual_env(monkeypatch, tmp_path):
    """可控的 splash + strata 双引擎测试环境。"""
    root = tmp_path / "models"
    root.mkdir()
    drafts = tmp_path / "drafts"
    for repo in splash_backend.KNOWN_DRAFTS.values():
        make_model(drafts, repo.split("/")[-1], {"dflash_config": {}})

    state = SimpleNamespace(
        root=root,
        drafts=drafts,
        splash_installed=True,
        strata_installed=True,
        splash_unsupported=set(),   # 目录名集合
        strata_unsupported=set(),   # 目录名集合
        streaming_models=set(),     # 目录名集合
        splash_fail=set(),          # 模型名/准备目录名
        strata_fail=set(),          # 模型名/准备目录名
        splash_starts=[],
        strata_starts=[],
        splash_stops=0,
        strata_stops=0,
        prepare_calls=[],
        splash_status={"transport": {}},
        strata_status={
            "maximum_context_tokens": 131072,
            "memory_pressure": "normal",
            "thermal_state": "nominal",
            "memory_actual": {"current_bytes": 20 * 2**30, "peak_bytes": 24 * 2**30},
            "active_requests": [{"phase": "decode", "prompt_tokens": 2048,
                                 "prompt_processed": 2048, "generated_tokens": 16, "age_ms": 800}],
            "transport": {},
        },
    )

    def splash_family(p: Path) -> str:
        if p.name in state.splash_unsupported or "Gyro" in p.name:
            raise SplashError(f"splash 不支持这个模型：{p.name}")
        if "27B" in p.name:
            return "Qwen3.8-27B"
        if "35B" in p.name:
            return "Qwen3.6-35B-A3B"
        if "Flash" in p.name:
            return "Qwen3.8-Flash-Next"
        raise SplashError(f"splash 不支持这个模型：{p.name}")

    def strata_has_run_config(p: Path) -> Path | None:
        cfgs = sorted(p.glob("strata-*.json"))
        return cfgs[0] if cfgs else None

    def strata_check(p: Path, ram_gb: float | None = None) -> dict:
        if not state.strata_installed:
            return {"format": "mlx", "family": None, "vision": False,
                    "supported": False, "streaming": False,
                    "reason": strata_backend.INSTALL_HINT}
        if p.name in state.strata_unsupported:
            return {"format": splash_backend.model_format(p) or "mlx",
                    "family": None, "vision": False, "supported": False,
                    "streaming": False, "reason": f"strata 不支持这个模型：{p.name}"}
        streaming = p.name in state.streaming_models
        fmt = splash_backend.model_format(p) or ("strata" if strata_has_run_config(p) else "gguf")
        fam = "Gyro-S" if "Gyro" in p.name else ("Qwen3.8-Flash-Next" if "Flash" in p.name else "Qwen3.6-35B-A3B")
        return {
            "format": fmt,
            "family": fam,
            "vision": "VL" in p.name or "27B" in p.name,
            "supported": True,
            "streaming": streaming,
            "reason": "",
        }

    def strata_prepare(model_dir: Path, *, alias: str, port: int,
                       cache_dir: Path | None = None, ram_gb: float | None = None) -> Path:
        state.prepare_calls.append(("strata", model_dir.name, alias, port, cache_dir))
        out = tmp_path / "strata-prepared" / model_dir.name
        out.mkdir(parents=True, exist_ok=True)
        cfg = out / "strata-run.json"
        cfg.write_text(json.dumps({"model_name": alias, "aliases": [alias], "port": port}))
        return cfg

    def splash_start(self, prepared: Path, model_id: str, timeout: float = 900) -> float:
        if prepared.name in state.splash_fail or model_id in state.splash_fail:
            self.proc = _Proc(1)
            raise SplashError(f"splash 启动失败：{model_id}")
        self.proc = _Proc()
        state.splash_starts.append((prepared.name, model_id))
        return 0.5

    def splash_stop(self, timeout: float = 30) -> None:
        state.splash_stops += 1
        self.proc = None

    def strata_start(self, prepared: Path, model_id: str, timeout: float = 900) -> float:
        if prepared.parent.name in state.strata_fail or prepared.name in state.strata_fail or model_id in state.strata_fail:
            self.proc = _Proc(1)
            raise StrataError(f"strata 启动失败：{model_id}")
        self.proc = _Proc()
        state.strata_starts.append((prepared.name, model_id))
        return 0.8

    def strata_stop(self, timeout: float = 30) -> None:
        state.strata_stops += 1
        self.proc = None

    def strata_alive(self) -> bool:
        p = getattr(self, "proc", None)
        return p is not None and p.poll() is None

    monkeypatch.setattr(backend, "_CHECKED", {})
    monkeypatch.setattr(backend, "MODEL_ROOTS", [str(root), str(drafts)])

    monkeypatch.setattr(splash_backend, "installed", lambda: state.splash_installed)
    monkeypatch.setattr(splash_backend, "family", splash_family)
    monkeypatch.setattr(splash_backend, "draft_repo", lambda fam: splash_backend.KNOWN_DRAFTS.get(fam))
    monkeypatch.setattr(splash_backend, "prepare", lambda p, d: tmp_path / "splash-prepared" / p.name)
    monkeypatch.setattr(splash_backend.Splash, "start", splash_start)
    monkeypatch.setattr(splash_backend.Splash, "stop", splash_stop)
    monkeypatch.setattr(splash_backend.Splash, "status",
                        lambda self: state.splash_status if self.alive else None)

    monkeypatch.setattr(strata_backend, "INSTALL_HINT", "未安装 strata（测试提示）")
    monkeypatch.setattr(strata_backend, "installed", lambda: state.strata_installed)
    monkeypatch.setattr(strata_backend, "version", lambda: "0.2.28")
    monkeypatch.setattr(strata_backend, "has_run_config", strata_has_run_config)
    monkeypatch.setattr(strata_backend, "needs_streaming", lambda d, ram_gb=None: d.name in state.streaming_models)
    monkeypatch.setattr(strata_backend, "check_model_dir", strata_check)
    monkeypatch.setattr(strata_backend, "prepare", strata_prepare)
    monkeypatch.setattr(strata_backend.Strata, "alive", property(strata_alive))
    monkeypatch.setattr(strata_backend.Strata, "start", strata_start)
    monkeypatch.setattr(strata_backend.Strata, "stop", strata_stop)
    monkeypatch.setattr(strata_backend.Strata, "status",
                        lambda self: state.strata_status if self.alive else None)
    return state


# ---------- 1. 模型检测与自动选引擎 ----------

def test_engine_selection_rules_and_discovery(dual_env):
    root = dual_env.root
    # 1) 两边都支持且不流式 → splash 优先
    m_both = make_model(root, "Qwen3.6-35B-A3B-8bit")
    c_both = backend.check_model_dir(m_both)
    assert c_both["supported"] is True
    assert c_both["engine"] == "splash"
    assert c_both["engines"] == ["splash", "strata"]
    assert c_both["streaming"] is False

    # 2) 两边都支持但需要 SSD 专家流式 → 自动选 strata
    dual_env.streaming_models.add("Qwen3.8-Flash-Next-UD-Q6_K_XL")
    m_stream = make_gguf_model(root, "Qwen3.8-Flash-Next-UD-Q6_K_XL",
                               files=("Qwen3.8-Flash-Next-UD-Q6_K_XL.gguf",))
    c_stream = backend.check_model_dir(m_stream)
    assert c_stream["supported"] is True
    assert c_stream["engine"] == "strata"
    assert c_stream["engines"] == ["splash", "strata"]
    assert c_stream["streaming"] is True

    # 3) 仅包含 strata-*.json 的目录 → 自动发现并默认选 strata，draft_ready=True
    m_cfg = root / "Gyro-S-Run"
    m_cfg.mkdir()
    (m_cfg / "strata-gyro.json").write_text('{"model_name": "axis_model"}')
    c_cfg = backend.check_model_dir(m_cfg)
    assert c_cfg["supported"] is True
    assert c_cfg["format"] == "strata"
    assert c_cfg["engine"] == "strata"
    assert c_cfg["engines"] == ["strata"]

    # 4) Gyro 模型仅 strata 支持 → engine="strata", engines=["strata"]
    m_gyro = make_gguf_model(root, "Gyro-M-Q4", files=("Gyro-M-Q4.gguf",))
    c_gyro = backend.check_model_dir(m_gyro)
    assert c_gyro["engine"] == "strata" and c_gyro["engines"] == ["strata"]

    # 5) 仅 splash 支持
    dual_env.strata_unsupported.add("Qwen3.8-27B-4bit")
    m_splash_only = make_model(root, "Qwen3.8-27B-4bit")
    c_sp = backend.check_model_dir(m_splash_only)
    assert c_sp["engine"] == "splash" and c_sp["engines"] == ["splash"]

    # 6) 含 strata-*.json 且同时有 GGUF 权重 → 默认选 strata
    m_both_cfg = make_gguf_model(root, "Qwen3.8-27B-StrataOverride",
                                 files=("Qwen3.8-27B-UD-Q4_K_XL.gguf",))
    (m_both_cfg / "strata-custom.json").write_text("{}")
    c_override = backend.check_model_dir(m_both_cfg)
    assert c_override["engine"] == "strata"
    assert set(c_override["engines"]) == {"splash", "strata"}

    # discover_models 输出包含 engine/engines/streaming 且 strata 模型 draft_ready=True
    listed = {m["id"]: m for m in backend.discover_models([str(root)])}
    assert set(listed) == {
        "Qwen3.6-35B-A3B-8bit",
        "Qwen3.8-Flash-Next-UD-Q6_K_XL",
        "Gyro-S-Run",
        "Gyro-M-Q4",
        "Qwen3.8-27B-4bit",
        "Qwen3.8-27B-StrataOverride",
    }
    assert listed["Gyro-S-Run"]["draft_ready"] is True
    assert listed["Gyro-S-Run"]["format"] == "strata"
    assert listed["Qwen3.8-Flash-Next-UD-Q6_K_XL"]["draft_ready"] is True
    assert listed["Qwen3.8-Flash-Next-UD-Q6_K_XL"]["streaming"] is True

    # inspect_model_dir 透传字段且能检查仅含 strata-*.json 的目录
    ins_cfg = backend.inspect_model_dir(str(m_cfg))
    assert ins_cfg["ok"] is True and ins_cfg["engine"] == "strata"
    assert ins_cfg["engines"] == ["strata"] and ins_cfg["streaming"] is False
    ins_stream = backend.inspect_model_dir(str(m_stream))
    assert ins_stream["ok"] is True and ins_stream["engine"] == "strata"
    assert ins_stream["engines"] == ["splash", "strata"] and ins_stream["streaming"] is True


def test_cache_refreshes_when_engine_install_state_changes(dual_env):
    """缓存键包含 splash_installed 与 strata_installed，新装引擎无需改目录或重启即可生效。"""
    m = make_gguf_model(dual_env.root, "Gyro-S-Q4", files=("Gyro-S-Q4.gguf",))
    dual_env.splash_installed = False
    dual_env.strata_installed = False
    r0 = backend.check_model_dir(m)
    assert r0["supported"] is False
    assert "splash" in r0["reason"] and "strata" in r0["reason"]

    # 只装了 strata（M1/M2 或 macOS 15 场景）→ 不改目录 mtime 也立即识别为可用
    dual_env.strata_installed = True
    r1 = backend.check_model_dir(m)
    assert r1["supported"] is True and r1["engine"] == "strata" and r1["engines"] == ["strata"]

    # 两边都没装 vs 只装了 splash 却不支持 Gyro
    dual_env.strata_installed = False
    dual_env.splash_installed = True
    r2 = backend.check_model_dir(m)
    assert r2["supported"] is False and "不支持" in r2["reason"]


# ---------- 2. 双引擎加载、切换、回滚与清理 ----------

def test_strata_only_machine_starts_and_loads(dual_env):
    """未安装 splash 但安装了 strata 时，Backend 不进入纯错误待命，能正常加载与推理。"""
    dual_env.splash_installed = False
    m = make_model(dual_env.root, "Qwen3.6-35B-A3B-8bit")
    eng = backend.Backend(str(m), "local", None, cache_dir=dual_env.root / "cache", port=1235)
    assert eng.ready is True
    assert eng.engine == "strata"
    assert eng.active_engine is eng.strata
    assert eng._load_error is None
    assert dual_env.prepare_calls[-1] == ("strata", m.name, backend.MODEL_ALIAS, 1235, dual_env.root / "cache")

    # stop() 确保同时清理 splash 和 strata
    eng.stop()
    assert not eng.ready and eng.engine == ""
    assert dual_env.splash_stops >= 1 and dual_env.strata_stops >= 1


def test_forced_engine_switch_and_rollback_both_directions(dual_env, serve):
    """强制指定 engine='strata' / 'splash' 切换，以及跨引擎切换失败时精确回滚到旧模型 + 旧引擎。"""
    m1 = make_model(dual_env.root, "Qwen3.6-35B-A3B-8bit")
    m2 = make_model(dual_env.root, "Qwen3.8-27B-oQ4")
    eng = backend.Backend("", "", None, port=1235)
    assert "已加载" in eng.load(str(m1))
    assert eng.engine == "splash" and eng.active_engine is eng.splash

    # 1) 同模型强制切换到 strata 失败 → 回滚回 m1 + splash
    dual_env.strata_fail.add(m1.name)
    port = serve(eng)
    code, out = request(port, "POST", "/model/switch", {"path": str(m1), "engine": "strata"})
    res = json.loads(out)
    assert code == 200 and res["ok"] is False and "已恢复原模型" in res["message"]
    assert res["engine"] == "splash"
    assert eng.ready and eng.engine == "splash" and eng.model_path == str(m1)
    assert dual_env.splash_starts[-1][1] == m1.name

    # 2) 同模型强制切换到 strata 成功 → 再切到 m2 (splash) 失败 → 回滚回 m1 + strata
    dual_env.strata_fail.clear()
    code, out = request(port, "POST", "/model/switch", {"path": str(m1), "engine": "strata"})
    res = json.loads(out)
    assert code == 200 and res["ok"] is True and res["engine"] == "strata"
    assert eng.engine == "strata" and eng.active_engine is eng.strata

    dual_env.splash_fail.add(m2.name)
    code, out = request(port, "POST", "/model/switch", {"path": str(m2), "engine": "splash"})
    res = json.loads(out)
    assert code == 200 and res["ok"] is False and "已恢复原模型" in res["message"]
    assert res["engine"] == "strata" and res["model"] == m1.name
    assert eng.ready and eng.engine == "strata" and eng.model_path == str(m1)

    # 3) 非法 engine 参数被拒绝
    code, out = request(port, "POST", "/model/switch", {"path": str(m2), "engine": "unknown"})
    assert code == 400 and json.loads(out)["ok"] is False


def test_strata_load_clears_pending_splash_draft_for_same_model(dual_env, monkeypatch):
    """缺草稿处于 pending 时若用户显式改用 strata 加载该模型，应清掉 pending 避免后续意外切回。"""
    from test_backend import FakeDownloader
    dl = FakeDownloader()
    monkeypatch.setattr(backend, "DOWNLOADER", dl)
    monkeypatch.setattr(backend, "start_download", lambda repo, subdir="", variant="": dl.start(repo))
    monkeypatch.setattr(backend, "time", SimpleNamespace(time=time.time, sleep=lambda s: time.sleep(0.01)))
    monkeypatch.setattr(backend, "MODEL_ROOTS", [str(dual_env.root)])  # 草稿不在

    m = make_model(dual_env.root, "Qwen3.8-27B-oQ4")
    eng = backend.Backend("", "", None, port=1235)
    msg = eng.load(str(m), engine="splash")
    assert "已开始下载" in msg and eng.pending is not None

    waiter = eng._waiter
    msg2 = eng.load(str(m), engine="strata")
    assert "已加载" in msg2 and eng.engine == "strata" and eng.pending is None
    dl.state["status"] = "done"
    if waiter is not None:
        waiter.join(5)
    assert waiter is None or not waiter.is_alive()
    assert eng.engine == "strata"


# ---------- 3. 看门狗与状态持久化 ----------

def test_watchdog_recovers_strata_engine_and_gives_up(dual_env):
    m = make_gguf_model(dual_env.root, "Gyro-S-Q4", files=("Gyro-S-Q4.gguf",))
    eng = backend.Backend("", "", None, port=1235)
    assert "已加载" in eng.load(str(m))
    assert eng.engine == "strata"

    # 模拟 strata 进程退出 → 看门狗按 strata 恢复
    eng.strata.proc.kill()
    assert not eng.ready
    eng.check_engine()
    assert eng.ready and eng.engine == "strata"
    assert len(dual_env.strata_starts) == 2

    # 模拟 transport.stopped → 看门狗按 strata 恢复
    dual_env.strata_status["transport"] = {"stopped": True, "error": "metal fault"}
    eng.check_engine()
    assert len(dual_env.strata_starts) == 3

    # 连续失败达到上限 → 停止自动恢复
    eng._recoveries.clear()
    dual_env.strata_status["transport"] = {}
    dual_env.strata_fail.add(m.name)
    for _ in range(backend.RECOVER_LIMIT):
        eng.strata.proc.kill()
        eng.check_engine()
        assert not eng.ready
    eng.check_engine()
    assert "停止自动恢复" in str(eng._load_error)
    assert eng.engine == "" and not eng.ready


def test_state_file_persists_and_restores_engine(dual_env, tmp_path):
    a = make_model(dual_env.root, "Qwen3.6-35B-A3B-8bit")
    b = make_model(dual_env.root, "Qwen3.8-27B-oQ4")
    state = tmp_path / "state-1234.json"

    # 初始用 splash 启动 a，随后同路径切到 strata → state_file 记下 engine=strata
    eng = backend.Backend("", "", None, port=1235)
    eng.startup(str(a), "local", state)
    assert json.loads(state.read_text()) == {"model_arg": str(a), "path": str(a), "engine": "splash"}
    assert "已切换" in eng.load(str(a), engine="strata")
    assert json.loads(state.read_text()) == {"model_arg": str(a), "path": str(a), "engine": "strata"}

    # 重启服务（--model 仍为 a，--engine auto）→ 沿用 strata
    eng2 = backend.Backend("", "", None, port=1235)
    eng2.startup(str(a), "local", state, engine="auto")
    assert eng2.ready and eng2.model_path == str(a) and eng2.engine == "strata"

    # 切换到另一个模型 b（strata），再重启 → 沿用 b 与 strata
    assert "已切换" in eng2.load(str(b), engine="strata")
    eng3 = backend.Backend("", "", None, port=1235)
    eng3.startup(str(a), "my-name", state, engine="auto")
    assert eng3.ready and eng3.model_path == str(b) and eng3.engine == "strata"

    # install.sh 改了 --model 为 b（且 cli 显式指定 engine="splash"）→ 以新 plist 为准
    eng4 = backend.Backend("", "", None, port=1235)
    eng4.startup(str(b), "local", state, engine="splash")
    assert eng4.ready and eng4.model_path == str(b) and eng4.engine == "splash"


# ---------- 4. HTTP 接口、请求改写与 Strata 响应统计 ----------

def test_http_health_stats_models_inspect_with_strata(dual_env, serve):
    m = make_gguf_model(dual_env.root, "Gyro-S-Q4", files=("Gyro-S-Q4.gguf",))
    eng = backend.Backend("", "", None, port=1235)
    port = serve(eng)

    # 待命状态：engine 为 None
    h0 = json.loads(request(port, "GET", "/health")[1])
    assert h0["status"] == "standby" and h0["engine"] is None

    # 切到 strata 模型
    code, out = request(port, "POST", "/model/switch", {"path": str(m)})
    sw = json.loads(out)
    assert code == 200 and sw["ok"] is True and sw["engine"] == "strata"

    h1 = json.loads(request(port, "GET", "/health")[1])
    assert h1["status"] == "ok" and h1["engine"] == "strata" and h1["model"] == "Gyro-S-Q4"

    st = json.loads(request(port, "GET", "/stats")[1])
    assert st["engine"] == "strata"
    assert st["mlx_active_gb"] == 20.0 and st["mlx_peak_gb"] == 24.0
    assert st["context_limit"] == 131072
    assert st["active"][0]["phase"] == "decode"
    assert st["thermal_state"] == "nominal"

    mods = json.loads(request(port, "GET", "/v1/models")[1])["data"]
    assert mods[0]["owned_by"] == "strata"

    avail = json.loads(request(port, "GET", "/models/available")[1])
    entry = next(x for x in avail["models"] if x["id"] == "Gyro-S-Q4")
    assert entry["engine"] == "strata" and entry["engines"] == ["strata"] and entry["draft_ready"] is True

    ins = json.loads(request(port, "POST", "/model/inspect", {"path": str(m)})[1])
    assert ins["ok"] is True and ins["engine"] == "strata" and ins["engines"] == ["strata"]


def test_prepare_body_for_strata_and_splash_compatibility():
    cfg = backend.Config()
    # 默认 engine="splash" 完全向后兼容
    b_sp = proxy.prepare_body(
        {"model": "claude-haiku", "messages": [], "thinking": {"type": "enabled", "budget_tokens": 2048}},
        cfg, "/v1/messages",
    )
    assert b_sp["model"] == "axis_model"
    assert b_sp["chat_template_kwargs"]["enable_thinking"] is False
    assert b_sp["thinking"]["type"] == "enabled"

    # engine="strata"：/v1/messages 同步写 thinking={"type":"disabled"} 让 Strata 关思考
    b_st_msg = proxy.prepare_body(
        {"model": "claude-haiku", "messages": [], "thinking": {"type": "enabled", "budget_tokens": 2048}},
        cfg, "/v1/messages", engine="strata",
    )
    assert b_st_msg["model"] == "axis_model"
    assert b_st_msg["thinking"] == {"type": "disabled"}
    assert b_st_msg["temperature"] == cfg.temperature
    assert b_st_msg["top_p"] == cfg.top_p and isinstance(b_st_msg["top_k"], int)

    # engine="strata"：/v1/responses 同步写 reasoning.effort="none"
    b_st_resp = proxy.prepare_body(
        {"model": "gpt-5-codex", "input": "hi", "reasoning": {"effort": "high"}},
        cfg, "/v1/responses", engine="strata",
    )
    assert b_st_resp["reasoning"]["effort"] == "none"

    # engine="strata"：/chat/completions 保留 chat_template_kwargs，并在开启思考时去掉顶层关闭词
    cfg_on = backend.Config()
    cfg_on.enable_thinking = True
    b_st_chat = proxy.prepare_body(
        {"messages": [], "reasoning_effort": "none"},
        cfg_on, "/chat/completions", engine="strata",
    )
    assert "reasoning_effort" not in b_st_chat
    assert b_st_chat["chat_template_kwargs"]["enable_thinking"] is True
    assert b_st_chat["chat_template_kwargs"]["preserve_thinking"] is True


def test_proxy_tap_counts_strata_anthropic_and_openai_usage(serve, tmp_path):
    """验证代理转发到 Strata 格式响应时，Tap 对 Anthropic cache_read_input_tokens
    与 OpenAI prompt_tokens_details.cached_tokens 的统计完全准确。"""
    seen = []

    # 按 Strata serve/server.py 真实输出的格式构造响应
    strata_msg_sse = (
        b': keep-alive\n\n'
        b'event: message_start\n'
        b'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
        b'"model":"axis_model","content":[],"stop_reason":null,"stop_sequence":null,'
        b'"usage":{"input_tokens":120,"output_tokens":0}}}\n\n'
        b'event: content_block_start\n'
        b'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        b'event: content_block_delta\n'
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"OK"}}\n\n'
        b'event: content_block_stop\n'
        b'data: {"type":"content_block_stop","index":0}\n\n'
        b'event: message_delta\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},'
        b'"usage":{"input_tokens":1,"cache_creation_input_tokens":29,"cache_read_input_tokens":90,"output_tokens":7}}\n\n'
        b'event: message_stop\n'
        b'data: {"type":"message_stop"}\n\n'
    )
    strata_chat_sse = (
        b': keep-alive\n\n'
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"axis_model",'
        b'"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}\n\n'
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"axis_model",'
        b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"axis_model",'
        b'"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":11,"total_tokens":211,'
        b'"prompt_tokens_details":{"cached_tokens":150},"completion_tokens_details":{"reasoning_tokens":0}}}\n\n'
        b'data: [DONE]\n\n'
    )

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            payload = strata_msg_sse if self.path == "/v1/messages" else strata_chat_sse
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        eng = backend.Backend("", "", ctx_dir=tmp_path, port=srv.server_address[1])
        eng.model_path, eng.model_id, eng.engine, eng._load_error = "/fake/strata", "Gyro-S", "strata", None
        eng.strata = SimpleNamespace(port=srv.server_address[1], alive=True, status=lambda: None, stop=lambda: None)
        port = serve(eng)

        c1, _ = request(port, "POST", "/v1/messages", {
            "model": "claude-sonnet", "stream": True,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert c1 == 200
        assert seen[-1][0] == "/v1/messages"
        assert seen[-1][1]["model"] == "axis_model"
        assert seen[-1][1]["thinking"] == {"type": "disabled"}

        c2, _ = request(port, "POST", "/chat/completions", {
            "model": "deepseek-chat", "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert c2 == 200
        assert seen[-1][0] == "/v1/chat/completions"
        assert seen[-1][1]["model"] == "axis_model"

        st = json.loads(request(port, "GET", "/stats")[1])
        # Anthropic: 1 + 29 + 90 = 120 in, 90 cached, 7 out
        # OpenAI:    200 in, 150 cached, 11 out
        assert st["total_in"] == 320
        assert st["total_cached"] == 240
        assert st["total_out"] == 18
        assert st["cache_hit_rate"] == 75.0
        assert st["engine"] == "strata"
    finally:
        srv.shutdown()
        srv.server_close()


def test_tap_handles_strata_nonstream_and_responses_usage():
    """验证 Tap 对 Strata 非流式 Anthropic、OpenAI 与 Responses usage 的统计。"""
    # Anthropic 非流式（anthropic_collect 输出）
    t1 = proxy.Tap()
    t1.event({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "axis_model",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "cache_creation_input_tokens": 19,
                  "cache_read_input_tokens": 80, "output_tokens": 6},
    })
    assert (t1.in_tok, t1.cached, t1.out_tok, t1.stop) == (100, 80, 6, "end_turn")

    # OpenAI 非流式
    t2 = proxy.Tap()
    t2.event({
        "object": "chat.completion", "model": "axis_model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 250, "completion_tokens": 12,
                  "prompt_tokens_details": {"cached_tokens": 200}},
    })
    assert (t2.in_tok, t2.cached, t2.out_tok, t2.stop) == (250, 200, 12, "stop")

    # Responses 非流式
    t3 = proxy.Tap()
    t3.event({
        "id": "resp_1", "object": "response", "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        "usage": {"input_tokens": 150, "input_tokens_details": {"cached_tokens": 100},
                  "output_tokens": 9},
    })
    assert (t3.in_tok, t3.cached, t3.out_tok, t3.stop) == (150, 100, 9, "completed")


# ---------- 5. Axis HTTP Server ↔ 真实 strata serve --engine mock 端到端联调 ----------

def test_axis_server_e2e_with_real_strata_mock(tmp_path, monkeypatch):
    """真机端到端联调：ThreadingHTTPServer + Handler + Backend + proxy 连向真实 `strata serve --engine mock`。"""
    if not strata_backend.installed():
        pytest.skip("本机未安装 strata 与 macos-arm64-metal 组件，跳过端到端 mock 联调测试")

    metal_eng = strata_backend._find_metal_engine()
    assert metal_eng is not None

    monkeypatch.setenv("AXIS_STRATA_ARGS", "--engine mock")
    monkeypatch.setattr(backend, "_CHECKED", {})

    tok_dir = tmp_path / "tok"
    _write_minimal_tokenizer(tok_dir)

    model_dir = tmp_path / "Mock-Qwen3.8-Flash-Next"
    model_dir.mkdir()
    (model_dir / "strata-mock.json").write_text(json.dumps({
        "exe": str(metal_eng.exe),
        "tokenizer": str(tok_dir),
        "family": "Qwen3.8-Flash-Next",
        "args": ["--max-context", "32768"],
    }), encoding="utf-8")

    strata_port = _free_port()
    assert strata_port not in (1234, 1235, 1236)

    eng = backend.Backend("", "", ctx_dir=tmp_path / "ctx", cache_dir=tmp_path / "cache", port=strata_port)
    srv = None
    ax_port = 0
    try:
        load_msg = eng.startup(str(model_dir), "mock-flash", tmp_path / "state.json", engine="strata")
        # startup 打印并返回 None，校验就绪状态与引擎类型
        assert load_msg is None
        assert eng.ready is True and eng.engine == "strata"
        assert eng.active_engine is eng.strata and eng.strata.alive is True

        monkeypatch.setattr(server, "ENGINE", eng)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        ax_port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        # 1. GET /health
        code, raw = request(ax_port, "GET", "/health")
        assert code == 200
        health = json.loads(raw)
        assert health["status"] == "ok"
        assert health["engine"] == "strata"
        assert health["format"] == "strata"
        assert health["model"] == "mock-flash"

        # 2. GET /stats（初始态验证 engine、context_limit、mlx_active_gb）
        code, raw = request(ax_port, "GET", "/stats")
        assert code == 200
        st0 = json.loads(raw)
        assert st0["engine"] == "strata"
        assert st0["context_limit"] > 0
        assert isinstance(st0["mlx_active_gb"], (int, float)) and st0["mlx_active_gb"] >= 0
        assert st0["mlx_peak_gb"] >= st0["mlx_active_gb"]
        assert st0["total_requests"] == 0

        # 3. POST /v1/chat/completions（非流式 + 流式，验证 proxy 转发与 Tap 计入 /stats）
        code, raw = request(ax_port, "POST", "/v1/chat/completions", {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "stream": False,
        })
        assert code == 200
        chat = json.loads(raw)
        assert chat["model"] == backend.MODEL_ALIAS
        assert chat["choices"][0]["message"]["content"]
        exp_in = chat["usage"]["prompt_tokens"]
        exp_out = chat["usage"]["completion_tokens"]

        code, raw = request(ax_port, "POST", "/v1/chat/completions", {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "stream": True,
        })
        assert code == 200
        assert b"chat.completion.chunk" in raw and b"data: [DONE]" in raw
        exp_reqs = 2
        exp_in_total = exp_in * 2
        exp_out_total = exp_out * 2

        st_after_chat = json.loads(request(ax_port, "GET", "/stats")[1])
        assert st_after_chat["total_requests"] == exp_reqs
        assert st_after_chat["total_in"] == exp_in_total
        assert st_after_chat["total_out"] == exp_out_total

        # 4. POST /v1/messages 与 POST /v1/messages/count_tokens（Claude Code 协议）
        code, raw = request(ax_port, "POST", "/v1/messages/count_tokens", {
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "hello world"}],
        })
        assert code == 200
        cnt = json.loads(raw)
        assert isinstance(cnt.get("input_tokens"), int) and cnt["input_tokens"] > 0

        code, raw = request(ax_port, "POST", "/v1/messages", {
            "model": "claude-haiku",
            "max_tokens": 32,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        })
        assert code == 200
        msg = json.loads(raw)
        assert msg["type"] == "message"
        assert any(b.get("type") == "text" and b.get("text") for b in msg.get("content") or [])
        u_msg = msg["usage"]
        exp_reqs += 1
        exp_in_total += (
            (u_msg.get("input_tokens") or 0)
            + (u_msg.get("cache_read_input_tokens") or 0)
            + (u_msg.get("cache_creation_input_tokens") or 0)
        )
        exp_out_total += u_msg["output_tokens"]

        code, raw = request(ax_port, "POST", "/v1/messages", {
            "model": "claude-sonnet",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        })
        assert code == 200
        assert b"event: message_start" in raw and b"event: message_stop" in raw
        exp_reqs += 1
        # 与非流式同 prompt / max_tokens，校验最终 /stats 累计准确
        exp_in_total += (
            (u_msg.get("input_tokens") or 0)
            + (u_msg.get("cache_read_input_tokens") or 0)
            + (u_msg.get("cache_creation_input_tokens") or 0)
        )
        exp_out_total += u_msg["output_tokens"]

        # 5. POST /v1/responses（OpenAI Responses 协议，非流式 + 流式）
        code, raw = request(ax_port, "POST", "/v1/responses", {
            "model": "gpt-5-codex",
            "input": "hi",
            "max_output_tokens": 32,
            "reasoning": {"effort": "high"},
            "stream": False,
        })
        assert code == 200
        resp_obj = json.loads(raw)
        assert resp_obj["object"] == "response"
        assert resp_obj["reasoning"]["effort"] == "none"
        assert resp_obj["output"][0]["content"][0]["text"]
        exp_reqs += 1
        exp_in_total += resp_obj["usage"]["input_tokens"]
        exp_out_total += resp_obj["usage"]["output_tokens"]

        code, raw = request(ax_port, "POST", "/v1/responses", {
            "model": "gpt-5-codex",
            "input": "hi",
            "max_output_tokens": 32,
            "stream": True,
        })
        assert code == 200
        assert b"event: response.created" in raw and (
            b"event: response.completed" in raw or b"event: response.incomplete" in raw
        )
        exp_reqs += 1
        exp_in_total += resp_obj["usage"]["input_tokens"]
        exp_out_total += resp_obj["usage"]["output_tokens"]

        # 6. 最终 /stats 汇总校验（count_tokens 不计入，推理请求全数计入）
        st_final = json.loads(request(ax_port, "GET", "/stats")[1])
        assert st_final["engine"] == "strata"
        assert st_final["total_requests"] == exp_reqs
        assert st_final["total_in"] == exp_in_total
        assert st_final["total_out"] == exp_out_total
        assert st_final["recent"]["requests"] == exp_reqs
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        eng.stop()

    assert eng.ready is False
    assert eng.strata.alive is False
    assert eng.engine == ""
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", strata_port)) != 0
    if ax_port:
        with socket.socket() as probe:
            assert probe.connect_ex(("127.0.0.1", ax_port)) != 0
