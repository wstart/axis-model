"""模型管理：发现、检查、下载、加载与切换。推理在 splash 或 strata 子进程里，这里只管它们的生命周期。"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

# 必须在 import hub 之前设：hfgrab 导入时就读取 HF_ENDPOINT，下载子进程也继承它
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import hub
import splash_backend
import strata_backend
from splash_backend import SplashError
from stats import Stats
from strata_backend import StrataError

MODEL_ROOTS: list[str] = ["~/Desktop/model"]
# 对外固定别名：客户端永远用这个名字，换模型不必改任何配置。
# 请求里带什么 model 值都照单接收（本服务同时只加载一个模型，
# 没有按名路由的必要），响应里回填这个别名以保持一致。
MODEL_ALIAS = "axis_model"
DOWNLOADER: "hub.Downloader | None" = None
# 记下当前模型的状态文件放在这里，按端口分文件（见 Backend.startup）
STATE_DIR = Path("~/Library/Application Support/AxisModel").expanduser()
# 看门狗每隔多久查一次 splash；RECOVER_WINDOW 秒内最多自动恢复 RECOVER_LIMIT 次
WATCH_INTERVAL = 10
RECOVER_WINDOW, RECOVER_LIMIT = 600, 3


# ---------------- 模型目录 ----------------

_CHECKED: dict[str, tuple[Any, dict[str, Any]]] = {}


def _safe_has_run_config(d: Path) -> Path | None:
    try:
        return strata_backend.has_run_config(d)
    except (StrataError, OSError):
        return None


def _probe_splash(d: Path, splash_fmt: str) -> tuple[dict[str, Any] | None, str]:
    """用 splash 检查目录；返回 (成功结果, 失败原因)。"""
    if not splash_backend.installed():
        return None, splash_backend.INSTALL_HINT
    if not splash_fmt:
        return None, "目录下没有 splash 支持的权重文件"
    try:
        vis = bool(splash_backend.model_files(d)[2])
        fam = splash_backend.family(d)
        if not splash_backend.draft_repo(fam):
            raise SplashError(f"splash 还没有发布 {fam} 的草稿模型")
        return {"format": splash_fmt, "family": fam, "vision": vis}, ""
    except (SplashError, OSError, subprocess.SubprocessError) as e:
        return None, str(e)


def _probe_strata(d: Path) -> tuple[dict[str, Any] | None, str]:
    """用 strata 检查目录；返回 (成功结果, 失败原因)。"""
    if not strata_backend.installed():
        return None, strata_backend.INSTALL_HINT
    try:
        sr = strata_backend.check_model_dir(d)
        if sr.get("supported"):
            return sr, ""
        return None, sr.get("reason") or "strata 不支持这个模型"
    except (StrataError, OSError, subprocess.SubprocessError) as e:
        return None, str(e)


def check_model_dir(d: Path) -> dict[str, Any]:
    """splash / strata 能否加载这个目录：format、family、vision、supported、engine、engines、streaming。

    要起 model-check 子进程、GGUF 还要读十来 MB 的文件头，而应用每 2 秒轮询一次
    模型列表，所以按 (目录 mtime, splash_installed, strata_installed) 缓存：
    目录增删文件或安装/卸载引擎后立即刷新。
    """
    splash_inst = splash_backend.installed()
    strata_inst = strata_backend.installed()
    run_cfg = _safe_has_run_config(d)
    splash_fmt = splash_backend.model_format(d)
    fmt = splash_fmt or ("strata" if run_cfg else "") or "mlx"
    base: dict[str, Any] = {
        "format": fmt, "family": None, "vision": False, "supported": False,
        "reason": "", "engine": None, "engines": [], "streaming": False,
    }

    try:
        mtime = d.stat().st_mtime_ns
    except OSError as e:
        return dict(base, reason=str(e))

    key = str(d)
    cache_tag = (mtime, splash_inst, strata_inst)
    cached = _CHECKED.get(key)
    if cached is not None:
        if cached[0] == cache_tag:
            return cached[1]
        # 兼容外部测试直接按 mtime_ns 注入的旧式两元组缓存项
        if isinstance(cached[0], int) and cached[0] == mtime:
            v = dict(cached[1])
            v.setdefault("streaming", False)
            v.setdefault("engine", "splash" if v.get("supported") else None)
            v.setdefault("engines", [v["engine"]] if v.get("engine") else [])
            return v

    if any(d.glob("*.aria2")) or any(d.glob("*.incomplete")):
        r = dict(base, reason="下载未完成")
        if splash_inst or strata_inst:
            _CHECKED[key] = (cache_tag, r)
        return r

    if not splash_inst and not strata_inst:
        return dict(base, reason=f"{splash_backend.INSTALL_HINT}；或 {strata_backend.INSTALL_HINT}")

    splash_res, splash_reason = _probe_splash(d, splash_fmt)
    strata_res, strata_reason = _probe_strata(d)

    engines: list[str] = []
    if splash_res is not None:
        engines.append("splash")
    if strata_res is not None:
        engines.append("strata")
    streaming = bool(strata_res.get("streaming", False)) if strata_res else False

    if splash_res is not None and strata_res is not None:
        # 含 strata-*.json 或需要 SSD 专家流式时默认走 strata；否则 splash 优先（吃满 DFlash2 与前缀缓存）
        chosen = "strata" if (run_cfg or streaming) else "splash"
        if chosen == "strata":
            r = {
                "format": strata_res.get("format") or splash_res["format"],
                "family": strata_res.get("family") or splash_res["family"],
                "vision": bool(strata_res.get("vision", False)),
                "supported": True, "reason": "",
                "engine": "strata", "engines": engines, "streaming": streaming,
            }
        else:
            r = {
                "format": splash_res["format"],
                "family": splash_res["family"],
                "vision": splash_res["vision"],
                "supported": True, "reason": "",
                "engine": "splash", "engines": engines, "streaming": streaming,
            }
    elif splash_res is not None:
        r = {
            "format": splash_res["format"],
            "family": splash_res["family"],
            "vision": splash_res["vision"],
            "supported": True, "reason": "",
            "engine": "splash", "engines": ["splash"], "streaming": False,
        }
    elif strata_res is not None:
        r = {
            "format": strata_res.get("format") or fmt,
            "family": strata_res.get("family"),
            "vision": bool(strata_res.get("vision", False)),
            "supported": True, "reason": "",
            "engine": "strata", "engines": ["strata"], "streaming": streaming,
        }
    else:
        if splash_inst and not strata_inst:
            reason = strata_reason if (run_cfg and not splash_fmt) else splash_reason
        elif strata_inst and not splash_inst:
            if splash_fmt and strata_reason and "未安装" not in strata_reason:
                reason = f"{strata_reason}（{splash_backend.INSTALL_HINT}）"
            else:
                reason = strata_reason or splash_backend.INSTALL_HINT
        else:
            if run_cfg and not splash_fmt:
                reason = strata_reason
            elif splash_reason and strata_reason and strata_reason != splash_reason:
                reason = f"{splash_reason}（Strata：{strata_reason}）"
            else:
                reason = splash_reason or strata_reason
        r = dict(base, reason=reason)

    _CHECKED[key] = (cache_tag, r)
    return r


def _weights(d: Path, fmt: str) -> list[Path]:
    if fmt == "strata":
        return list(d.glob("*.gguf")) + list(d.glob("*.safetensors"))
    return list(d.glob("*.gguf" if fmt == "gguf" else "*.safetensors"))


def inspect_model_dir(path: str) -> dict[str, Any]:
    """检查一个目录能否作为模型加载，并读出关键信息（含双引擎支持与推荐引擎）。"""
    p = Path(path).expanduser()
    if not p.exists():
        return {"ok": False, "error": "路径不存在"}
    if not p.is_dir():
        return {"ok": False, "error": "不是目录"}
    run_cfg = _safe_has_run_config(p)
    splash_fmt = splash_backend.model_format(p)
    fmt = splash_fmt or ("strata" if run_cfg else "")
    weights = _weights(p, fmt)
    if not fmt or (fmt != "strata" and not weights):
        return {"ok": False, "error": "没有权重文件：MLX 模型要 config.json + .safetensors，"
                                      "GGUF 模型要 .gguf，或 Strata 启动配置 strata-*.json"}
    c = check_model_dir(p)
    if not c["supported"]:
        return {"ok": False, "error": c["reason"], "format": fmt,
                "engine": c["engine"], "engines": c["engines"], "streaming": c["streaming"]}

    out_fmt = c["format"] or fmt
    info: dict[str, Any] = {
        "ok": True, "path": str(p), "id": p.name, "family": c["family"], "format": out_fmt,
        "vision": c["vision"], "size_gb": round(sum(f.stat().st_size for f in weights) / 1e9, 2),
        "engine": c["engine"], "engines": c["engines"], "streaming": c["streaming"],
    }
    if out_fmt == "gguf":
        parts, _ = splash_backend.gguf_files(p)
        meta, _ = splash_backend.gguf_header(parts[0])
        arch = meta.get("general.architecture", "?")
        # 文件名去掉模型名就是量化版本：Qwen3.8-27B-UD-Q4_K_XL.gguf → UD-Q4_K_XL
        stem = splash_backend.SPLIT_GGUF.sub("", parts[0].name).removesuffix(".gguf")
        base = meta.get("general.basename") or meta.get("general.name") or ""
        ne = meta.get(f"{arch}.expert_count")
        info.update(shards=len(parts), arch=arch, model_type=arch,
                    quant=stem.removeprefix(base + "-") if base else stem,
                    moe=f"{ne}专家/激活{meta.get(f'{arch}.expert_used_count')}" if ne else "dense",
                    context=meta.get(f"{arch}.context_length"))
        return info
    info["shards"] = len(weights)
    if out_fmt == "strata" and not (p / "config.json").exists():
        info["arch"] = c["family"] or "strata"
        info["model_type"] = c["family"]
        info["quant"] = "strata"
        info["moe"] = "strata"
        return info
    try:
        cfg = json.loads((p / "config.json").read_text())
        t = cfg.get("text_config", cfg)
        info["arch"] = (cfg.get("architectures") or ["?"])[0]
        info["model_type"] = cfg.get("model_type")
        q = cfg.get("quantization") or {}
        info["quant"] = f"{q.get('bits')}bit" if q.get("bits") else "未量化(bf16/fp16)"
        ne = t.get("num_experts") or t.get("num_local_experts") or t.get("n_routed_experts")
        info["moe"] = f"{ne}专家/激活{t.get('num_experts_per_tok')}" if ne else "dense"
        info["context"] = t.get("max_position_embeddings") or t.get("model_max_length")
    except Exception as e:  # noqa: BLE001
        info["warning"] = f"config.json 解析失败：{e}"
    return info


def discover_models(roots: list[str]) -> list[dict[str, Any]]:
    """扫描模型目录（MLX、GGUF 或 strata-*.json）。能加载的排前；不能加载的也列出来并给原因，
    免得用户对着一个怎么也不出现的目录摸不着头脑。"""
    found: list[dict[str, Any]] = []
    for root in roots:
        rp = Path(root).expanduser()
        if not rp.is_dir():
            continue
        for d in sorted(rp.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            fmt = splash_backend.model_format(d) or ("strata" if _safe_has_run_config(d) else "")
            cfg = d / "config.json"
            # splash 的草稿模型只给主模型配对用，不能单独加载，别列出来让人误选
            if not fmt or (cfg.exists() and "dflash_config" in cfg.read_text(errors="ignore")):
                continue
            weights = _weights(d, fmt)
            has_model = bool(weights) or fmt == "strata"
            c = check_model_dir(d) if has_model else {
                "format": fmt, "family": None, "vision": False, "supported": False,
                "reason": "没有权重文件（.safetensors 或 .gguf）",
                "engine": None, "engines": [], "streaming": False}
            if c.get("engine") == "strata":
                draft_ready = True
            else:
                repo = splash_backend.draft_repo(c["family"]) if c["family"] else None
                draft_ready = bool(repo and splash_backend.find_draft(
                    repo, [str(rp)] + MODEL_ROOTS))
            found.append({"id": d.name, "path": str(d),
                          "size_gb": round(sum(f.stat().st_size for f in weights) / 1e9, 1),
                          **c,
                          "draft_ready": draft_ready})
    found.sort(key=lambda m: not m["supported"])    # 稳定排序，各组内仍按名字
    return found


def start_download(repo: str, subdir: str = "", variant: str = "") -> dict[str, Any]:
    """开始下载，体积在后台补查。

    不在这里同步查 repo_info：那是一次网络往返，大仓库（如 73 个文件、
    159 GB）会拖到客户端超时，而 hfgrab 启动后自己就会查元数据。
    体积拿不到也不影响下载，只是进度条少个分母。
    """
    r = DOWNLOADER.start(repo, 0.0, subdir=subdir, variant=variant)
    if r.get("ok"):
        def _fill_size(rp: str = repo, sd: str = subdir, v: str = variant):
            try:
                gb = hub.repo_info(rp, subdir=sd, variant=v).get("size_gb", 0.0)
                if gb and DOWNLOADER.state.get("repo") == rp:
                    DOWNLOADER.state["total_gb"] = gb
                    print(f"[下载] 体积已确认 {rp}: {gb} GB", flush=True)
            except Exception as e:
                # 拿不到只是进度条少个分母，下载本身不受影响
                print(f"[下载] 体积查询失败 {rp}: {e}", flush=True)
        threading.Thread(target=_fill_size, daemon=True).start()
    return r


# ---------------- 可调参数 ----------------

class Config:
    """采样默认值，客户端没给时补上。Qwen 官方推荐：思考模式 temp=0.6/top_p=0.95/top_k=20。"""

    def __init__(self):
        self.temperature = 0.7
        self.top_p = 0.8
        self.top_k = 20
        self.min_p = 0.0
        self.max_tokens = 4096          # 客户端没给时的默认上限
        # 默认关闭思考：实测同样问题 47tok/2.8s → 2tok/0.4s，答案一致，
        # 工具调用正确性也不受影响。复杂推理任务可随时打开。
        self.enable_thinking = False

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

    def update(self, data: dict[str, Any]) -> list[str]:
        changed = []
        for k, v in data.items():
            if not hasattr(self, k):
                continue
            old = getattr(self, k)
            try:
                if isinstance(old, bool):
                    v = bool(v)
                elif isinstance(old, int) and not isinstance(old, bool):
                    v = int(v)
                elif isinstance(old, float):
                    v = float(v)
            except (TypeError, ValueError):
                continue
            if v != old:
                setattr(self, k, v)
                changed.append(f"{k}: {old} → {v}")
        return changed


# ---------------- 后端 ----------------

class Backend:
    """当前加载的模型。推理全在 splash 或 strata 子进程里，这里只管加载、切换与运行状态。

    转发层与 /health 读这些：ready、model_id、model_path、format（mlx/gguf/strata）、
    family、vision（能否看图）、engine（splash/strata）、generation（每次成功加载加一，
    子进程换过就变）、loading（正在加载什么）、pending（等草稿下完再自动切过去的模型）。
    """

    def __init__(self, model_path: str, model_id: str, ctx_dir: Path | None,
                 cache_dir: Path | None = None, port: int = 1235):
        self.model_path = ""
        self.model_id = ""
        self.format = ""
        self.family: str | None = None
        self.vision = False
        self.engine = ""
        self.generation = 0
        self.loading: dict[str, Any] | None = None
        self.pending: dict[str, str] | None = None
        self._pending_engine = "auto"
        self.cfg = Config()
        self.stats = Stats(context_dir=ctx_dir)
        self.splash = splash_backend.Splash(port, cache_dir, MODEL_ALIAS)
        self.strata = strata_backend.Strata(port, cache_dir, MODEL_ALIAS)
        self._load_error: Exception | None = None
        self._lock = threading.Lock()
        self._serving: dict[str, Any] | None = None     # 该在跑的模型：回滚与看门狗恢复用
        self._waiter: threading.Thread | None = None    # 等草稿下载的线程
        self._recoveries: list[float] = []              # 看门狗最近几次恢复的时间
        self._state_file: Path | None = None            # 见 startup
        self._model_arg = ""

        # 没有模型也要把服务起起来：下载模型的接口本身就跑在这个服务里，
        # 没模型就退出的话，新机器上用户永远没法通过应用下载第一个模型。
        if not splash_backend.installed() and not strata_backend.installed():
            self._load_error = SplashError(
                f"{splash_backend.INSTALL_HINT}；或 {strata_backend.INSTALL_HINT}"
            )
            print(f"[启动] {self._load_error}；进入待命模式", flush=True)
        elif model_path:
            print(f"[启动] {self.load(model_path, model_id, reason='startup')}", flush=True)

    @property
    def active_engine(self):
        """当前活跃的推理子进程包装对象；未激活时默认返回 self.splash 保持兼容。"""
        return self.strata if self.engine == "strata" else self.splash

    def _runner(self, name: str):
        return self.strata if name == "strata" else self.splash

    @property
    def ready(self) -> bool:
        """模型是否真的可用（待命模式下为 False）。"""
        return bool(self.model_path) and self.active_engine.alive

    def stop(self) -> None:
        """停止所有引擎子进程并退出服务前清理，避免留下孤儿进程。"""
        self._serving = None
        self.model_path = ""
        self.engine = ""
        for runner in (self.splash, self.strata):
            try:
                runner.stop()
            except Exception as e:  # noqa: BLE001
                print(f"[退出] 停止推理引擎失败：{e}", flush=True)

    def startup(self, model_arg: str, model_id: str, state_file: Path, engine: str = "auto"):
        """命令行启动时加载模型（main 已先占住端口，这里在后台线程跑）。

        用户在应用里换过模型或切过引擎，服务重启（重启电脑、更新）后应接着用换上的那个，
        而不是退回 plist 里写的：所以每次成功加载都把 {model_arg, path, engine} 记进
        state_file。只有 --model 和记录里的 model_arg 一致才沿用记录——install.sh
        改了 plist 里的 --model，说明用户重新选过，以 plist 为准。
        """
        self._state_file = state_file
        self._model_arg = model_arg
        path = model_arg
        use_engine = engine or "auto"
        try:
            st = json.loads(state_file.read_text())
        except (OSError, ValueError):
            st = {}
        if (st.get("model_arg") == model_arg and st.get("path") not in (None, "")
                and Path(st["path"]).is_dir()):
            if st["path"] != model_arg:
                print(f"[启动] 沿用上次换上的模型 {st['path']}", flush=True)
                # --model-id 是给 --model 那个模型起的名字，换了模型就用目录名
                path, model_id = st["path"], ""
            saved_engine = st.get("engine")
            if use_engine == "auto" and saved_engine in ("splash", "strata"):
                use_engine = saved_engine
        if not path:
            print("[启动] 没有指定模型，进入待命模式：管理接口可用，推理接口返回 503", flush=True)
            return
        print(f"[启动] {self.load(path, model_id, reason='startup', engine=use_engine)}", flush=True)

    def load(self, path: str, model_id: str = "", reason: str = "switch",
             engine: str = "auto") -> str:
        """加载或切换模型，返回给用户看的结果（失败时含「失败」二字）。

        旧模型还在服务时，先把检查和准备都做完（家族、草稿、准备目录）：缺草稿要
        下载几十分钟，这期间不能让服务待命。都通过了才停旧的起新的——两份
        几十 GB 的权重同时在内存里放不下。新的起不来，就用旧模型的准备目录和原引擎
        把它恢复回来。reason 是 startup / switch / recover，/health 据此显示。
        engine 可选 auto（默认，splash 优先 + 流式/专属模型自动 Strata）、splash 或 strata。
        """
        with self._lock:
            return self._load_locked(path, model_id, reason, engine)

    def _prepare_target(self, p: Path, mid: str, engine: str) -> tuple[str, Path, str, str | None, bool, Path | None]:
        """校验目录、确定引擎并完成启动前准备，返回 (target_engine, prepared, fmt, fam, vision, draft)。"""
        if engine not in ("auto", "splash", "strata"):
            raise SplashError(f"不支持的引擎：{engine}（可选 auto / splash / strata）")
        run_cfg = _safe_has_run_config(p)
        fmt = splash_backend.model_format(p) or ("strata" if run_cfg else "")
        if not p.is_dir() or not fmt:
            raise SplashError(f"路径不存在或不是模型目录：{p}")

        info = check_model_dir(p)
        if engine == "auto":
            if not info["supported"]:
                raise SplashError(info["reason"])
            target_engine = info["engine"]
        else:
            target_engine = engine

        if target_engine == "splash":
            if not splash_backend.installed():
                raise SplashError(splash_backend.INSTALL_HINT)
            if not splash_backend.model_format(p):
                raise SplashError(f"目录不含 splash 支持的权重：{p}")
            if any(p.glob("*.aria2")) or any(p.glob("*.incomplete")):
                raise SplashError("下载未完成")
            if info["supported"] and info.get("engine") == "splash":
                fam = info["family"]
                vision = bool(info["vision"])
                out_fmt = info["format"]
            else:
                vision = bool(splash_backend.model_files(p)[2])
                fam = splash_backend.family(p)
                out_fmt = splash_backend.model_format(p)
            draft = self._draft(fam, p, mid, engine=engine)
            prepared = splash_backend.prepare(p, draft)
            return "splash", prepared, out_fmt, fam, vision, draft

        # target_engine == "strata"
        if not strata_backend.installed():
            raise StrataError(strata_backend.INSTALL_HINT)
        if any(p.glob("*.aria2")) or any(p.glob("*.incomplete")):
            raise StrataError("下载未完成")
        if info["supported"] and info.get("engine") == "strata":
            fam = info["family"]
            vision = bool(info["vision"])
            out_fmt = info["format"] or fmt
        else:
            sr = strata_backend.check_model_dir(p)
            if not sr.get("supported"):
                raise StrataError(sr.get("reason") or f"strata 不支持这个模型：{p.name}")
            fam = sr.get("family")
            vision = bool(sr.get("vision", False))
            out_fmt = sr.get("format") or fmt
        prepared = strata_backend.prepare(
            p, alias=MODEL_ALIAS, port=self.strata.port, cache_dir=self.strata.cache_dir
        )
        return "strata", prepared, out_fmt, fam, vision, None

    def _load_locked(self, path: str, model_id: str, reason: str, engine: str = "auto") -> str:
        p = Path(path).expanduser()
        # 没起名或用的是旧默认值 local 时，用目录名：菜单栏里要看得出是哪个模型
        mid = model_id if model_id not in ("", "local") else p.name
        engine = (engine or "auto")
        if reason != "recover" and self.pending and self.pending["path"] != str(p):
            self.pending = None         # 又选了别的模型，之前等草稿的那个不再自动切
        self.loading = {"model": mid, "reason": reason, "since": int(time.time())}
        t = time.time()
        try:
            try:
                target_engine, prepared, out_fmt, fam, vision, draft = self._prepare_target(p, mid, engine)
            except (SplashError, StrataError, OSError, subprocess.SubprocessError) as e:
                self._load_error = e
                print(f"[加载] 失败，{'当前模型不变' if self.ready else '进入待命模式'}：{e}",
                      flush=True)
                return f"加载失败：{e}"

            old = self._serving if self.ready else None
            old_engine = (old.get("engine") or "splash") if old else ""
            self.model_path = ""
            self.active_engine.stop()
            if target_engine == "splash":
                assert draft is not None
                print(f"[加载] {p.name}（splash · 草稿 {draft.name}）", flush=True)
            else:
                print(f"[加载] {p.name}（Strata）", flush=True)

            runner = self._runner(target_engine)
            try:
                runner.start(prepared, mid)
            except (SplashError, StrataError, OSError, subprocess.SubprocessError) as e:
                self._load_error = e
                # 重新加载的就是当前模型且同一引擎时，新旧是同一个准备目录，再起一遍没有意义
                if old and (old_engine != target_engine or old["prepared"] != prepared):
                    print(f"[加载] 失败，恢复原模型 {old['id']}（{old_engine}）：{e}", flush=True)
                    try:
                        self._runner(old_engine).start(old["prepared"], old["id"])
                    except (SplashError, StrataError, OSError, subprocess.SubprocessError) as e2:
                        print(f"[加载] 原模型也没能恢复：{e2}", flush=True)
                        self.engine = ""
                    else:
                        self._activate(old)
                        return f"加载失败，已恢复原模型 {old['id']}：{e}"
                self.engine = ""
                print(f"[加载] 失败，进入待命模式：{e}", flush=True)
                return f"加载失败：{e}"

            if target_engine == "strata" and self.pending and self.pending["path"] == str(p):
                self.pending = None     # 已改用 Strata 启动，不再等旧的 splash 草稿自动切换
            self._activate({
                "path": str(p), "id": mid, "prepared": prepared,
                "format": out_fmt, "family": fam, "vision": vision,
                "engine": target_engine,
            })
            self._load_error = None      # 换上来的模型能用了，别再挂着之前的错误
            if reason != "recover":
                self._recoveries.clear()    # 用户手动加载过，看门狗重新计数
            took = time.time() - t
            if old and (old["id"] != mid or old_engine != target_engine):
                print(f"[切换] {old['id']}({old_engine}) → {mid}({target_engine})，耗时 {took:.1f}s", flush=True)
                return f"已切换到 {mid}（{took:.1f}s）"
            return f"已加载 {mid}（{took:.1f}s）"
        finally:
            self.loading = None

    def _activate(self, m: dict[str, Any]):
        """推理引擎已在 m 这个模型上就绪：更新对外状态，并记进状态文件。"""
        if not self._serving or self._serving["path"] != m["path"]:
            self.stats = Stats(context_dir=self.stats.context_dir)    # 换了模型，统计从头算
        self._serving = m
        self.engine = m.get("engine") or "splash"
        self.model_path, self.model_id = m["path"], m["id"]
        self.format, self.family, self.vision = m["format"], m["family"], m["vision"]
        self.generation += 1
        if self._state_file:        # 只有命令行启动的服务才记，测试里构造的不碰
            try:
                self._state_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._state_file.with_name(self._state_file.name + ".tmp")
                tmp.write_text(json.dumps({
                    "model_arg": self._model_arg,
                    "path": m["path"],
                    "engine": self.engine,
                }))
                tmp.replace(self._state_file)
            except OSError as e:
                print(f"[状态] 没能记下当前模型：{e}", flush=True)

    def _draft(self, fam: str | None, model_dir: Path, model_id: str, engine: str = "auto") -> Path:
        """模型家族配套的草稿模型目录。没下载过就自动下，下完自动加载：
        每个新家族的模型第一次用都会碰到，不该让用户自己去查该配哪个。"""
        repo = splash_backend.draft_repo(fam) if fam else None
        if not repo:
            raise SplashError(f"splash 还没有发布 {fam} 的草稿模型")
        # 草稿通常和模型放在同一个目录下
        draft = splash_backend.find_draft(repo, [str(model_dir.parent)] + MODEL_ROOTS)
        if draft:
            if self.pending and self.pending["path"] == str(model_dir):
                self.pending = None     # 等的就是它，草稿已就位
            return draft
        # 草稿下载期间用户又点了一次：别再发起下载（会因同一仓库在下载而被拒），
        # 也别丢掉下完自动切换
        st = DOWNLOADER.status() if DOWNLOADER else {}
        downloading = st.get("status") == "running" and st.get("repo") == repo
        if not downloading:
            r = start_download(repo) if DOWNLOADER else {"ok": False, "error": "下载器不可用"}
            if not r.get("ok"):
                raise SplashError(f"缺少配套的草稿模型 {repo}（1–4 GB），"
                                  f"请在「模型库」下载：{r.get('error')}")
        self.pending = {"model": model_id, "path": str(model_dir), "draft_repo": repo}
        self._pending_engine = engine
        if self._waiter is None:
            self._waiter = threading.Thread(target=self._load_after_download, daemon=True)
            self._waiter.start()
        raise SplashError(f"缺少配套的草稿模型 {repo}（1–4 GB），"
                          + ("正在下载" if downloading else "已开始下载") + "，下完自动"
                          + ("切换，当前模型继续可用" if self.ready else "加载"))

    def _load_after_download(self):
        while DOWNLOADER and DOWNLOADER.status().get("status") == "running":
            time.sleep(5)
        # 在锁里决定：期间用户若又选了别的模型，pending 已被清掉，就不去打扰
        with self._lock:
            self._waiter = None
            pending = self.pending
            if not pending:
                return
            if not splash_backend.find_draft(pending["draft_repo"],
                                             [str(Path(pending["path"]).parent)] + MODEL_ROOTS):
                self.pending = None
                self._load_error = SplashError(f"草稿模型 {pending['draft_repo']} 没有下载完成，"
                                               f"未切换到 {pending['model']}")
                print(f"[加载] {self._load_error}", flush=True)
                return
            print(f"[加载] {self._load_locked(pending['path'], pending['model'], 'switch', self._pending_engine)}",
                  flush=True)

    # ---------------- 看门狗 ----------------

    def watch(self):
        """每 WATCH_INTERVAL 秒查一次当前引擎，死了就重新加载当前模型。"""
        while True:
            time.sleep(WATCH_INTERVAL)
            try:
                self.check_engine()
            except Exception as e:  # noqa: BLE001  看门狗线程自己不能因意外退出
                print(f"[看门狗] 检查出错：{e}", flush=True)

    def _engine_down(self) -> str:
        """当前活跃引擎用不了时返回原因，否则空串。

        不看 /ready：内存紧张时它也回 503，模型其实还在。引擎 60 秒内连崩
        3 次后不再自己重启，进程还在、请求全回 500，只有 /status 的
        transport.stopped 看得出来。
        """
        serving = self._serving
        eng_name = (serving or {}).get("engine") or self.engine or "splash"
        runner = self._runner(eng_name)
        if not runner.alive:
            p = getattr(runner, "proc", None)
            code = p.returncode if p is not None and p.returncode is not None else "未知"
            return f"{eng_name} 进程已退出（退出码 {code}）"
        tr = (runner.status() or {}).get("transport") or {}
        if tr.get("stopped"):
            return f"{eng_name} 引擎反复崩溃后已停止自动重启（{tr.get('error') or '未说明原因'}）"
        return ""

    def check_engine(self):
        """看门狗的一次检查。正在加载或切换时跳过，由那边负责。"""
        serving = self._serving
        if not serving or not self._engine_down():
            return
        if not self._lock.acquire(blocking=False):
            return
        try:
            why = self._engine_down()
            if self._serving is not serving or not why:     # 期间换了模型，或已恢复
                return
            now = time.time()
            self._recoveries = [t for t in self._recoveries if now - t < RECOVER_WINDOW]
            if len(self._recoveries) >= RECOVER_LIMIT:
                # 反复恢复反复挂，多半是模型或机器的问题，别无休止地重载几十 GB
                self._serving = None
                self.model_path = ""
                self.engine = ""
                self.splash.stop()
                self.strata.stop()
                self._load_error = SplashError(
                    f"推理引擎 {RECOVER_WINDOW // 60} 分钟内自动恢复了 {RECOVER_LIMIT} 次仍然故障，"
                    f"已停止自动恢复，请在应用里重新加载模型。最近一次：{why}")
                print(f"[看门狗] {self._load_error}", flush=True)
                return
            self._recoveries.append(now)
            eng_name = serving.get("engine") or "auto"
            print(f"[看门狗] {why}，重新加载 {serving['id']}（{eng_name}）", flush=True)
            print(f"[看门狗] {self._load_locked(serving['path'], serving['id'], 'recover', eng_name)}",
                  flush=True)
        finally:
            self._lock.release()
