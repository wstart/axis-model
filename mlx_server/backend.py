"""模型管理：发现、检查、下载、加载与切换。推理在 splash 子进程里，这里只管它的生命周期。"""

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
from splash_backend import SplashError
from stats import Stats

MODEL_ROOTS: list[str] = ["~/Desktop/model"]
# 对外固定别名：客户端永远用这个名字，换模型不必改任何配置。
# 请求里带什么 model 值都照单接收（本服务同时只加载一个模型，
# 没有按名路由的必要），响应里回填这个别名以保持一致。
MODEL_ALIAS = "axis_model"
DOWNLOADER: "hub.Downloader | None" = None


# ---------------- 模型目录 ----------------

_CHECKED: dict[str, tuple[int, dict[str, Any]]] = {}


def check_model_dir(d: Path) -> dict[str, Any]:
    """splash 能否加载这个目录：format、family、vision、supported，不能时 reason 说明原因。

    要起 model-check 子进程、GGUF 还要读十来 MB 的文件头，而应用每 2 秒轮询一次
    模型列表，所以按目录 mtime 缓存：目录里增删文件（下载开始、结束）才重查。
    """
    r: dict[str, Any] = {"format": splash_backend.model_format(d) or "mlx", "family": None,
                         "vision": False, "supported": False, "reason": ""}
    if not splash_backend.installed():
        return dict(r, reason=splash_backend.INSTALL_HINT)   # 不缓存：装上后不必重启服务
    key, mtime = str(d), d.stat().st_mtime_ns
    if key in _CHECKED and _CHECKED[key][0] == mtime:
        return _CHECKED[key][1]
    try:
        if any(d.glob("*.aria2")) or any(d.glob("*.incomplete")):
            raise SplashError("下载未完成")
        r["vision"] = splash_backend.model_files(d)[2]
        r["family"] = splash_backend.family(d)
        if not splash_backend.draft_repo(r["family"]):
            raise SplashError(f"splash 还没有发布 {r['family']} 的草稿模型")
        r["supported"] = True
    except (SplashError, OSError, subprocess.SubprocessError) as e:
        r["reason"] = str(e)
    _CHECKED[key] = (mtime, r)
    return r


def _weights(d: Path, fmt: str) -> list[Path]:
    return list(d.glob("*.gguf" if fmt == "gguf" else "*.safetensors"))


def inspect_model_dir(path: str) -> dict[str, Any]:
    """检查一个目录能否作为模型由 splash 加载，并读出关键信息。"""
    p = Path(path).expanduser()
    if not p.exists():
        return {"ok": False, "error": "路径不存在"}
    if not p.is_dir():
        return {"ok": False, "error": "不是目录"}
    fmt = splash_backend.model_format(p)
    weights = _weights(p, fmt)
    if not fmt or not weights:
        return {"ok": False, "error": "没有权重文件：MLX 模型要 config.json + .safetensors，"
                                      "GGUF 模型要 .gguf"}
    c = check_model_dir(p)
    if not c["supported"]:
        return {"ok": False, "error": c["reason"], "format": fmt}

    info: dict[str, Any] = {
        "ok": True, "path": str(p), "id": p.name, "family": c["family"], "format": fmt,
        "vision": c["vision"], "size_gb": round(sum(f.stat().st_size for f in weights) / 1e9, 2),
    }
    if fmt == "gguf":
        parts, _ = splash_backend.gguf_files(p)
        meta, _ = splash_backend.gguf_header(parts[0])
        arch = meta.get("general.architecture", "?")
        # 文件名去掉模型名就是量化版本：Qwen3.8-27B-UD-Q4_K_XL.gguf → UD-Q4_K_XL
        stem = splash_backend.SPLIT_GGUF.sub("", parts[0].name).removesuffix(".gguf")
        base = meta.get("general.basename") or ""
        ne = meta.get(f"{arch}.expert_count")
        info.update(shards=len(parts), arch=arch, model_type=arch,
                    quant=stem.removeprefix(base + "-") if base else stem,
                    moe=f"{ne}专家/激活{meta.get(f'{arch}.expert_used_count')}" if ne else "dense",
                    context=meta.get(f"{arch}.context_length"))
        return info
    info["shards"] = len(weights)
    try:
        cfg = json.loads((p / "config.json").read_text())
        t = cfg.get("text_config", cfg)
        info["arch"] = (cfg.get("architectures") or ["?"])[0]
        info["model_type"] = cfg.get("model_type")
        q = cfg.get("quantization") or {}
        info["quant"] = f"{q.get('bits')}bit" if q.get("bits") else "未量化(bf16/fp16)"
        ne = t.get("num_experts") or t.get("num_local_experts")
        info["moe"] = f"{ne}专家/激活{t.get('num_experts_per_tok')}" if ne else "dense"
        info["context"] = t.get("max_position_embeddings")
    except Exception as e:  # noqa: BLE001
        info["warning"] = f"config.json 解析失败：{e}"
    return info


def discover_models(roots: list[str]) -> list[dict[str, Any]]:
    """扫描模型目录（MLX 或 GGUF）。能加载的排前；不能加载的也列出来并给原因，
    免得用户对着一个怎么也不出现的目录摸不着头脑。"""
    found: list[dict[str, Any]] = []
    for root in roots:
        rp = Path(root).expanduser()
        if not rp.is_dir():
            continue
        for d in sorted(rp.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            fmt = splash_backend.model_format(d)
            cfg = d / "config.json"
            # splash 的草稿模型只给主模型配对用，不能单独加载，别列出来让人误选
            if not fmt or (cfg.exists() and "dflash_config" in cfg.read_text(errors="ignore")):
                continue
            weights = _weights(d, fmt)
            c = check_model_dir(d) if weights else {
                "format": fmt, "family": None, "vision": False, "supported": False,
                "reason": "没有权重文件（.safetensors 或 .gguf）"}
            repo = splash_backend.draft_repo(c["family"]) if c["family"] else None
            found.append({"id": d.name, "path": str(d),
                          "size_gb": round(sum(f.stat().st_size for f in weights) / 1e9, 1),
                          **c,
                          "draft_ready": bool(repo and splash_backend.find_draft(
                              repo, [str(rp)] + MODEL_ROOTS))})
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
    """当前加载的模型。推理全在 splash 子进程里，这里只管加载、切换与运行状态。"""

    def __init__(self, model_path: str, model_id: str, ctx_dir: Path | None,
                 cache_dir: Path | None = None, port: int = 1235):
        self.model_path = ""
        self.model_id = model_id
        self.cfg = Config()
        self.stats = Stats(context_dir=ctx_dir)
        self.splash = splash_backend.Splash(port, cache_dir, MODEL_ALIAS)
        self._load_error: Exception | None = None
        self._lock = threading.Lock()
        self._pending: tuple[str, str] | None = None    # 等草稿下完再切过去的模型

        # 没有模型也要把服务起起来：下载模型的接口本身就跑在这个服务里，
        # 没模型就退出的话，新机器上用户永远没法通过应用下载第一个模型。
        if not splash_backend.installed():
            self._load_error = SplashError(splash_backend.INSTALL_HINT)
            print(f"[启动] {splash_backend.INSTALL_HINT}；进入待命模式", flush=True)
        elif not model_path or not splash_backend.model_format(Path(model_path).expanduser()):
            print(f"[启动] 无可用模型（{model_path or '未指定'}），进入待命模式："
                  "管理接口可用，推理接口返回 503", flush=True)
        else:
            print(f"[启动] {self.load(model_path, model_id)}", flush=True)

    @property
    def ready(self) -> bool:
        """模型是否真的可用（待命模式下为 False）。"""
        return bool(self.model_path) and self.splash.alive

    def load(self, path: str, model_id: str = "") -> str:
        """加载或切换模型，返回给用户看的结果（失败时含「失败」二字）。

        旧模型还在服务时，先把检查和准备都做完（家族、草稿、准备目录）：缺草稿要
        下载几十分钟，这期间不能让服务待命。都通过了才停旧的起新的——两份
        几十 GB 的权重同时在内存里放不下。
        """
        p = Path(path).expanduser()
        with self._lock:
            t = time.time()
            self._pending = None        # 又选了别的模型，之前等草稿的那个不再自动切
            try:
                if not splash_backend.installed():
                    raise SplashError(splash_backend.INSTALL_HINT)
                if not splash_backend.model_format(p):
                    raise SplashError(f"路径不存在或不是模型目录：{p}")
                info = check_model_dir(p)
                if not info["supported"]:
                    raise SplashError(info["reason"])
                draft = self._draft(info["family"], p, model_id)
                prepared = splash_backend.prepare(p, draft)
            except (SplashError, OSError, subprocess.SubprocessError) as e:
                if self.ready:
                    print(f"[加载] 失败，当前模型不变：{e}", flush=True)
                else:
                    self._load_error = e
                    print(f"[加载] 失败，进入待命模式：{e}", flush=True)
                return f"加载失败：{e}"

            old = self.model_id if self.model_path else ""
            self.model_path = ""
            self.splash.stop()
            try:
                print(f"[加载] {p.name}（草稿 {draft.name}）", flush=True)
                self.splash.start(prepared, model_id or p.name)
            except (SplashError, OSError, subprocess.SubprocessError) as e:
                self._load_error = e
                print(f"[加载] 失败，进入待命模式：{e}", flush=True)
                return f"加载失败：{e}"
            self.model_path = str(p)
            self.model_id = model_id or p.name
            self._load_error = None      # 换上来的模型能用了，别再挂着之前的错误
            self.stats = Stats(context_dir=self.stats.context_dir)
            took = time.time() - t
            if old:
                print(f"[切换] {old} → {self.model_id}，耗时 {took:.1f}s", flush=True)
                return f"已切换到 {self.model_id}（{took:.1f}s）"
            return f"已加载 {self.model_id}（{took:.1f}s）"

    def _draft(self, fam: str, model_dir: Path, model_id: str) -> Path:
        """模型家族配套的草稿模型目录。没下载过就自动下，下完自动加载：
        每个新家族的模型第一次用都会碰到，不该让用户自己去查该配哪个。"""
        repo = splash_backend.draft_repo(fam)
        if not repo:
            raise SplashError(f"splash 还没有发布 {fam} 的草稿模型")
        # 草稿通常和模型放在同一个目录下
        draft = splash_backend.find_draft(repo, [str(model_dir.parent)] + MODEL_ROOTS)
        if draft:
            return draft
        r = start_download(repo) if DOWNLOADER else {"ok": False, "error": "下载器不可用"}
        if not r.get("ok"):
            raise SplashError(f"缺少配套的草稿模型 {repo}（1–4 GB），"
                              f"请在「模型库」下载：{r.get('error')}")
        self._pending = (str(model_dir), model_id)
        threading.Thread(target=self._load_after_download, args=(repo,), daemon=True).start()
        raise SplashError(f"缺少配套的草稿模型 {repo}（1–4 GB），已开始下载，下完自动"
                          + ("切换，当前模型继续可用" if self.ready else "加载"))

    def _load_after_download(self, repo: str):
        while DOWNLOADER.status().get("status") == "running":
            time.sleep(5)
        # 期间用户若又选了别的模型，_pending 已被清掉，就不去打扰
        pending = self._pending
        if pending and splash_backend.find_draft(repo, MODEL_ROOTS):
            print(f"[加载] {self.load(*pending)}", flush=True)

