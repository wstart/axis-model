"""网页界面：Axis 自带的一份 dsh（DeepSeek Harness，github.com/deepseek-ai/deepseek-harness）。

dsh 是 DeepSeek 的智能体框架，自带浏览器界面。这里把它的 web profile 当子进程起在本机
回环的对外端口 +2 上；本服务把模型接口以外的请求（页面、/api、WebSocket）原样转给它，
浏览器打开 :1234 就是 dsh，dsh 再经 :1234 调本机模型。

  - 私有安装：install-dsh.sh 把固定版本的 Node 与 dsh 装进 runtime 目录，DSH_HOME 也在
    里面，与机器上原有的 dsh、~/.dsh 互不相干
  - Axis 品牌、只用本机模型：都在 dsh-axis/ 里，不改 dsh 的安装文件。那里的组合包换掉官方
    品牌（每次启动前复制到 DSH_HOME、链进 profile）；lock.patch.yml 排在所有配置层之后，
    模型只剩经本服务调的本机模型，DeepSeek 官方 API、账号、联网搜索、反馈与遥测都关掉
  - 登录：dsh 每次启动生成新令牌，带在它打印的网址里；浏览器用它换一个 30 天有效、dsh
    重启后仍认的 Cookie。令牌只写进仅本用户可读的文件，由菜单栏带着它打开网页，不经 HTTP
    给出：本机其他账户也连得上 :1234，而 dsh 能在这台机器上执行命令
"""

from __future__ import annotations

import filecmp
import http.client
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

PROFILE = "axis"
# 每次启动 dsh 时重写的覆盖层，排在 profile 自己的配置之后
OVERLAY = "axis.patch.yml"
# Axis 的组合包（品牌、MCP 服务器管理）与只用本机模型的锁定补丁，随本服务的代码走
BUNDLE = Path(__file__).resolve().parent / "dsh-axis"
BUNDLE_NAME = "@axis-model/dsh-axis"
LOCK = BUNDLE / "lock.patch.yml"
# dsh 用的是组合包在 DSH_HOME 下的这份副本，不直接读仓库：仓库常放在桌面，macOS 对桌面有
# 隐私保护，dsh 运行时读那里会卡在授权上（锁屏时没人点就一直卡），整个网页界面跟着停
BUNDLE_COPY = "axis-bundle"
# 多久没打印就绪网址算启动失败；RESTART_WINDOW 秒内最多自动重启 RESTART_LIMIT 次
START_TIMEOUT = 120
RESTART_WINDOW, RESTART_LIMIT = 600, 3
WATCH_INTERVAL = 5
# 运行中每次检查都探测一下 dsh 还响不响应：进程在、却连续 STUCK_AFTER 次 PROBE_TIMEOUT 秒内
# 没回话（比如读文件卡在 macOS 的授权弹窗上），就报无响应，网页请求不必一个个等到超时
PROBE_TIMEOUT, STUCK_AFTER = 3, 3
INSTALL_HINT = "网页界面（dsh）没有装好：在仓库目录重新运行 ./install.sh"


def _same_tree(a: Path, b: Path) -> bool:
    """两个目录里的文件（相对路径与内容）是否完全一样。"""
    def files(d: Path) -> list[Path]:
        return sorted(f.relative_to(d) for f in d.rglob("*") if f.is_file()) if d.is_dir() else []
    fa = files(a)
    return fa == files(b) and all(filecmp.cmp(a / f, b / f, shallow=False) for f in fa)


class DshError(RuntimeError):
    """profile 建不起来等，消息直接给用户看。"""


class Dsh:
    """dsh web 子进程。run() 在后台线程里起它并看着：起来要几秒，不该拖住模型接口。

    状态 state：stopped / missing（没装）/ starting / running / stuck（进程在但不响应）/
    failed（error 说明原因）。
    子进程和本服务同属一个进程组，launchd 停服务时一起清掉。
    """

    def __init__(self, runtime: Path, port: int, public_port: int,
                 sessions: Path | None, login_file: Path):
        self.node = runtime / "node" / "bin" / "node"
        self.script = runtime / "pkg" / "lib" / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js"
        self.home = runtime / "home"                # DSH_HOME
        self.port = port                            # dsh 自己监听的端口
        self.public_port = public_port              # 浏览器实际访问的本服务端口
        self.sessions = sessions                    # 对话记录目录，None 时用 DSH_HOME 下的默认位置
        self.login_file = login_file
        self.proc: subprocess.Popen | None = None
        self.state = "stopped"
        self.error = ""
        self._since = 0.0
        self._starts: list[float] = []
        self._misses = 0                            # 连续几次探测没响应
        self._tail: deque[str] = deque(maxlen=20)

    def installed(self) -> bool:
        return self.node.exists() and self.script.exists()

    def status(self) -> dict[str, Any]:
        return {"status": self.state, "error": self.error,
                "url": f"http://127.0.0.1:{self.public_port}/"}

    def _env(self) -> dict[str, str]:
        return dict(os.environ, DSH_HOME=str(self.home), AXIS_API_KEY="local",
                    # lock.patch.yml 里模型地址取这个变量：dsh 经本服务调本机模型
                    AXIS_MODEL_URL=f"http://127.0.0.1:{self.public_port}",
                    # 本机私用：不向 DeepSeek 回传遥测（dsh 默认在用户提交反馈时回传）
                    DSH_TELEMETRY_DISABLED="1",
                    PATH=f"{self.node.parent}{os.pathsep}{os.environ.get('PATH', '')}")

    def _prepare(self) -> list[str]:
        """建好 profile、链上组合包、写好覆盖层，返回启动命令。"""
        self.home.mkdir(parents=True, exist_ok=True)
        prof = self.home / "profiles" / PROFILE
        if not (prof / "package.json").exists():
            # 用 dsh 自带的 web 模板建，模板的文件组成随 dsh 版本走
            r = subprocess.run([str(self.node), str(self.script), "--profile", PROFILE,
                                "--from-default-profile", "web", "--dump-config"],
                               env=self._env(), cwd=str(self.home), stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=START_TIMEOUT)
            if r.returncode or not (prof / "package.json").exists():
                raise DshError(f"新建 dsh profile 失败：{(r.stderr or r.stdout).strip()[-300:]}")
            print(f"[dsh] 新建 profile {PROFILE}", flush=True)
        bundle = self._copy_bundle()
        self._link_bundle(prof, bundle)
        self._drop_copies(prof)
        cmd = [str(self.node), str(self.script), "--profile", PROFILE]
        if self.sessions:
            self.sessions.mkdir(parents=True, exist_ok=True)
            (self.home / OVERLAY).write_text(
                "# Axis Model 每次启动 dsh 时重写，手改会被覆盖\n"
                "- id: session-persistence-jsonl\n  config:\n"
                f"    root: {json.dumps(str(self.sessions), ensure_ascii=False)}\n")
            cmd += ["--patch", str(self.home / OVERLAY)]
        # 锁定补丁放在最后：网页上的设置存在 profile 里，盖不过它
        cmd += ["--patch", str(bundle / LOCK.name)]
        return cmd + [
            "--no-open", "--host", "127.0.0.1", "--port", str(self.port),
            # 浏览器经本服务访问：打印的登录网址指向本服务，来源校验认本服务的端口
            "--public-url", f"http://127.0.0.1:{self.public_port}/",
            "--trusted-host", f"127.0.0.1:{self.public_port}",
            "--trusted-host", f"localhost:{self.public_port}"]

    def _copy_bundle(self) -> Path:
        """组合包复制到 DSH_HOME 下（见 BUNDLE_COPY）。与仓库里的一致就不动，否则整份换掉。"""
        dest = self.home / BUNDLE_COPY
        if not _same_tree(BUNDLE, dest):
            tmp = dest.with_name(dest.name + ".new")
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(BUNDLE, tmp)
            shutil.rmtree(dest, ignore_errors=True)
            tmp.rename(dest)
        return dest

    def _link_bundle(self, prof: Path, bundle: Path):
        """把组合包的副本链进 profile：node_modules 里的符号链接、link: 依赖（之后 dsh 的插件
        页用 pnpm 装别的插件时保留它）、组合包列表。每次启动核对一遍，只补缺的、改不对的：
        已有 profile 也会加上，旧版指向仓库的链接改指副本，用户自己装的插件不动。"""
        link = prof / "node_modules" / BUNDLE_NAME
        if not link.is_symlink() or os.readlink(link) != str(bundle):
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                link.unlink()
            link.symlink_to(bundle, target_is_directory=True)
        path = prof / "package.json"
        manifest = json.loads(path.read_text())
        deps = manifest.setdefault("dependencies", {})
        bundles = manifest.setdefault("dsh", {}).setdefault("profile", {}).setdefault("bundles", [])
        if deps.get(BUNDLE_NAME) != f"link:{bundle}" or BUNDLE_NAME not in bundles:
            deps[BUNDLE_NAME] = f"link:{bundle}"
            if BUNDLE_NAME not in bundles:
                bundles.append(BUNDLE_NAME)
            # 与 dsh 自己写这份文件的格式相同：两格缩进，末尾换行
            path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    def _drop_copies(self, prof: Path):
        """删掉 profile 里另装的 dsh 自带包（cordis、dsh-tools、dsh-scope……）及对它们的依赖声明。
        插件页或智能体用 pnpm 往 profile 里装 MCP 客户端之类时会把它们一起带进来；dsh 先加载
        profile 里的那份，同一模块成了两份实例，会话范围对不上，工具都注册到了全局，从第二个
        会话起新建就报 tool "subagent" is already registered。安装里本来就有，删掉不缺什么；
        安装里没有的包（插件市场装的插件和它们的依赖）不动。"""
        provided = self.script.parent.parent / "node_modules"
        dropped = set()
        copies = prof / "node_modules" / "@deepseek-ai"
        for copy in copies.iterdir() if copies.is_dir() else []:
            if (provided / "@deepseek-ai" / copy.name / "package.json").exists():
                if copy.is_symlink():
                    copy.unlink()
                else:
                    shutil.rmtree(copy)
                dropped.add(f"@deepseek-ai/{copy.name}")
        path = prof / "package.json"
        manifest = json.loads(path.read_text())
        deps = manifest.get("dependencies", {})
        declared = [n for n in deps if n.startswith("@deepseek-ai/") and (provided / n / "package.json").exists()]
        if declared:
            for name in declared:
                del deps[name]
            path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        if dropped or declared:
            print(f"[dsh] profile 里另装了 dsh 自带的包（{'、'.join(sorted(dropped.union(declared)))}），"
                  "会让新建会话失败，已删掉", flush=True)

    def start(self):
        """起子进程，不等就绪：打印出登录网址时 _pump 把状态置为 running。"""
        self.stop()
        if not self.installed():
            self.state, self.error = "missing", INSTALL_HINT
            return
        self.state, self.error, self._since = "starting", "", time.time()
        self._misses = 0
        self._starts.append(self._since)
        try:
            cmd = self._prepare()
            self._tail.clear()
            # 工作目录给家目录：新会话默认在这里，而不是本服务的代码目录
            self.proc = subprocess.Popen(cmd, env=self._env(), cwd=str(Path.home()),
                                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True)
        # ValueError：profile 的 package.json 被手改坏了，读不出来
        except (DshError, OSError, ValueError, subprocess.SubprocessError) as e:
            self.state, self.error = "failed", str(e)
            print(f"[dsh] 启动失败：{e}", flush=True)
            return
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc: subprocess.Popen):
        """dsh 的输出并进本服务的日志。登录网址那一行带着令牌，不进日志。"""
        assert proc.stdout
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("dsh web: "):
                if proc is self.proc:
                    self._login(line.removeprefix("dsh web: ").strip())
                    print(f"[dsh] 网页界面就绪 http://127.0.0.1:{self.public_port}/"
                          f"（登录网址只写在 {self.login_file}）", flush=True)
            elif line:
                self._tail.append(line)
                print(f"[dsh] {line}", flush=True)

    def _login(self, url: str):
        """登录网址写进仅本用户可读的文件，菜单栏从这里取。"""
        try:
            self.login_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.login_file.with_name(self.login_file.name + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(url + "\n")
            os.chmod(tmp, 0o600)        # 上次残留的临时文件可能是别的权限
            tmp.replace(self.login_file)
        except OSError as e:
            print(f"[dsh] 没能写下登录网址：{e}", flush=True)
        self.state, self.error = "running", ""

    def stop(self, timeout: float = 10):
        p, self.proc = self.proc, None
        self.login_file.unlink(missing_ok=True)     # 进程一停，令牌就作废了
        if self.state != "missing":
            self.state = "stopped"
        if p is None or p.poll() is not None:
            return
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

    def _why(self) -> str:
        errors = [line for line in self._tail if "error" in line.lower()]
        return " | ".join(errors or self._tail) or "没有输出"

    def check(self):
        """看门狗的一次检查：进程退出或启动超时就重启，短时间内反复失败就不再重启。"""
        p = self.proc
        if self.state not in ("starting", "running", "stuck") or p is None:
            return
        if p.poll() is None:
            if self.state in ("running", "stuck"):
                self._probe()
                return
            if time.time() - self._since < START_TIMEOUT:
                return
            why = f"{START_TIMEOUT} 秒内没有就绪：{self._why()}"
        else:
            why = f"进程已退出（退出码 {p.returncode}）：{self._why()}"
        now = time.time()
        self._starts = [t for t in self._starts if now - t < RESTART_WINDOW]
        if len(self._starts) >= RESTART_LIMIT:
            self.stop()
            self.state = "failed"
            self.error = (f"网页界面 {RESTART_WINDOW // 60} 分钟内启动了 {RESTART_LIMIT} 次仍然失败，"
                          f"已停止自动重启（模型接口不受影响）。最近一次：{why}")
            print(f"[dsh] {self.error}", flush=True)
            return
        print(f"[dsh] {why}，重启", flush=True)
        self.start()

    def _probe(self):
        """问 dsh 一句（任何 HTTP 响应都算活着，没登录的 401 也算），据此在 running 与 stuck
        之间切换。卡住不重启：卡在授权上时重启了也一样，还会打断正在跑的任务。"""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=PROBE_TIMEOUT)
        try:
            conn.request("HEAD", "/")
            conn.getresponse().read()
            alive = True
        except (OSError, http.client.HTTPException):
            alive = False
        finally:
            conn.close()
        if alive:
            self._misses = 0
            if self.state == "stuck":
                self.state, self.error = "running", ""
                print("[dsh] 网页界面恢复响应", flush=True)
            return
        self._misses += 1
        if self._misses >= STUCK_AFTER and self.state == "running":
            self.state = "stuck"
            self.error = (f"网页界面进程还在，但约 {STUCK_AFTER * (WATCH_INTERVAL + PROBE_TIMEOUT)} 秒"
                          "没有响应。屏幕上如果有 macOS 的授权弹窗（访问桌面、文稿等），点允许后会"
                          "自动恢复；否则在菜单栏重启服务")
            print(f"[dsh] {self.error}", flush=True)

    def run(self):
        """后台线程入口：起 dsh 并一直看着它。"""
        self.start()
        while True:
            time.sleep(WATCH_INTERVAL)
            try:
                self.check()
            except Exception as e:  # noqa: BLE001  看门狗线程自己不能因意外退出
                print(f"[dsh] 检查出错：{e}", flush=True)
