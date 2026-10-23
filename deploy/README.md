# 推理服务守护进程

服务以 LaunchAgent 常驻（推理在 splash 子进程里，随服务启停），
开机自启、崩溃自动拉起。`./install.sh` 会自动生成并加载它，下面是手动做法。

## 安装

先把 `com.local.mlxserver.plist` 里的 `YOUR_USERNAME`、解释器路径、
模型路径改成自己的，再：

```bash
cp deploy/com.local.mlxserver.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.local.mlxserver.plist
```

## 常用命令

```bash
launchctl list | grep mlxserver     # PID 和上次退出码
launchctl unload ~/Library/LaunchAgents/com.local.mlxserver.plist   # 停
launchctl load   ~/Library/LaunchAgents/com.local.mlxserver.plist   # 起
tail -f ~/Library/Logs/AxisModel/server.log                     # 日志
curl -s http://127.0.0.1:1234/health                            # 状态
```

停之前先 unload，直接 kill 会被 KeepAlive 立刻拉起来。

服务起来后先监听端口、再在后台加载模型：`/health` 先回 `loading`，
加载完回 `ok`；没有模型或加载失败时回 `standby`，`error` 里是原因。

## 注意

解释器必须写真实路径（`~/.pyenv/versions/3.12.10/bin/python3`），
不能用 `~/.pyenv/shims/python3` —— shim 是 shell 脚本，
launchd 环境下拿不到工作目录会报
`pyenv: cannot change working directory` 直接失败。

## 客户端

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:1234
export ANTHROPIC_AUTH_TOKEN=dummy
export ANTHROPIC_MODEL=axis_model
claude
```

模型名固定为 `axis_model`，换模型不用改客户端配置。

首次请求要预填整段系统提示（3 万 token：35B MoE 约 20 秒，27B 约 100 秒，
实测），之后同一目录每次不到 1 秒。前缀缓存由 splash 落盘到 `--cache-dir`，
服务重启后直接接上。
