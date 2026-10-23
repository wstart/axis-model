#!/usr/bin/env bash
# axis-model 排查脚本：把定位「服务起不来」需要的信息一次性打全。
# 用法： bash diagnose.sh          （输出贴回来即可）
#        bash diagnose.sh > d.txt  （存成文件）

PORT="${AXIS_PORT:-1234}"
LABEL="com.local.mlxserver"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/AxisModel/server.log"
[[ -f "$LOG" ]] || LOG="$HOME/Library/Logs/QwenToggle/mlxserver.log"

hr() { printf '\n──────── %s ────────\n' "$1"; }

echo "axis-model 诊断  $(date '+%F %T')"

hr "1. 系统"
sw_vers | sed 's/^/  /'
echo "  芯片: $(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
echo "  内存: $(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 )) GB"
echo "  GPU 显存上限: $(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo '未设置(默认)') MB"

hr "2. 依赖"
for c in python3 aria2c swift git brew; do
  p=$(command -v $c 2>/dev/null)
  echo "  ${c}: ${p:-❌ 未安装}"
done
PY=$(command -v python3)
if [[ -n "$PY" ]]; then
  echo "  python 版本: $($PY -V 2>&1)"
fi

S=/opt/homebrew/opt/splash/libexec
if [[ -x "$S/engine/splash" ]]; then
  echo "  splash: $(/opt/homebrew/bin/splash --version 2>&1 | tail -1)  ($S)"
else
  echo "  splash: ❌ 未安装 → brew install incoai/tap/splash（需 M3+、macOS 26.4+）"
fi

hr "3. LaunchAgent"
if [[ -f "$PLIST" ]]; then
  echo "  plist: $PLIST"
  echo "  --- 内容 ---"
  sed 's/^/  /' "$PLIST"
else
  echo "  ❌ 不存在：$PLIST   → 说明 install.sh 没跑完"
fi
echo "  --- launchctl ---"
launchctl list 2>/dev/null | grep -i mlxserver | sed 's/^/  /' || echo "  ❌ 服务未注册"
echo "  提示：第二列是上次退出码，非 0 表示崩溃过"

hr "4. 进程与端口"
pgrep -fl "server.py" | sed 's/^/  /' || echo "  ❌ 没有 server.py 进程"
pgrep -fl "server.server" | sed 's/^/  /' || echo "  ❌ 没有 splash 子进程（没加载模型时正常）"
lsof -nP -iTCP:$PORT -sTCP:LISTEN 2>/dev/null | sed 's/^/  /' || echo "  ❌ 没有进程监听 $PORT"

hr "5. 健康检查"
H=$(curl -s --max-time 5 "http://127.0.0.1:$PORT/health" 2>&1)
if [[ -n "$H" ]]; then
  echo "  $H"
  [[ "$H" == *standby* ]] && echo "  → 服务活着但没加载模型（待命）。在「模型库」下载一个即可。"
else
  echo "  ❌ 连不上 http://127.0.0.1:$PORT"
fi

hr "6. plist 里的路径是否真的存在"
if [[ -f "$PLIST" ]]; then
  $PY - "$PLIST" <<'PYEOF' 2>/dev/null || echo "  (解析失败)"
import plistlib, sys, os
d = plistlib.load(open(sys.argv[1], 'rb'))
a = d.get('ProgramArguments', [])
print(f"  解释器: {a[0] if a else '?'}  →  {'✓ 存在' if a and os.path.exists(a[0]) else '❌ 不存在'}")
for k in ('--model', '--model-root', '--cache-dir', '--context-dir'):
    if k in a:
        v = a[a.index(k) + 1]
        print(f"  {k}: {v}  →  {'✓ 存在' if os.path.exists(v) else '❌ 不存在'}")
w = d.get('WorkingDirectory', '')
print(f"  WorkingDirectory: {w}  →  {'✓ 存在' if os.path.isdir(w) else '❌ 不存在'}")
sp = os.path.join(w, 'server.py')
print(f"  server.py: {'✓ 存在' if os.path.isfile(sp) else '❌ 不存在'}")
print(f"  环境变量: {d.get('EnvironmentVariables', {})}")
PYEOF
fi

hr "7. 模型目录"
for R in "$HOME/Desktop/model" "$AXIS_MODEL_ROOT"; do
  [[ -d "$R" ]] || continue
  echo "  $R:"
  find "$R" -maxdepth 2 -name config.json -not -path '*/.*' 2>/dev/null | while read -r c; do
    d=$(dirname "$c")
    inc=""; ls "$d"/*.aria2 >/dev/null 2>&1 && inc="  ⚠️ 有 .aria2 残留=下载未完成"
    echo "    $(basename "$d")  $(du -sh "$d" 2>/dev/null | cut -f1)$inc"
  done
  find "$R" -maxdepth 2 -name config.json -not -path '*/.*' 2>/dev/null | grep -q . \
    || echo "    (没有完整模型)"
done

hr "8. 服务日志（最后 60 行）"
if [[ -f "$LOG" ]]; then
  echo "  文件: $LOG"
  tail -60 "$LOG" | sed 's/^/  /'
else
  echo "  ❌ 日志文件不存在，服务从未成功启动过"
  ls -la "$HOME/Library/Logs/AxisModel" "$HOME/Library/Logs/QwenToggle" 2>/dev/null | sed 's/^/  /'
fi

hr "9. 崩溃报告"
ls -t "$HOME/Library/Logs/DiagnosticReports/"*.ips 2>/dev/null | head -5 | while read -r f; do
  echo "  $(basename "$f")"
done || echo "  无"

hr "10. 网络（下载相关）"
echo "  HF_ENDPOINT: ${HF_ENDPOINT:-未设置}"
echo "  hf-mirror 可达性: $(curl -s -o /dev/null -w '%{http_code} / %{time_total}s' --max-time 10 https://hf-mirror.com 2>&1)"
echo "  系统代理:"
scutil --proxy 2>/dev/null | grep -E "HTTPEnable|HTTPProxy|HTTPPort" | sed 's/^/    /'

hr "完"
echo "把以上全部内容贴回来即可。"
