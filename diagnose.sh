#!/usr/bin/env bash
# axis-model 排查脚本：把定位「服务起不来」需要的信息一次性打全。
# 用法： bash diagnose.sh          （输出贴回来即可）
#        bash diagnose.sh > d.txt  （存成文件）

PORT="${AXIS_PORT:-1234}"
LABEL="com.local.mlxserver"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/.axis_log/server.log"
# 旧版的位置：没重跑过 install.sh 的机器还写在这里
[[ -f "$LOG" ]] || LOG="$HOME/Library/Logs/AxisModel/server.log"
[[ -f "$LOG" ]] || LOG="$HOME/Library/Logs/QwenToggle/mlxserver.log"
DSH_DIR="$HOME/Library/Application Support/AxisModel/dsh"

hr() { printf '\n──────── %s ────────\n' "$1"; }
# 取 JSON 里的一个字段，取不到为空（plutil 系统自带）
jget() { printf '%s' "$1" | plutil -extract "$2" raw -o - - 2>/dev/null; }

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
  SV=$(/opt/homebrew/bin/splash --version 2>&1 | tail -1)
  echo "  splash: $SV  ($S)"
  V=$(echo "$SV" | grep -oE '[0-9]+(\.[0-9]+)+' | head -1)
  [[ "$(printf '%s\n1.7.7\n' "${V:-0}" | sort -V | head -1)" == "1.7.7" ]] \
    || echo "  ❌ 低于本项目要求的 1.7.7 → brew upgrade incoai/tap/splash"
else
  echo "  splash: ❌ 未安装 → brew install incoai/tap/splash（需 M3+、macOS 26.4+）"
fi

STRATA_BIN=$(command -v strata 2>/dev/null || true)
[[ -n "$STRATA_BIN" ]] || { [[ -x "$HOME/.local/bin/strata" ]] && STRATA_BIN="$HOME/.local/bin/strata"; }
if [[ -n "$STRATA_BIN" ]]; then
  STV=$("$STRATA_BIN" --version 2>&1 | tail -1)
  echo "  strata（可选第二引擎）: $STV  ($STRATA_BIN)"
  ST_ENG_DIR="${STRATA_COMPONENTS_DIR:-$HOME/.local/share/strata/components}/engine"
  ST_METAL=$(ls -d "$ST_ENG_DIR"/*-metal 2>/dev/null | sort -V | tail -1 || true)
  if [[ -n "$ST_METAL" && -x "$ST_METAL/strata" ]]; then
    echo "  strata Mac Metal 引擎: $(basename "$ST_METAL")  ($ST_METAL)"
  else
    echo "  strata Mac Metal 引擎: 未安装（可选：若需用 Strata 推理可先运行一次 strata 初始化 Metal 引擎）"
  fi
else
  echo "  strata（可选第二引擎）: 未安装（可选：支持 Gyro、SSD 专家流式大模型与 M1/M2）"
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
pgrep -fl "server\.server|serve\.server" | sed 's/^/  /' || echo "  ❌ 没有推理引擎子进程（splash/strata，没加载模型时正常）"
lsof -nP -iTCP:$PORT -sTCP:LISTEN 2>/dev/null | sed 's/^/  /' || echo "  ❌ 没有进程监听 $PORT"

hr "5. 健康检查"
H=$(curl -s --max-time 5 "http://127.0.0.1:$PORT/health" 2>&1)
if [[ -n "$H" ]]; then
  echo "  $H"
  case "$(jget "$H" status)" in
    standby) echo "  → 服务活着但没加载模型（待命），原因看 error；没有模型就在「模型库」下载一个。" ;;
    loading) echo "  → 正在加载模型（27B 首次约 90 秒，之后约 15 秒）。" ;;
  esac
else
  echo "  ❌ 连不上 http://127.0.0.1:$PORT"
fi

# 推理子进程（splash / strata）监听在对外端口 +1，只接本机
ENGINE_PORT=$((PORT + 1))
ACTIVE_ENGINE=$(jget "$H" engine)
echo "  --- 推理引擎(${ACTIVE_ENGINE:-splash}) :$ENGINE_PORT ---"
echo "  /ready: HTTP $(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$ENGINE_PORT/ready")（200=就绪，503=没就绪或内存告急，000=没在监听；Strata 看 /health）"
ST=$(curl -s --max-time 5 "http://127.0.0.1:$ENGINE_PORT/status" 2>/dev/null)
if [[ -n "$ST" ]]; then
  echo "  ready: $(jget "$ST" ready)   thermal_state: $(jget "$ST" thermal_state)（serious/critical 会降频变慢）"
  # recovering=引擎在重启，stopped=splash 多次失败后不再重启，error 是原因
  echo "  transport: $(printf '%s' "$ST" | plutil -extract transport json -o - - 2>/dev/null)"
else
  echo "  /status 无应答"
fi

# 当前模型能否被 splash 加载。GGUF 的检查要先从文件头推出配置，这里跳过
MP=$(jget "$H" model_path)
if [[ -z "$MP" ]]; then
  echo "  当前模型: /health 里没有 model_path，跳过 model-check"
elif [[ "$MP" == *.gguf ]] || ls "$MP"/*.gguf >/dev/null 2>&1; then
  echo "  当前模型: ${MP}（GGUF，跳过 model-check）"
elif [[ -x "$S/engine/splash" ]]; then
  echo "  当前模型: $MP"
  echo "  model-check: $("$S/engine/splash" model-check mlx-affine none "$MP/config.json" 2>&1)"
  grep -qE '"model_type"[[:space:]]*:[[:space:]]*"[^"]*_mtp"' "$MP/config.json" 2>/dev/null \
    && echo "  ❌ 这是 MTP 头：能过 model-check，但不能单独加载"
fi

hr "6. 网页界面 dsh"
if [[ -x "$DSH_DIR/node/bin/node" ]]; then
  echo "  Node: $("$DSH_DIR/node/bin/node" -v 2>&1)   dsh: $("$DSH_DIR/node/bin/node" \
    "$DSH_DIR/pkg/lib/node_modules/@deepseek-ai/dsh/lib/bin.js" --version 2>&1 | tail -1)"
else
  echo "  ❌ 没装：$DSH_DIR 下没有 Node → 在仓库目录运行 ./install.sh"
fi
echo "  状态（/health 的 web）: $(printf '%s' "$H" | plutil -extract web json -o - - 2>/dev/null || echo '服务没有报告')"
lsof -nP -iTCP:$((PORT + 2)) -sTCP:LISTEN 2>/dev/null | sed 's/^/  /' || echo "  没有进程监听 $((PORT + 2))"
# 只看登录网址文件在不在、权限对不对，内容是登录令牌，不打出来
ls -l "$HOME/Library/Application Support/AxisModel/dsh-login-$PORT.url" 2>/dev/null | sed 's/^/  /' \
  || echo "  没有登录网址文件（网页界面没在运行）"

hr "7. plist 里的路径是否真的存在"
if [[ -f "$PLIST" ]]; then
  $PY - "$PLIST" <<'PYEOF' 2>/dev/null || echo "  (解析失败)"
import plistlib, sys, os
d = plistlib.load(open(sys.argv[1], 'rb'))
a = d.get('ProgramArguments', [])
print(f"  解释器: {a[0] if a else '?'}  →  {'✓ 存在' if a and os.path.exists(a[0]) else '❌ 不存在'}")
for k in ('--model', '--model-root', '--cache-dir', '--context-dir', '--dsh', '--dsh-sessions'):
    if k in a:
        v = a[a.index(k) + 1]
        print(f"  {k}: {v}  →  {'✓ 存在' if os.path.exists(v) else '❌ 不存在'}")
if '--engine' in a:
    print(f"  --engine: {a[a.index('--engine') + 1]}")
w = d.get('WorkingDirectory', '')
print(f"  WorkingDirectory: {w}  →  {'✓ 存在' if os.path.isdir(w) else '❌ 不存在'}")
sp = os.path.join(w, 'server.py')
print(f"  server.py: {'✓ 存在' if os.path.isfile(sp) else '❌ 不存在'}")
print(f"  环境变量: {d.get('EnvironmentVariables', {})}")
PYEOF
fi

hr "8. 模型目录"
for R in "$HOME/Desktop/model" "$AXIS_MODEL_ROOT"; do
  [[ -d "$R" ]] || continue
  echo "  $R:"
  find "$R" -maxdepth 2 -name config.json -not -path '*/.*' 2>/dev/null | while read -r c; do
    d=$(dirname "$c")
    inc=""; ls "$d"/*.aria2 >/dev/null 2>&1 && inc="  ⚠️ 有 .aria2 残留=下载未完成"
    echo "    $(basename "$d")  $(du -sh "$d" 2>/dev/null | cut -f1)$inc"
  done
  # GGUF 模型没有 config.json：按目录里排除 mmproj/LoRA/imatrix/mtp 后的 .gguf 找
  find "$R" -mindepth 2 -maxdepth 2 -name '*.gguf' -not -iname '*mmproj*' -not -iname '*-lora.gguf' -not -iname '*.lora.gguf' -not -iname 'imatrix*' -not -iname '*-imatrix.gguf' -not -iname '*.imatrix.gguf' -not -iname 'mtp-*' -not -path '*/.*' 2>/dev/null \
    | while read -r g; do dirname "$g"; done | sort -u | while read -r d; do
    inc=""; ls "$d"/*.aria2 >/dev/null 2>&1 && inc="  ⚠️ 有 .aria2 残留=下载未完成"
    echo "    $(basename "$d")  $(du -sh "$d" 2>/dev/null | cut -f1)  GGUF$inc"
  done
  find "$R" -mindepth 2 -maxdepth 2 -name 'strata-*.json' -not -path '*/.*' 2>/dev/null \
    | while read -r sc; do dirname "$sc"; done | sort -u | while read -r d; do
    echo "    $(basename "$d")  $(du -sh "$d" 2>/dev/null | cut -f1)  Strata"
  done
  find "$R" -maxdepth 2 \( -name config.json -o -name '*.gguf' -o -name 'strata-*.json' \) -not -path '*/.*' 2>/dev/null | grep -q . \
    || echo "    (没有完整模型)"
done

hr "9. 服务日志（最后 60 行）"
if [[ -f "$LOG" ]]; then
  echo "  文件: $LOG"
  tail -60 "$LOG" | sed 's/^/  /'
else
  echo "  ❌ 日志文件不存在，服务从未成功启动过"
  ls -la "$HOME/.axis_log" "$HOME/Library/Logs/AxisModel" "$HOME/Library/Logs/QwenToggle" 2>/dev/null | sed 's/^/  /'
fi

hr "10. 崩溃报告"
ls -t "$HOME/Library/Logs/DiagnosticReports/"*.ips 2>/dev/null | head -5 | while read -r f; do
  echo "  $(basename "$f")"
done || echo "  无"

hr "11. 网络（下载相关）"
echo "  HF_ENDPOINT: ${HF_ENDPOINT:-未设置}"
echo "  hf-mirror 可达性: $(curl -s -o /dev/null -w '%{http_code} / %{time_total}s' --max-time 10 https://hf-mirror.com 2>&1)"
echo "  系统代理:"
scutil --proxy 2>/dev/null | grep -E "HTTPEnable|HTTPProxy|HTTPPort" | sed 's/^/    /'

hr "完"
echo "把以上全部内容贴回来即可。"
