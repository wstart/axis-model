#!/usr/bin/env bash
# Axis Model 一键安装：检查环境 → 装依赖 → 编译应用 → 配置服务 → 启动
set -euo pipefail

BOLD='\033[1m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; DIM='\033[2m'; NC='\033[0m'
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ROOT="${AXIS_MODEL_ROOT:-$HOME/Desktop/model}"
PLIST_LABEL="com.local.mlxserver"
PLIST_PATH="$HOME/Library/LaunchAgents/$PLIST_LABEL.plist"
PORT="${AXIS_PORT:-1234}"
APP_NAME="Axis Model"
APP_ID="local.axismodel"
APP_DEST="${AXIS_APP_DEST:-/Applications}"

say()  { printf "${BOLD}▸ %s${NC}\n" "$1"; }
ok()   { printf "  ${GREEN}✓${NC} %s\n" "$1"; }
warn() { printf "  ${YELLOW}!${NC} %s\n" "$1"; }
die()  { printf "  ${RED}✗ %s${NC}\n" "$1"; exit 1; }
dim()  { printf "  ${DIM}%s${NC}\n" "$1"; }

# ---------- 1. 环境检查 ----------
say "检查运行环境"

[[ "$(uname -s)" == "Darwin" ]] || die "只支持 macOS"
[[ "$(uname -m)" == "arm64" ]]  || die "需要 Apple Silicon（MLX 不支持 Intel Mac）"
ok "macOS $(sw_vers -productVersion) on $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo Apple Silicon)"

MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if (( MEM_GB < 32 )); then
    warn "内存 ${MEM_GB} GB —— 只够跑 4bit 小模型（<20GB）"
elif (( MEM_GB < 64 )); then
    ok "内存 ${MEM_GB} GB —— 建议 4bit 量化（约 20GB）"
else
    ok "内存 ${MEM_GB} GB —— 可跑 8bit（约 37GB），质量更好"
fi

# Python：必须是真实解释器路径，pyenv shim 在 launchd 下会失败。
# 优先选已经装了 mlx-lm 的解释器（已有服务在用的那个排最前）：机器上常常同时有
# Homebrew 与 pyenv 的多个 Python，按版本号挑最新的会挑到一个没装 mlx-lm、
# 且受 PEP 668 保护装不进去的，而旁边就有一个能用的。
PREV_PY=""
[[ -f "$PLIST_PATH" ]] && PREV_PY="$(grep -oE '<string>[^<]*python[^<]*</string>' "$PLIST_PATH" 2>/dev/null \
                                      | head -1 | sed 's/<[^>]*>//g' || true)"
CANDS=()
for cand in "$PREV_PY" "$(command -v python3.13 || true)" "$(command -v python3.12 || true)" "$(command -v python3 || true)"; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    real="$("$cand" -c 'import sys; print(sys.executable)' 2>/dev/null || true)"
    [[ -n "$real" ]] || continue
    ver="$("$real" -c 'import sys; print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo 0)"
    [[ "$(printf '%s\n3.10\n' "$ver" | sort -V | head -1)" == "3.10" ]] && CANDS+=("$real")
done
PY=""
for c in ${CANDS[@]+"${CANDS[@]}"}; do
    if "$c" -c "import mlx_lm" 2>/dev/null; then PY="$c"; break; fi
done
[[ -n "$PY" || ${#CANDS[@]} -eq 0 ]] || PY="${CANDS[0]}"
[[ -n "$PY" ]] || die "需要 Python 3.10+，请先安装（brew install python@3.12）"
ok "Python $("$PY" -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])') → $PY"

command -v swift >/dev/null || die "需要 Xcode 命令行工具：xcode-select --install"
SWIFT_VER="$(swift --version 2>&1 | head -1 | grep -oE 'version [0-9.]+' | cut -d' ' -f2)"
# Package.swift 声明 tools-version 5.9，低于此版本会直接拒绝解析
if [[ "$(printf '%s\n5.9\n' "$SWIFT_VER" | sort -V | head -1)" != "5.9" ]]; then
    die "Swift $SWIFT_VER 过低，需要 5.9+（升级 Xcode 或命令行工具）"
fi
ok "Swift $SWIFT_VER"

DISK_GB=$(df -g "$HOME" | tail -1 | awk '{print $4}')
if (( DISK_GB < 45 )); then
    warn "磁盘剩余 ${DISK_GB} GB —— 一个 8bit 模型约需 37 GB"
else
    ok "磁盘剩余 ${DISK_GB} GB"
fi

# ---------- 2. 依赖 ----------
say "安装依赖"

if "$PY" -c "import mlx_lm" 2>/dev/null; then
    ok "mlx-lm $("$PY" -c 'import mlx_lm;print(mlx_lm.__version__)')"
else
    dim "安装 mlx-lm（首次约 1-2 分钟）…"
    "$PY" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
    # Homebrew 的 Python 受 PEP 668 保护，直接装会被拒；退回装到用户目录
    "$PY" -m pip install -q mlx-lm 2>/dev/null \
        || "$PY" -m pip install -q --user --break-system-packages mlx-lm \
        || die "mlx-lm 安装失败"
    ok "mlx-lm 已安装"
fi

if command -v aria2c >/dev/null; then
    ok "aria2c（多线程下载）"
else
    if command -v brew >/dev/null; then
        dim "安装 aria2…"
        brew install -q aria2 >/dev/null 2>&1 && ok "aria2c 已安装" || warn "aria2 安装失败，下载会退回单线程"
    else
        warn "未装 aria2，模型下载会慢；建议 brew install aria2"
    fi
fi

mkdir -p "$MODEL_ROOT"

# ---------- 3. 选模型 ----------
say "准备模型"

find_models() {
    find "$MODEL_ROOT" -maxdepth 2 -name config.json -not -path "*/.*" 2>/dev/null \
        | while read -r c; do
            d="$(dirname "$c")"
            ls "$d"/*.safetensors >/dev/null 2>&1 || continue
            ls "$d"/*.aria2 >/dev/null 2>&1 && continue
            echo "$d"
        done
}

MODEL_PATH=""
# 不用 mapfile：macOS 自带的 bash 3.2 没有它，会静默得到空数组，
# 明明有九个模型也提示「未发现本地模型」去下载
FOUND=()
while IFS= read -r line; do [[ -n "$line" ]] && FOUND+=("$line"); done < <(find_models)
if (( ${#FOUND[@]} > 0 )); then
    ok "发现 ${#FOUND[@]} 个本地模型"
    for m in "${FOUND[@]}"; do
        dim "$(basename "$m")  ($(du -sh "$m" 2>/dev/null | cut -f1))"
    done
    MODEL_PATH="${FOUND[0]}"
    # 已有服务在跑的话沿用它正在用的模型，重装/迁移不该悄悄换模型
    if [[ -f "$PLIST_PATH" ]]; then
        PREV="$(grep -A1 -- '--model</string>' "$PLIST_PATH" 2>/dev/null \
                | grep -oE '<string>[^<]+</string>' | tail -1 | sed 's/<[^>]*>//g' || true)"
        [[ -n "$PREV" && -f "$PREV/config.json" ]] && MODEL_PATH="$PREV"
    fi
    ok "默认使用：$(basename "$MODEL_PATH")（可在菜单栏切换）"
else
    # 该仓库把 2/4/6/8-bit 放在各自子目录里（整仓 94.7 GB），只取需要的那份
    REPO="orcarouter/Qwen3.8-27B-Uncensored-MLX"
    if (( MEM_GB >= 64 )); then
        SUBDIR="8-bit"; SIZE="29.5 GB"
    else
        SUBDIR="4-bit"; SIZE="16.1 GB"
    fi
    SUGGEST="$REPO/$SUBDIR"
    LOCAL_NAME="$(basename "$REPO")-$SUBDIR"
    warn "未发现本地模型"
    echo
    printf "  按内存推荐：${BOLD}%s${NC}（%s）\n" "$SUGGEST" "$SIZE"
    printf "  现在下载？[Y/n] "
    read -r ans </dev/tty || ans="n"
    if [[ ! "$ans" =~ ^[Nn] ]]; then
        dim "下载中，走 hf-mirror 镜像…"
        # 用内置的 hfgrab 而非 hfd.sh：后者不支持只下子目录，
        # 整仓拉下来是实际所需的三倍多；hfgrab 还有卡死检测和断点续传。
        HF_ENDPOINT=https://hf-mirror.com "$PY" "$REPO_DIR/mlx_server/hfgrab.py" \
            "$REPO" --subdir "$SUBDIR" -o "$MODEL_ROOT" -x 8 -j 5 \
            || die "下载失败，可稍后在应用的「模型库」里重试"
        MODEL_PATH="$MODEL_ROOT/$LOCAL_NAME"
        ok "模型已就位"
    else
        dim "跳过。启动后可在菜单栏「模型库」搜索下载"
        MODEL_PATH="$MODEL_ROOT/PLACEHOLDER"
    fi
fi

# ---------- 4. 编译并安装应用 ----------
say "编译并安装菜单栏应用"
# 旧实例在跑的话先退出：覆盖 .app 后旧进程还挂着旧界面，看起来像没更新
pkill -f "$APP_NAME.app/Contents/MacOS" 2>/dev/null || true
pkill -f "QwenToggle.app/Contents/MacOS" 2>/dev/null || true
cd "$REPO_DIR/QwenToggle"
./build.sh "$APP_DEST" >/dev/null 2>&1 || die "编译失败，试试单独运行 QwenToggle/build.sh 看报错"
ok "$APP_DEST/$APP_NAME.app 已安装（首次启动会自动加入登录项）"
cd "$REPO_DIR"
# 应用装在 /Applications 后不知道仓库在哪，服务代码位置、模型目录、
# 解释器路径都写进 defaults，供无 launchd 时的兜底启动和目录选择器用
defaults write "$APP_ID" serverDir -string "$REPO_DIR/mlx_server"
defaults write "$APP_ID" modelRoot -string "$MODEL_ROOT"
defaults write "$APP_ID" python -string "$PY"
defaults write "$APP_ID" port -int "$PORT"

# ---------- 5. 配置服务 ----------
say "配置推理服务"

mkdir -p "$HOME/Library/LaunchAgents" \
         "$HOME/Library/Logs/AxisModel/contexts" \
         "$HOME/Library/Caches/AxisModel/prompt-cache"

launchctl unload "$PLIST_PATH" 2>/dev/null || true

cat > "$PLIST_PATH" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$PLIST_LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <!-- 必须是真实解释器路径：pyenv shim 是 shell 脚本，
             launchd 环境下取不到工作目录会直接失败 -->
        <string>$PY</string>
        <string>server.py</string>
        <string>--model</string><string>$MODEL_PATH</string>
        <string>--model-id</string><string>local</string>
        <string>--port</string><string>$PORT</string>
        <string>--context-dir</string><string>$HOME/Library/Logs/AxisModel/contexts</string>
        <string>--cache-dir</string><string>$HOME/Library/Caches/AxisModel/prompt-cache</string>
        <string>--model-root</string><string>$MODEL_ROOT</string>
    </array>
    <key>WorkingDirectory</key><string>$REPO_DIR/mlx_server</string>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ThrottleInterval</key><integer>15</integer>
    <!-- 退出时要把缓存写盘，16 槽满载约 34 GB，给足时间 -->
    <key>ExitTimeOut</key><integer>300</integer>
    <key>StandardOutPath</key><string>$HOME/Library/Logs/AxisModel/server.log</string>
    <key>StandardErrorPath</key><string>$HOME/Library/Logs/AxisModel/server.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>PYTHONUNBUFFERED</key><string>1</string>
    </dict>
    <key>ProcessType</key><string>Interactive</string>
    <key>Nice</key><integer>-5</integer>
</dict>
</plist>
PLIST
ok "LaunchAgent 已写入（开机自启、崩溃自愈）"

# ---------- 6. 启动 ----------
say "启动"

# 无论有没有模型都要把服务拉起来：下载模型的接口本身就跑在这个服务里，
# 服务不起，用户就没法在应用里下载第一个模型（先有鸡还是先有蛋）。
# 服务端已支持待命模式：无模型时管理接口照常，推理接口回 503。
launchctl load "$PLIST_PATH"
if [[ "$MODEL_PATH" == *PLACEHOLDER* ]]; then
    dim "以待命模式启动（还没有模型）…"
else
    dim "加载模型中…"
fi
for i in $(seq 1 60); do
    HEALTH=$(curl -s --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
    if [[ -n "$HEALTH" ]]; then
        if [[ "$HEALTH" == *standby* ]]; then
            ok "服务已就绪（待命中）→ http://127.0.0.1:$PORT"
            warn "还没有模型，在菜单栏「模型库」下载一个即可开始用"
        else
            ok "推理服务就绪 → http://127.0.0.1:$PORT"
        fi
        break
    fi
    sleep 2
    (( i == 60 )) && warn "启动超时，看日志：tail -f ~/Library/Logs/AxisModel/server.log"
done

open "$APP_DEST/$APP_NAME.app" 2>/dev/null && ok "菜单栏应用已启动"

# ---------- 完成 ----------
cat <<DONE

$(printf "${GREEN}${BOLD}安装完成${NC}")

  在 Claude Code 里使用：

    export ANTHROPIC_BASE_URL=http://127.0.0.1:$PORT
    export ANTHROPIC_AUTH_TOKEN=dummy
    export ANTHROPIC_MODEL=axis_model
    claude

  模型名固定为 axis_model，之后在菜单栏换任何模型都不用改这三行。

  $(printf "${DIM}菜单栏图标：绿=运行中 · 橙=启动中 · 黄=待命(无模型) · 灰=已停止${NC}")
  $(printf "${DIM}点开可切模型、看速度与缓存、粘贴链接下载新模型；启停时会有系统通知${NC}")
  $(printf "${DIM}日志：tail -f ~/Library/Logs/AxisModel/server.log${NC}")
  $(printf "${DIM}卸载：./uninstall.sh${NC}")

  首次请求需要建立缓存（约 3 分钟），之后每次 1-3 秒。

DONE
