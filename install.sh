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
# 日志与记录（服务日志、请求上下文、dsh 对话记录）都放这里
LOG_DIR="$HOME/.axis_log"
# 网页界面 dsh 的私有安装（install-dsh.sh 装的 Node 与 dsh，以及 dsh 自己的配置）
DSH_DIR="$HOME/Library/Application Support/AxisModel/dsh"

say()  { printf "${BOLD}▸ %s${NC}\n" "$1"; }
ok()   { printf "  ${GREEN}✓${NC} %s\n" "$1"; }
warn() { printf "  ${YELLOW}!${NC} %s\n" "$1"; }
die()  { printf "  ${RED}✗ %s${NC}\n" "$1"; exit 1; }
dim()  { printf "  ${DIM}%s${NC}\n" "$1"; }
# 取 JSON 里的一个字段（嵌套写 a.b），取不到为空。plutil 是系统自带的，不依赖 Python
jget() { printf '%s' "$1" | plutil -extract "$2" raw -o - - 2>/dev/null || true; }

# ---------- 1. 环境检查 ----------
say "检查运行环境"

[[ "$(uname -s)" == "Darwin" ]] || die "只支持 macOS"
[[ "$(uname -m)" == "arm64" ]]  || die "需要 Apple Silicon（splash 不支持 Intel Mac）"
# splash 的 Metal 内核要 M3 起的 GPU 特性，以及 macOS 26.4 起的 Metal 4
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo Apple Silicon)"
if [[ "$CHIP" =~ Apple\ M[12]([^0-9]|$) ]]; then
    die "$CHIP 不受支持：推理引擎 splash 需要 M3 及以上芯片"
fi
OS_VER="$(sw_vers -productVersion)"
if [[ "$(printf '%s\n26.4\n' "$OS_VER" | sort -V | head -1)" != "26.4" ]]; then
    die "macOS $OS_VER 过低：推理引擎 splash 需要 macOS 26.4+"
fi
ok "macOS $OS_VER on $CHIP"

MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if (( MEM_GB < 32 )); then
    warn "内存 ${MEM_GB} GB —— 只够跑 4bit 小模型（<20GB）"
elif (( MEM_GB < 64 )); then
    ok "内存 ${MEM_GB} GB —— 建议 4bit 量化（约 20GB）"
else
    ok "内存 ${MEM_GB} GB —— 可跑 8bit（约 37GB），质量更好"
fi

# Python：必须是真实解释器路径，pyenv shim 在 launchd 下会失败。
# 服务本身只用标准库（推理在 splash 自带的 Python 里），已有服务在用的那个排最前。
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
PY="${CANDS[0]:-}"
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

# 推理引擎 splash（github.com/incoai/splash）：自带 Python 与 Metal 内核，约 75 MB
SPLASH_MIN="1.7.7"
SPLASH_ENGINE="/opt/homebrew/opt/splash/libexec/engine/splash"
splash_ver() {
    [[ -x "$SPLASH_ENGINE" ]] || return 0
    /opt/homebrew/bin/splash --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | head -1 || true
}
SPLASH_VER="$(splash_ver)"
if [[ -z "$SPLASH_VER" ]]; then
    command -v brew >/dev/null || die "需要 Homebrew 安装推理引擎 splash：https://brew.sh"
    dim "安装推理引擎 splash…"
    brew install -q incoai/tap/splash || die "splash 安装失败，试试单独运行 brew install incoai/tap/splash 看报错"
elif [[ "$(printf '%s\n%s\n' "$SPLASH_VER" "$SPLASH_MIN" | sort -V | head -1)" != "$SPLASH_MIN" ]]; then
    command -v brew >/dev/null || die "splash ${SPLASH_VER} 低于要求的 ${SPLASH_MIN}，请升级：brew upgrade incoai/tap/splash"
    dim "splash ${SPLASH_VER} 低于要求的 ${SPLASH_MIN}，升级中…"
    brew upgrade -q incoai/tap/splash || die "splash 升级失败，试试单独运行 brew upgrade incoai/tap/splash 看报错"
fi
SPLASH_VER="$(splash_ver)"
if [[ -z "$SPLASH_VER" ]] || [[ "$(printf '%s\n%s\n' "$SPLASH_VER" "$SPLASH_MIN" | sort -V | head -1)" != "$SPLASH_MIN" ]]; then
    die "需要 splash ${SPLASH_MIN}+，当前：${SPLASH_VER:-没装好}"
fi
ok "$(/opt/homebrew/bin/splash --version 2>/dev/null || echo "splash ${SPLASH_VER}")"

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

# 网页界面：自带固定版本的 Node 与 dsh，不依赖、也不改动机器上原有的
"$REPO_DIR/install-dsh.sh" "$DSH_DIR" \
    || warn "网页界面 dsh 没装上（模型接口不受影响），网络恢复后重新运行 ./install.sh"

mkdir -p "$MODEL_ROOT"

# ---------- 3. 选模型 ----------
say "准备模型"

# 目录里的模型能否交给 splash 加载：GGUF（根目录下有名字不含 mmproj 的 *.gguf；mmproj
# 是视觉投影，只是附件），或过得了 splash 自己 model-check 的 MLX 模型。下载中的、
# 草稿（只给主模型配对用）、MTP 头（能过 model-check，却不能单独加载）都不算。
# MLX 模型不受支持时把 splash 给的原因打到 stderr，免得用户纳闷自己的模型去哪了
is_model() {
    local d="$1" g c err
    ls "$d"/*.aria2 >/dev/null 2>&1 && return 1
    for g in "$d"/*.gguf; do
        [[ -f "$g" ]] || continue
        case "$(basename "$g" | tr '[:upper:]' '[:lower:]')" in
            *mmproj*|imatrix*|*-imatrix.gguf|*.imatrix.gguf|mtp-*|*-lora.gguf|*.lora.gguf) continue ;;
            *) return 0 ;;
        esac
    done
    c="$d/config.json"
    [[ -f "$c" ]] && ls "$d"/*.safetensors >/dev/null 2>&1 || return 1
    grep -q dflash_config "$c" && return 1
    grep -qE '"model_type"[[:space:]]*:[[:space:]]*"[^"]*_mtp"' "$c" && return 1
    err="$("$SPLASH_ENGINE" model-check mlx-affine none "$c" 2>&1 >/dev/null)" && return 0
    printf "  ${DIM}跳过 %s：splash 不支持（%s）${NC}\n" "$(basename "$d")" "${err#error: }" >&2
    return 1
}

find_models() {
    local d
    for d in "$MODEL_ROOT"/*/; do
        d="${d%/}"
        if is_model "$d"; then echo "$d"; fi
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
    # 已有服务在跑的话沿用它正在用的模型，重装/迁移不该悄悄换模型
    PREV=""
    if [[ -f "$PLIST_PATH" ]]; then
        # 按参数位置取 --model 的下一个参数。不能按行 grep：本脚本写的 plist 把参数名和
        # 值放在同一行，按「下一行」取会取到 --model-id 的值，悄悄换成列表里第一个模型
        PREV="$("$PY" -c 'import plistlib, sys
a = plistlib.load(open(sys.argv[1], "rb"))["ProgramArguments"]
print(a[a.index("--model") + 1])' "$PLIST_PATH" 2>/dev/null || true)"
    fi
    if [[ -n "$PREV" ]] && is_model "$PREV" 2>/dev/null; then
        MODEL_PATH="$PREV"
    else
        # 沿用不到时：优先 GGUF 版 Qwen3.8-27B（能看图），再退到列表里第一个
        MODEL_PATH="${FOUND[0]}"
        for m in "${FOUND[@]}"; do
            if [[ "$(basename "$m")" == *Qwen3.8-27B* ]] && ls "$m"/*.gguf >/dev/null 2>&1; then
                MODEL_PATH="$m"
                break
            fi
        done
        if [[ -n "$PREV" && "$PREV" != *PLACEHOLDER* ]]; then
            warn "服务原来用的 $(basename "$PREV") 现在加载不了（已删除或 splash 不支持），改用默认模型"
        fi
    fi
    ok "默认使用：$(basename "$MODEL_PATH")（可在菜单栏切换）"
else
    # 不在安装时下载：几十 GB 的下载不该卡在安装流程里，选哪个模型也该由
    # 用户自己定。服务以待命模式启动，装好后在应用「模型库」里粘贴链接下载，
    # 或用「从目录加载」指向已有的模型。
    warn "未发现本地模型，将以待命模式启动"
    dim "装好后在菜单栏「模型库」粘贴 unsloth/Qwen3.8-27B-GGUF，选 UD-Q4_K_XL（约 17.6 GB，能看图）"
    if (( MEM_GB < 32 )); then
        dim "内存只有 ${MEM_GB} GB，可在同一仓库里选更小的版本"
    fi
    dim "首次加载时会自动下载配套的草稿模型（1–4 GB），splash 靠它提速"
    MODEL_PATH="$MODEL_ROOT/PLACEHOLDER"
fi

# ---------- 4. 编译并安装应用 ----------
say "编译并安装菜单栏应用"
mkdir -p "$LOG_DIR"
cd "$REPO_DIR/QwenToggle"
./build.sh "$APP_DEST" >"$LOG_DIR/build.log" 2>&1 || die "编译失败，见 ~/.axis_log/build.log"
ok "$APP_DEST/$APP_NAME.app 已安装（首次启动会自动加入登录项）"
cd "$REPO_DIR"
# 应用装在 /Applications 后不知道仓库在哪，服务代码位置、模型目录、
# 解释器路径都写进 defaults，供无 launchd 时的兜底启动和目录选择器用
defaults write "$APP_ID" serverDir -string "$REPO_DIR/mlx_server"
defaults write "$APP_ID" modelRoot -string "$MODEL_ROOT"
defaults write "$APP_ID" python -string "$PY"
defaults write "$APP_ID" port -int "$PORT"
# 换上新应用：旧实例全部退出再打开新编的。按进程名找而不按路径，仓库编译目录、别的克隆
# 里那份同 ID 的应用启动的实例也得退出，否则菜单栏上会有两个图标。写完 defaults 再开，
# 新应用读到的端口才对
pkill -x QwenToggle 2>/dev/null || true
for _ in $(seq 1 20); do pgrep -x QwenToggle >/dev/null || break; sleep 0.5; done
pkill -9 -x QwenToggle 2>/dev/null || true
open "$APP_DEST/$APP_NAME.app" && ok "菜单栏应用已启动"

# ---------- 5. 配置服务 ----------
say "配置推理服务"

mkdir -p "$HOME/Library/LaunchAgents" \
         "$LOG_DIR/contexts" \
         "$HOME/Library/Caches/AxisModel/prompt-cache"

OLD_PID="$(launchctl list 2>/dev/null | awk -v l="$PLIST_LABEL" '$3 == l && $1 ~ /^[0-9]+$/ {print $1}' || true)"
launchctl unload "$PLIST_PATH" 2>/dev/null || true
# launchctl 不保证等旧进程退出。它要先把前缀缓存写盘（几秒到几十秒），这期间还占着
# 端口、/health 还会应答，下面的就绪检查会把它当成新服务
if [[ -n "$OLD_PID" ]]; then
    for i in $(seq 1 60); do kill -0 "$OLD_PID" 2>/dev/null || break; sleep 1; done
fi

# 旧版的日志与请求记录在 ~/Library/Logs 下，搬到 $LOG_DIR。用 mv：更新时调用本脚本的
# update.sh 还开着旧的 update.log，搬走后它接着写到新位置。重名的（旧服务在本脚本跑过
# 之后又写出来的）改名为 old-*，不覆盖
move_log() {
    local dest="$LOG_DIR/$2"
    [[ -e "$dest" ]] && dest="$LOG_DIR/old-$2"
    mv "$1" "$dest"
}
OLD_LOG="$HOME/Library/Logs/AxisModel"
if [[ -d "$OLD_LOG" ]]; then
    for f in "$OLD_LOG"/*; do
        if [[ -d "$f" && "$(basename "$f")" == contexts ]]; then
            find "$f" -maxdepth 1 -name 'req-*.json' -exec mv -n {} "$LOG_DIR/contexts/" \;
        elif [[ -e "$f" ]]; then
            move_log "$f" "$(basename "$f")"
        fi
    done
    rm -rf "$OLD_LOG"
    ok "日志与请求记录已从 ~/Library/Logs/AxisModel 搬到 ~/.axis_log"
fi
if [[ -f "$HOME/Library/Logs/QwenToggle.log" ]]; then
    move_log "$HOME/Library/Logs/QwenToggle.log" app.log     # 菜单栏应用自己的日志
fi

# 旧版（mlx-lm）的前缀缓存 slot-*.safetensors 还留在缓存目录里：splash 只管自己那些
# 32 位十六进制命名的子目录，不会清它们，一攒就是好几 GB。只删这一种文件
OLD_SLOTS=()
for f in "$HOME/Library/Caches/AxisModel/prompt-cache"/slot-*.safetensors; do
    if [[ -f "$f" ]]; then OLD_SLOTS+=("$f"); fi
done
if (( ${#OLD_SLOTS[@]} > 0 )); then
    FREED="$(du -ch "${OLD_SLOTS[@]}" | tail -1 | cut -f1)"
    rm -f "${OLD_SLOTS[@]}"
    ok "清理旧版前缀缓存 ${#OLD_SLOTS[@]} 个文件，释放 ${FREED}"
fi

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
        <string>--context-dir</string><string>$LOG_DIR/contexts</string>
        <string>--cache-dir</string><string>$HOME/Library/Caches/AxisModel/prompt-cache</string>
        <string>--model-root</string><string>$MODEL_ROOT</string>
        <!-- 网页界面：浏览器打开 :$PORT 就是 dsh，dsh 监听 :$((PORT + 2)) -->
        <string>--dsh</string><string>$DSH_DIR</string>
        <string>--dsh-sessions</string><string>$LOG_DIR/dsh-sessions</string>
    </array>
    <key>WorkingDirectory</key><string>$REPO_DIR/mlx_server</string>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ThrottleInterval</key><integer>15</integer>
    <!-- 退出时 splash 要把前缀缓存写盘、释放几十 GB 内存，给足时间 -->
    <key>ExitTimeOut</key><integer>300</integer>
    <key>StandardOutPath</key><string>$LOG_DIR/server.log</string>
    <key>StandardErrorPath</key><string>$LOG_DIR/server.log</string>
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
    dim "加载模型中…（27B 首次加载约 90 秒，之后约 15 秒）"
fi
# 以 /health 的 status 为准：ok=模型已加载，standby=待命（error 说明原因）。服务先监听
# 端口再在后台加载模型，期间回 loading，接着等；首次加载可能要几分钟，最多等 10 分钟
DEADLINE=$(( SECONDS + 600 ))
STATUS=""
while (( SECONDS < DEADLINE )); do
    HEALTH="$(curl -s --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)"
    STATUS="$(jget "$HEALTH" status)"
    [[ "$STATUS" == ok || "$STATUS" == standby ]] && break
    sleep 2
done
case "$STATUS" in
    ok)
        LOADED="$(jget "$HEALTH" model_path)"; LOADED="${LOADED##*/}"
        ok "推理服务就绪${LOADED:+（${LOADED}）} → http://127.0.0.1:$PORT" ;;
    standby)
        # 待命不一定是没模型：模型不受支持、splash 没装好、在等草稿下载都会待命
        ERR="$(jget "$HEALTH" error)"
        ok "服务已就绪（待命中）→ http://127.0.0.1:$PORT"
        warn "${ERR:-还没有模型，在菜单栏「模型库」下载一个即可开始用}" ;;
    *)
        warn "10 分钟内没有就绪${STATUS:+（状态 ${STATUS}）}，看日志：tail -f ~/.axis_log/server.log" ;;
esac
# 网页界面几秒就起来，和模型加载并行；这时多半已经好了
WEB="$(jget "$(curl -s --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)" web.status)"
case "$WEB" in
    running)  ok "网页界面就绪 → 菜单栏「网页」按钮（首次会带着登录令牌打开）" ;;
    starting) dim "网页界面启动中，稍后点菜单栏「网页」按钮打开" ;;
    *)        warn "网页界面没有运行${WEB:+（状态 ${WEB}）}，原因见 ~/.axis_log/server.log 里的 [dsh] 行" ;;
esac

# ---------- 完成 ----------
cat <<DONE

$(printf "${GREEN}${BOLD}安装完成${NC}")

  在 Claude Code 里使用：

    export ANTHROPIC_BASE_URL=http://127.0.0.1:$PORT
    export ANTHROPIC_AUTH_TOKEN=dummy
    export ANTHROPIC_MODEL=axis_model
    claude

  模型名固定为 axis_model，之后在菜单栏换任何模型都不用改这三行。

  网页界面（智能体对话，只用本机模型）：点菜单栏的「网页」按钮，或浏览器打开
  http://127.0.0.1:${PORT}（每个浏览器第一次要从菜单栏按钮进入，带登录令牌）。

  $(printf "${DIM}菜单栏图标：绿=运行中 · 橙=启动中 · 黄=待命(无模型) · 灰=已停止${NC}")
  $(printf "${DIM}点开可切模型、看速度与缓存、粘贴链接下载新模型；启停时会有系统通知${NC}")
  $(printf "${DIM}日志与记录：~/.axis_log（tail -f ~/.axis_log/server.log）${NC}")
  $(printf "${DIM}卸载：./uninstall.sh${NC}")

  没有模型时服务处于待命（图标黄色），先去「模型库」下载一个或「从目录加载」。
  首次请求要预填整段系统提示（3 万 token：35B MoE 约 20 秒，27B 约 100 秒），
  之后同一目录每次不到 1 秒。
  每个模型家族第一次加载时会自动下载配套的草稿模型（1–4 GB）。

DONE
