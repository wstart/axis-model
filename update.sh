#!/usr/bin/env bash
# Axis Model 更新：拉取 main → 检查推理引擎 splash 与网页界面 dsh → 重编译应用 → 重启服务 → 重启应用。
# 菜单栏应用的「更新」按钮跑的就是这个脚本；手工 ./update.sh 效果相同。
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# bash 是边读边执行的，而 git pull 会改写本文件——脚本跑到一半被替换，
# 后半段会从新文件的错误偏移处读起。先复制一份到临时目录再从那里执行。
if [[ "${AXIS_UPDATE_COPY:-}" != "1" ]]; then
    TMP="$(mktemp -t axis-update)"
    cp "${BASH_SOURCE[0]}" "$TMP"
    AXIS_UPDATE_COPY=1 exec bash "$TMP" "$REPO_DIR" "$@"
fi
REPO_DIR="$1"; shift
# 注意：变量后面紧跟中文标点时必须写成 ${VAR}。macOS 自带的 bash 3.2 在
# UTF-8 locale 下会把 `$AFTER（` 切成变量名 AFTER\xef，报 unbound variable。
# --force：仓库已是最新也照样重编译、重启。应用首次引导更新时（旧版本里还没有
# 本脚本）会先自己 git pull，再以 --force 调用刚拉下来的脚本完成剩余步骤。
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

APP_NAME="Axis Model"
APP_DEST="${AXIS_APP_DEST:-/Applications}"
PLIST_LABEL="com.local.mlxserver"
PLIST_PATH="$HOME/Library/LaunchAgents/$PLIST_LABEL.plist"
PORT="$(defaults read local.axismodel port 2>/dev/null || echo 1234)"
LOG_DIR="$HOME/.axis_log"
mkdir -p "$LOG_DIR"

BOLD='\033[1m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; DIM='\033[2m'; NC='\033[0m'
[[ -t 1 ]] || { BOLD=''; GREEN=''; YELLOW=''; RED=''; DIM=''; NC=''; }
say()  { printf "${BOLD}▸ %s${NC}\n" "$1"; }
ok()   { printf "  ${GREEN}✓${NC} %s\n" "$1"; }
warn() { printf "  ${YELLOW}!${NC} %s\n" "$1"; }
dim()  { printf "  ${DIM}%s${NC}\n" "$1"; }
# 失败时除了写日志还弹系统通知：应用点「更新」后自己会被本脚本重启，
# 没法等结果，用户只能靠通知知道出了问题
die()  {
    printf "  ${RED}✗ %s${NC}\n" "$1"
    osascript -e "display notification \"$1\" with title \"Axis Model 更新失败\"" 2>/dev/null || true
    exit 1
}
# 取 JSON 里的一个字段，取不到为空。plutil 是系统自带的，不依赖 Python
jget() { printf '%s' "$1" | plutil -extract "$2" raw -o - - 2>/dev/null || true; }
# 版本号 $1 >= $2
ver_ge() { [[ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$2" ]]; }

cd "$REPO_DIR"
# git worktree 与子模块里 .git 是个文件而不是目录，应用照样认它是仓库，这里也要认
[[ -e .git ]] && git rev-parse --git-dir >/dev/null 2>&1 || die "$REPO_DIR 不是 git 仓库，无法更新"

# ---------- 1. 拉取 ----------
say "检查更新"
export GIT_TERMINAL_PROMPT=0
git fetch -q origin main || die "git fetch 失败，检查网络"
BEFORE="$(git rev-parse --short HEAD)"
BEHIND="$(git rev-list --count HEAD..origin/main)"
if (( BEHIND == 0 )); then
    ok "已是最新（${BEFORE}）"
    (( FORCE )) || exit 0
    dim "--force：继续重编译与重启"
    AFTER="$BEFORE"
else
    dim "落后 $BEHIND 个提交："
    git log --oneline HEAD..origin/main | head -8 | sed 's/^/    /'

    if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
        die "仓库有未提交的本地改动，先处理掉再更新（git stash 或 git checkout .）"
    fi
    git pull -q --ff-only origin main || die "git pull 失败：本地分支与 origin/main 分叉了"
    AFTER="$(git rev-parse --short HEAD)"
    ok "已更新 $BEFORE → $AFTER"
fi

# ---------- 2. 推理引擎 ----------
# 新版需要的 splash 在这里装上或升级好，再动应用和服务。注意跑的是拉取前的本脚本
# 副本（见开头）：从没有这一步的旧版第一次更新时不会检查，要手工跑一次 ./install.sh
say "检查推理引擎 splash"
SPLASH_MIN="1.4.0"
SPLASH_ENGINE="/opt/homebrew/opt/splash/libexec/engine/splash"
splash_ver() {
    [[ -x "$SPLASH_ENGINE" ]] || return 0
    /opt/homebrew/bin/splash --version 2>/dev/null | grep -oE '[0-9]+(\.[0-9]+)+' | head -1 || true
}
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo Apple Silicon)"
OS_VER="$(sw_vers -productVersion)"
if [[ "$CHIP" =~ Apple\ M[12]([^0-9]|$) ]] || ! ver_ge "$OS_VER" 26.4; then
    # 新版在这台机器上跑不起来：不重编译、不重启，正在跑的服务和应用照旧可用
    die "这台 Mac（${CHIP}，macOS ${OS_VER}）用不了新版：推理引擎 splash 需要 M3 及以上芯片、macOS 26.4+。服务没有重启"
fi
SPLASH_VER="$(splash_ver)"
if [[ -z "$SPLASH_VER" ]]; then
    command -v brew >/dev/null || die "需要 Homebrew 安装推理引擎 splash：https://brew.sh"
    dim "安装推理引擎 splash…"
    brew install -q incoai/tap/splash || die "splash 安装失败，在终端运行 brew install incoai/tap/splash 看报错"
elif ! ver_ge "$SPLASH_VER" "$SPLASH_MIN"; then
    command -v brew >/dev/null || die "splash ${SPLASH_VER} 低于新版要求的 ${SPLASH_MIN}，需要 Homebrew 升级"
    dim "splash ${SPLASH_VER} 低于新版要求的 ${SPLASH_MIN}，升级中…"
    brew upgrade -q incoai/tap/splash || die "splash 升级失败，在终端运行 brew upgrade incoai/tap/splash 看报错"
fi
SPLASH_VER="$(splash_ver)"
if [[ -z "$SPLASH_VER" ]] || ! ver_ge "$SPLASH_VER" "$SPLASH_MIN"; then
    die "新版需要 splash ${SPLASH_MIN}+，当前：${SPLASH_VER:-没装好}。服务没有重启"
fi
ok "splash ${SPLASH_VER}"

# ---------- 3. 网页界面 ----------
say "检查网页界面 dsh"
if [[ -f "$PLIST_PATH" ]] && ! grep -q -- '--dsh' "$PLIST_PATH"; then
    # 服务配置还是加网页界面之前的（日志也还在 ~/Library/Logs）：交给 install.sh，
    # 它装 dsh、搬日志、重写服务配置，并重编译、重启服务与应用
    dim "服务配置是旧版，改由 install.sh 重新配置"
    exec bash "$REPO_DIR/install.sh"
fi
"$REPO_DIR/install-dsh.sh" \
    || warn "网页界面 dsh 没装上（模型接口不受影响），网络恢复后再更新一次"

# ---------- 4. 重编译应用 ----------
say "重编译菜单栏应用"
( cd QwenToggle && ./build.sh "$APP_DEST" >"$LOG_DIR/build.log" 2>&1 ) \
    || die "编译失败，见 $LOG_DIR/build.log"
ok "$APP_DEST/$APP_NAME.app"

# ---------- 5. 重启服务与应用 ----------
say "重启"
# 先退应用再重启服务：否则旧应用会先弹一条「连接中断」，紧接着又被杀掉
pkill -f "^$APP_DEST/$APP_NAME.app/Contents/MacOS/" 2>/dev/null || true

if [[ -f "$PLIST_PATH" ]]; then
    OLD_PID="$(launchctl list 2>/dev/null | awk -v l="$PLIST_LABEL" '$3 == l && $1 ~ /^[0-9]+$/ {print $1}' || true)"
    # kickstart -k 发 SIGTERM，服务会先把前缀缓存存盘再退出，起来后直接接上
    launchctl kickstart -k "gui/$(id -u)/$PLIST_LABEL" 2>/dev/null \
        || launchctl load "$PLIST_PATH" 2>/dev/null || true
    dim "服务重启中（缓存先存盘）…"
    # launchctl 不保证等旧进程退出：旧进程存盘那几秒里 /health 还会应答，别当成新服务
    if [[ -n "$OLD_PID" ]]; then
        for i in $(seq 1 60); do kill -0 "$OLD_PID" 2>/dev/null || break; sleep 1; done
    fi
    # 以 /health 的 status 为准：ok=模型已加载，standby=待命（error 说明原因）。服务先监听
    # 端口再在后台加载模型，期间回 loading，接着等；首次加载可能要几分钟，最多等 10 分钟
    DEADLINE=$(( SECONDS + 600 ))
    STATUS=""
    while (( SECONDS < DEADLINE )); do
        HEALTH="$(curl -s --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)"
        STATUS="$(jget "$HEALTH" status)"
        [[ "$STATUS" == ok || "$STATUS" == standby ]] && break
        sleep 2
    done
    case "$STATUS" in
        ok)      ok "服务已就绪" ;;
        standby) ERR="$(jget "$HEALTH" error)"
                 warn "服务已起，处于待命：${ERR:-还没有模型，在菜单栏「模型库」下载一个}" ;;
        *)       warn "服务 10 分钟内没有就绪${STATUS:+（状态 ${STATUS}）}，看日志：tail -f $LOG_DIR/server.log" ;;
    esac
else
    warn "未配置 LaunchAgent，服务没有重启；如需请运行 ./install.sh"
fi

sleep 1
open "$APP_DEST/$APP_NAME.app" && ok "菜单栏应用已重启"

printf "\n${GREEN}${BOLD}更新完成${NC}  %s → %s（%s 个提交）\n\n" "$BEFORE" "$AFTER" "$BEHIND"
