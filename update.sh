#!/usr/bin/env bash
# Axis Model 更新：拉取 main → 重编译应用 → 重启服务 → 重启应用。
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
# 应用通过 launchd 环境启动本脚本时没有任何 locale，bash 会按单字节切分
# 中文标点，`$AFTER（` 这种写法会被当成变量名 AFTER\xef 而报 unbound variable
export LANG="${LANG:-en_US.UTF-8}"
# --force：仓库已是最新也照样重编译、重启。应用首次引导更新时（旧版本里还没有
# 本脚本）会先自己 git pull，再以 --force 调用刚拉下来的脚本完成剩余步骤。
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

APP_NAME="Axis Model"
APP_DEST="${AXIS_APP_DEST:-/Applications}"
PLIST_LABEL="com.local.mlxserver"
PLIST_PATH="$HOME/Library/LaunchAgents/$PLIST_LABEL.plist"
PORT="$(defaults read local.axismodel port 2>/dev/null || echo 1234)"
LOG_DIR="$HOME/Library/Logs/AxisModel"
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

cd "$REPO_DIR"
[[ -d .git ]] || die "$REPO_DIR 不是 git 仓库，无法更新"

# ---------- 1. 拉取 ----------
say "检查更新"
export GIT_TERMINAL_PROMPT=0
git fetch -q origin main || die "git fetch 失败，检查网络"
BEFORE="$(git rev-parse --short HEAD)"
BEHIND="$(git rev-list --count HEAD..origin/main)"
if (( BEHIND == 0 )); then
    ok "已是最新（$BEFORE）"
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

# ---------- 2. 重编译应用 ----------
say "重编译菜单栏应用"
( cd QwenToggle && ./build.sh "$APP_DEST" >"$LOG_DIR/build.log" 2>&1 ) \
    || die "编译失败，见 $LOG_DIR/build.log"
ok "$APP_DEST/$APP_NAME.app"

# ---------- 3. 重启服务与应用 ----------
say "重启"
# 先退应用再重启服务：否则旧应用会先弹一条「连接中断」，紧接着又被杀掉
pkill -f "^$APP_DEST/$APP_NAME.app/Contents/MacOS/" 2>/dev/null || true

if [[ -f "$PLIST_PATH" ]]; then
    # kickstart -k 发 SIGTERM，服务会先把前缀缓存存盘再退出，起来后直接接上
    launchctl kickstart -k "gui/$(id -u)/$PLIST_LABEL" 2>/dev/null \
        || launchctl load "$PLIST_PATH" 2>/dev/null || true
    dim "服务重启中（缓存先存盘）…"
    for i in $(seq 1 90); do
        if curl -s --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            ok "服务已就绪"
            break
        fi
        sleep 2
        (( i == 90 )) && warn "服务启动超时，看日志：tail -f $LOG_DIR/server.log"
    done
else
    warn "未配置 LaunchAgent，服务没有重启；如需请运行 ./install.sh"
fi

sleep 1
open "$APP_DEST/$APP_NAME.app" && ok "菜单栏应用已重启"

printf "\n${GREEN}${BOLD}更新完成${NC}  %s → %s（%s 个提交）\n\n" "$BEFORE" "$AFTER" "$BEHIND"
