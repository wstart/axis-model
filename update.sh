#!/usr/bin/env bash
# Axis Model 更新：拉取 main → 检查推理引擎 splash 与网页界面 dsh → 重编译并重启菜单栏应用 →
# 重启服务（这次更新动了服务端才重启）。
# 菜单栏应用的「更新」按钮跑的就是这个脚本；手工 ./update.sh 效果相同。
# 进度写在 ~/.axis_log/update-status（一行一个 key=value），应用据此显示第几步、失败原因。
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
# --continue BEFORE AFTER BEHIND：拉取之后换用刚拉下来的本脚本跑剩下的步骤（见第 1 步末尾）。
FORCE=0
CONTINUE=0
while (( $# )); do
    case "$1" in
        --force)    FORCE=1 ;;
        --continue) CONTINUE=1; BEFORE="$2"; AFTER="$3"; BEHIND="$4"; shift 3 ;;
    esac
    shift
done

APP_NAME="Axis Model"
APP_DEST="${AXIS_APP_DEST:-/Applications}"
PLIST_LABEL="com.local.mlxserver"
PLIST_PATH="$HOME/Library/LaunchAgents/$PLIST_LABEL.plist"
PORT="$(defaults read local.axismodel port 2>/dev/null || echo 1234)"
LOG_DIR="$HOME/.axis_log"
STATUS_FILE="$LOG_DIR/update-status"
mkdir -p "$LOG_DIR"

BOLD='\033[1m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; DIM='\033[2m'; NC='\033[0m'
[[ -t 1 ]] || { BOLD=''; GREEN=''; YELLOW=''; RED=''; DIM=''; NC=''; }
STEP=0; TOTAL=5; TITLE=""; FINISHED=0
# 进度写给菜单栏应用：先写临时文件再改名，应用读到的总是完整的一份
status() {
    local msg="${2:-}"
    printf 'state=%s\nstep=%s\ntotal=%s\ntitle=%s\nmessage=%s\npid=%s\ntime=%s\n' \
        "$1" "$STEP" "$TOTAL" "$TITLE" "${msg//$'\n'/ }" "$$" "$(date +%s)" >"$STATUS_FILE.tmp"
    mv -f "$STATUS_FILE.tmp" "$STATUS_FILE"
}
say()  { STEP=$(( STEP + 1 )); TITLE="$1"; printf "${BOLD}▸ %s${NC}\n" "$1"; status running; }
ok()   { printf "  ${GREEN}✓${NC} %s\n" "$1"; }
warn() { printf "  ${YELLOW}!${NC} %s\n" "$1"; }
dim()  { printf "  ${DIM}%s${NC}\n" "$1"; }
finish() { FINISHED=1; status done "$1"; printf "\n${GREEN}${BOLD}%s${NC}\n\n" "$1"; }
# 失败原因写进进度文件，应用显示出来并发通知；旧版应用不读进度文件，再弹一条系统通知
die()  {
    printf "  ${RED}✗ %s${NC}\n" "$1"
    FINISHED=1
    status failed "$1"
    osascript -e "display notification \"$1\" with title \"Axis Model 更新失败\"" 2>/dev/null || true
    exit 1
}
# 没走 die 就中途退出（set -e 下某条命令失败）也要告诉应用，否则它一直显示「正在更新」
trap 'rc=$?; (( FINISHED || rc == 0 )) || status failed "更新中断（退出码 ${rc}），详情见 ~/.axis_log/update.log"' EXIT
# 取 JSON 里的一个字段，取不到为空。plutil 是系统自带的，不依赖 Python
jget() { printf '%s' "$1" | plutil -extract "$2" raw -o - - 2>/dev/null || true; }
# 版本号 $1 >= $2
ver_ge() { [[ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$2" ]]; }
# 结束菜单栏应用的所有实例再打开新编的：按进程名找而不按路径，仓库编译目录、别的克隆里
# 那份同 ID 的应用启动的实例也得退出，否则更新完菜单栏上会有两个图标
restart_app() {
    pkill -x QwenToggle 2>/dev/null || true
    for _ in $(seq 1 20); do pgrep -x QwenToggle >/dev/null || break; sleep 0.5; done
    pkill -9 -x QwenToggle 2>/dev/null || true
    open "$APP_DEST/$APP_NAME.app"
}

cd "$REPO_DIR"
# git worktree 与子模块里 .git 是个文件而不是目录，应用照样认它是仓库，这里也要认
[[ -e .git ]] && git rev-parse --git-dir >/dev/null 2>&1 || die "$REPO_DIR 不是 git 仓库，无法更新"

# ---------- 1. 拉取 ----------
if (( CONTINUE )); then
    STEP=1
else
    say "检查更新"
    export GIT_TERMINAL_PROMPT=0
    git fetch -q origin main || die "git fetch 失败，检查网络"
    BEFORE="$(git rev-parse --short HEAD)"
    BEHIND="$(git rev-list --count HEAD..origin/main)"
    if (( BEHIND == 0 )); then
        ok "已是最新（${BEFORE}）"
        if (( ! FORCE )); then
            finish "已是最新（${BEFORE}）"
            exit 0
        fi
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
        # 剩下的步骤换用刚拉下来的本脚本跑：更新流程本身的修改当次就生效，不必再等下一次更新
        TMP="$(mktemp -t axis-update)"
        cp "$REPO_DIR/update.sh" "$TMP"
        if (( FORCE )); then
            exec bash "$TMP" "$REPO_DIR" --continue "$BEFORE" "$AFTER" "$BEHIND" --force
        fi
        exec bash "$TMP" "$REPO_DIR" --continue "$BEFORE" "$AFTER" "$BEHIND"
    fi
fi

# ---------- 2. 推理引擎 ----------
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
ENGINE_CHANGED=0
if [[ -z "$SPLASH_VER" ]]; then
    command -v brew >/dev/null || die "需要 Homebrew 安装推理引擎 splash：https://brew.sh"
    dim "安装推理引擎 splash…"
    brew install -q incoai/tap/splash || die "splash 安装失败，在终端运行 brew install incoai/tap/splash 看报错"
    ENGINE_CHANGED=1
elif ! ver_ge "$SPLASH_VER" "$SPLASH_MIN"; then
    command -v brew >/dev/null || die "splash ${SPLASH_VER} 低于新版要求的 ${SPLASH_MIN}，需要 Homebrew 升级"
    dim "splash ${SPLASH_VER} 低于新版要求的 ${SPLASH_MIN}，升级中…"
    brew upgrade -q incoai/tap/splash || die "splash 升级失败，在终端运行 brew upgrade incoai/tap/splash 看报错"
    ENGINE_CHANGED=1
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
    # 它装 dsh、搬日志、重写服务配置，并重编译、重启应用与服务
    TITLE="服务配置是旧版，运行 install.sh 重新配置（约 3–5 分钟）"
    status running
    dim "$TITLE"
    bash "$REPO_DIR/install.sh" || die "install.sh 运行失败，详情见 ~/.axis_log/update.log"
    finish "已更新 ${BEFORE} → ${AFTER}，并按新版重新配置了服务"
    exit 0
fi
"$REPO_DIR/install-dsh.sh" \
    || warn "网页界面 dsh 没装上（模型接口不受影响），网络恢复后再更新一次"

# ---------- 4. 重编译并重启应用 ----------
say "重编译菜单栏应用（约 1 分钟）"
( cd QwenToggle && ./build.sh "$APP_DEST" >"$LOG_DIR/build.log" 2>&1 ) \
    || die "编译失败，见 $LOG_DIR/build.log"
ok "$APP_DEST/$APP_NAME.app"
# 编译完就换上新应用，不等服务：图标只消失一两秒，新应用从进度文件接着显示后面的步骤
restart_app
ok "菜单栏应用已重启"

# ---------- 5. 重启服务 ----------
# 这次更新没动服务端（服务代码与网页界面 mlx_server/、dsh 的版本 install-dsh.sh、推理引擎）
# 就不重启：重启会打断正在生成的请求，模型还要重新加载
if (( ! FORCE && ! ENGINE_CHANGED )) && [[ "$BEFORE" != "$AFTER" ]] \
        && git diff --quiet "$BEFORE" "$AFTER" -- mlx_server install-dsh.sh; then
    say "推理服务"
    SERVICE="这次没有服务端的改动，服务不重启"
    ok "$SERVICE"
elif [[ -f "$PLIST_PATH" ]]; then
    say "重启推理服务（缓存先存盘，加载模型约 15–90 秒）"
    OLD_PID="$(launchctl list 2>/dev/null | awk -v l="$PLIST_LABEL" '$3 == l && $1 ~ /^[0-9]+$/ {print $1}' || true)"
    # kickstart -k 发 SIGTERM，服务会先把前缀缓存存盘再退出，起来后直接接上
    launchctl kickstart -k "gui/$(id -u)/$PLIST_LABEL" 2>/dev/null \
        || launchctl load "$PLIST_PATH" 2>/dev/null || true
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
        ok)      SERVICE="服务已就绪"; ok "$SERVICE" ;;
        standby) ERR="$(jget "$HEALTH" error)"
                 SERVICE="服务处于待命：${ERR:-还没有模型，在菜单栏「模型库」下载一个}"; warn "$SERVICE" ;;
        *)       SERVICE="服务 10 分钟内没有就绪${STATUS:+（状态 ${STATUS}）}，看 ~/.axis_log/server.log"
                 warn "$SERVICE" ;;
    esac
else
    say "重启推理服务"
    SERVICE="未配置 LaunchAgent，服务没有重启；如需请运行 ./install.sh"
    warn "$SERVICE"
fi

if [[ "$BEFORE" == "$AFTER" ]]; then
    finish "已重新编译并重启（${AFTER}）；${SERVICE}"
else
    finish "已更新 ${BEFORE} → ${AFTER}（${BEHIND} 个提交）；${SERVICE}"
fi
