#!/usr/bin/env bash
# 卸载 Axis Model。默认保留模型文件（几十 GB，重下很贵），加 --purge 才一并删除。
set -uo pipefail

BOLD='\033[1m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; DIM='\033[2m'; NC='\033[0m'
PLIST_PATH="$HOME/Library/LaunchAgents/com.local.mlxserver.plist"
PURGE=0
[[ "${1:-}" == "--purge" ]] && PURGE=1

printf "${BOLD}▸ 停止服务${NC}\n"
launchctl unload "$PLIST_PATH" 2>/dev/null && printf "  ${GREEN}✓${NC} LaunchAgent 已卸载\n" \
    || printf "  ${DIM}服务未在运行${NC}\n"
pkill -f "^/Applications/Axis Model.app/Contents/MacOS/" 2>/dev/null && printf "  ${GREEN}✓${NC} 菜单栏应用已退出\n" || true
pkill -f "/QwenToggle.app/Contents/MacOS/" 2>/dev/null || true     # 旧版名字
rm -f "$PLIST_PATH"

printf "${BOLD}▸ 移除应用${NC}\n"
# 登录项由应用自己用 SMAppService 注册，删 .app 前先注销，否则系统设置里会留一条失效项
"/Applications/Axis Model.app/Contents/MacOS/QwenToggle" --unregister-login-item 2>/dev/null || true
rm -rf "/Applications/Axis Model.app" "$HOME/Applications/Axis Model.app"
defaults delete local.axismodel 2>/dev/null || true
printf "  ${GREEN}✓${NC} Axis Model.app 与偏好设置\n"

printf "${BOLD}▸ 清理数据${NC}\n"
LOG_DIR="$HOME/.axis_log"
DSH_DIR="$HOME/Library/Application Support/AxisModel/dsh"
rm -rf "$HOME/Library/Caches/AxisModel" && printf "  ${GREEN}✓${NC} 前缀缓存\n"
# 旧版的日志在 ~/Library/Logs 下，一并清掉
rm -rf "$LOG_DIR"/*.log "$LOG_DIR/contexts" "$HOME/Library/Logs/AxisModel" \
    && printf "  ${GREEN}✓${NC} 日志与请求上下文\n"
# 网页界面：装的 Node 与 dsh（约 1 GB）删掉；dsh 的配置与对话记录是用户的数据，--purge 才删
rm -rf "$DSH_DIR/node" "$DSH_DIR/pkg" "$HOME/Library/Application Support/AxisModel"/dsh-login-*.url \
    && printf "  ${GREEN}✓${NC} 网页界面 dsh 程序\n"

if (( PURGE )); then
    MODEL_ROOT="${AXIS_MODEL_ROOT:-$HOME/Desktop/model}"
    if [[ -d "$MODEL_ROOT" ]]; then
        SZ=$(du -sh "$MODEL_ROOT" 2>/dev/null | cut -f1)
        printf "  ${YELLOW}!${NC} 即将删除模型目录 ${MODEL_ROOT}（${SZ}），不可恢复\n"
        printf "  确认？[y/N] "
        read -r a </dev/tty || a="n"
        [[ "$a" =~ ^[Yy] ]] && rm -rf "$MODEL_ROOT" && printf "  ${GREEN}✓${NC} 模型已删除\n" \
            || printf "  ${DIM}已跳过${NC}\n"
    fi
    # splash 自己的数据（为每个模型准备的链接目录等）不归本项目管：别的程序也可能
    # 在用 splash，只提示不删。模型删了以后这些链接就失效了
    SPLASH_DATA="$HOME/Library/Application Support/Splash"
    if [[ -d "$SPLASH_DATA" ]]; then
        SZ=$(du -sh "$SPLASH_DATA" 2>/dev/null | cut -f1)
        printf "  ${YELLOW}!${NC} splash 留下的数据（准备好的模型链接等，%s）没动，确定没有别的程序在用 splash 的话可手动删除：\n" "$SZ"
        printf "    rm -rf \"%s\"\n" "$SPLASH_DATA"
    fi
    rm -rf "$LOG_DIR" "$DSH_DIR" && printf "  ${GREEN}✓${NC} 网页界面的配置与对话记录\n"
else
    printf "  ${DIM}模型文件保留（加 --purge 可一并删除）${NC}\n"
    printf "  ${DIM}网页界面的对话记录（%s/dsh-sessions）与配置保留（加 --purge 可一并删除）${NC}\n" "$LOG_DIR"
fi

printf "  ${DIM}推理引擎 splash 保留（别的程序也可能在用）：brew uninstall splash 可移除${NC}\n"

printf "\n${GREEN}${BOLD}卸载完成${NC}  仓库目录未动，删掉即可彻底清除。\n\n"
