#!/usr/bin/env bash
# 网页界面 dsh（DeepSeek Harness）的私有安装：固定版本的 Node 与 dsh 装进 Axis 自己的目录，
# 不碰机器上原有的 Node、dsh 与 ~/.dsh。install.sh 与 update.sh 调用；已是这两个版本时什么都不做。
#   用法：./install-dsh.sh [目录]      （默认 ~/Library/Application Support/AxisModel/dsh）
# 目录里 node/、pkg/ 是装的东西，home/ 是 dsh 自己的配置与登录密钥，重装不动它。
set -euo pipefail

DIR="${1:-$HOME/Library/Application Support/AxisModel/dsh}"
NODE_VER="v24.22.1"
# nodejs.org 公布的 node-v24.22.1-darwin-arm64.tar.gz 的 SHA-256：镜像下的也按它核对
NODE_SHA="89c682593d76cd44233fa53b1563264e7de9cbb189cad169135c5b4fadfbc0a7"
DSH_VER="0.2.1-rc.5"
# dsh 依赖里要跑安装脚本的包（网页终端用的 node-pty 等）；npm 11 默认一律不跑
DSH_SCRIPTS="@deepseek-ai/dsh-subprocess-local,koffi,node-pty,@google/genai,protobufjs"
# 国内镜像在前：npm 官方源从国内下 800 MB 依赖常被中途重置
NODE_URLS=("https://npmmirror.com/mirrors/node" "https://nodejs.org/dist")
REGISTRIES=("https://registry.npmmirror.com" "https://registry.npmjs.org")

GREEN='\033[0;32m'; RED='\033[0;31m'; DIM='\033[2m'; NC='\033[0m'
[[ -t 1 ]] || { GREEN=''; RED=''; DIM=''; NC=''; }
ok()   { printf "  ${GREEN}✓${NC} %s\n" "$1"; }
dim()  { printf "  ${DIM}%s${NC}\n" "$1"; }
die()  { printf "  ${RED}✗ %s${NC}\n" "$1"; exit 1; }

NODE="$DIR/node/bin/node"
DSH_JS="$DIR/pkg/lib/node_modules/@deepseek-ai/dsh/lib/bin.js"
node_ver() { [[ -x "$NODE" ]] && "$NODE" -v 2>/dev/null || true; }
dsh_ver()  { [[ -f "$DSH_JS" ]] && "$NODE" "$DSH_JS" --version 2>/dev/null || true; }

if [[ "$(node_ver)" == "$NODE_VER" && "$(dsh_ver)" == "$DSH_VER" ]]; then
    ok "网页界面 dsh ${DSH_VER}（Node ${NODE_VER}）"
    exit 0
fi

mkdir -p "$DIR"
TMP="$(mktemp -d -t axis-dsh)"
trap 'rm -rf "$TMP"' EXIT

# 新版先装到旁边，装好了再换上：中途失败时旧的照常能用
swap() {
    rm -rf "$DIR/$1.old"
    if [[ -e "$DIR/$1" ]]; then mv "$DIR/$1" "$DIR/$1.old"; fi
    mv "$2" "$DIR/$1"
    rm -rf "$DIR/$1.old"
}

if [[ "$(node_ver)" != "$NODE_VER" ]]; then
    F="node-$NODE_VER-darwin-arm64.tar.gz"
    got=""
    for base in "${NODE_URLS[@]}"; do
        dim "下载 Node ${NODE_VER}（约 50 MB）：${base}"
        if curl -fsSL --connect-timeout 10 --max-time 900 -o "$TMP/$F" "$base/$NODE_VER/$F" \
                && [[ "$(shasum -a 256 "$TMP/$F" | cut -d' ' -f1)" == "$NODE_SHA" ]]; then
            got=1
            break
        fi
    done
    [[ -n "$got" ]] || die "Node $NODE_VER 下载失败或校验不符（试过 ${NODE_URLS[*]}）"
    tar -xzf "$TMP/$F" -C "$TMP"
    swap node "$TMP/node-$NODE_VER-darwin-arm64"
    ok "Node $NODE_VER"
fi

if [[ "$(dsh_ver)" != "$DSH_VER" ]]; then
    got=""
    for reg in "${REGISTRIES[@]}"; do
        dim "安装 dsh ${DSH_VER}（依赖约 800 MB）：${reg}"
        # 装在最终位置旁边：同一个卷上，换上只是改个名
        rm -rf "$DIR/pkg.new"
        # 缓存放临时目录，装完就删，不占用户自己的 ~/.npm
        if PATH="$DIR/node/bin:/usr/bin:/bin:/usr/sbin:/sbin" "$DIR/node/bin/npm" install -g \
                --prefix "$DIR/pkg.new" --registry "$reg" --cache "$TMP/npm-cache" \
                --allow-scripts="$DSH_SCRIPTS" --no-fund --no-audit --loglevel=error \
                "@deepseek-ai/dsh@$DSH_VER" >"$TMP/npm.log" 2>&1; then
            got=1
            break
        fi
        dim "$(tail -3 "$TMP/npm.log" | tr '\n' ' ')"
    done
    if [[ -z "$got" ]]; then
        rm -rf "$DIR/pkg.new"
        die "dsh $DSH_VER 安装失败（试过 ${REGISTRIES[*]}）"
    fi
    swap pkg "$DIR/pkg.new"
    [[ "$(dsh_ver)" == "$DSH_VER" ]] || die "dsh 装好后跑不起来：$("$NODE" "$DSH_JS" --version 2>&1 | tail -1)"
    ok "网页界面 dsh $DSH_VER"
fi
