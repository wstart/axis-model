#!/bin/bash
# 生成 AppIcon.icns（build.sh 放进 .app）：make_icon.swift 画 1024 像素的图，
# 这里缩成 macOS 要的各尺寸再打包。改了图形重跑一次本脚本，提交生成的 AppIcon.icns。
set -euo pipefail
cd "$(dirname "$0")"
TMP="$(mktemp -d)"
trap 'rm -r "$TMP"' EXIT
swift make_icon.swift "$TMP/icon-1024.png" >/dev/null
SET="$TMP/AppIcon.iconset"
mkdir "$SET"
for px in 16 32 128 256 512; do
    sips -z "$px" "$px" "$TMP/icon-1024.png" --out "$SET/icon_${px}x${px}.png" >/dev/null
    sips -z $((px * 2)) $((px * 2)) "$TMP/icon-1024.png" --out "$SET/icon_${px}x${px}@2x.png" >/dev/null
done
iconutil -c icns "$SET" -o AppIcon.icns
echo "写好 $(pwd)/AppIcon.icns"
