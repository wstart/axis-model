#!/bin/bash
# 编译并打包成 Axis Model.app（菜单栏常驻应用）
set -e

cd "$(dirname "$0")"
# SwiftPM 的 target/可执行文件名沿用 QwenToggle（改名会牵动整个目录结构），
# 对外的 .app 名、Bundle ID 用 Axis Model，与项目名一致
EXEC_NAME="QwenToggle"
APP_NAME="Axis Model"
BUNDLE_ID="local.axismodel"
BUILD_DIR=".build/release"
APP_DIR="$APP_NAME.app"
DEST="${1:-.}"   # 可传入安装目录（如 /Applications），默认当前目录

# 版本号取自 git：提交数自增作小版本，短 SHA 直接对应到 commit。
# 用户报一句版本号就能定位到确切构建，跨机器排查时省掉一轮来回。
COUNT=$(git rev-list --count HEAD 2>/dev/null || echo 0)
SHA=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY=$(git status --porcelain 2>/dev/null | head -1)
[ -n "$DIRTY" ] && SHA="$SHA+"          # 带未提交改动，标个加号免得对不上
VERSION="1.0.$COUNT"
BUILD_DATE=$(date +%Y-%m-%d)
echo "▸ 版本 $VERSION ($SHA)"

echo "▸ 编译 (release)…"
swift build -c release

echo "▸ 组装 .app…"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$BUILD_DIR/$EXEC_NAME" "$APP_DIR/Contents/MacOS/$EXEC_NAME"
# 访达、通知、登录项里显示的图标（由 AppIcon/make_icon.swift 生成）
cp AppIcon/AppIcon.icns "$APP_DIR/Contents/Resources/AppIcon.icns"

cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>            <string>$APP_NAME</string>
    <key>CFBundleDisplayName</key>     <string>$APP_NAME</string>
    <key>CFBundleIdentifier</key>      <string>$BUNDLE_ID</string>
    <key>CFBundleVersion</key>         <string>$SHA</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>AXBuildDate</key>             <string>$BUILD_DATE</string>
    <key>CFBundlePackageType</key>     <string>APPL</string>
    <key>CFBundleExecutable</key>      <string>$EXEC_NAME</string>
    <key>CFBundleIconFile</key>        <string>AppIcon</string>
    <key>LSMinimumSystemVersion</key>  <string>14.0</string>
    <!-- 菜单栏应用：不在 Dock 显示，无主窗口 -->
    <key>LSUIElement</key>             <true/>
</dict>
</plist>
PLIST

# 本地自签名，避免每次启动被 Gatekeeper 拦
codesign --force --deep --sign - "$APP_DIR" 2>/dev/null || echo "  (签名跳过，不影响本地运行)"

if [ "$DEST" != "." ]; then
    echo "▸ 安装到 ${DEST}…"
    rm -rf "$DEST/$APP_DIR"
    cp -R "$APP_DIR" "$DEST/"
    echo "✅ 完成：$DEST/$APP_DIR"
else
    echo "✅ 完成：$(pwd)/$APP_DIR"
fi

echo
echo "启动：open \"$APP_DIR\""
