#!/bin/bash
# 编译并打包成 QwenToggle.app（菜单栏常驻应用）
set -e

cd "$(dirname "$0")"
APP_NAME="QwenToggle"
BUILD_DIR=".build/release"
APP_DIR="$APP_NAME.app"
DEST="${1:-.}"   # 可传入安装目录，默认当前目录

echo "▸ 编译 (release)…"
swift build -c release

echo "▸ 组装 .app…"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$BUILD_DIR/$APP_NAME" "$APP_DIR/Contents/MacOS/$APP_NAME"

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>            <string>QwenToggle</string>
    <key>CFBundleDisplayName</key>     <string>本地模型开关</string>
    <key>CFBundleIdentifier</key>      <string>local.qwentoggle</string>
    <key>CFBundleVersion</key>         <string>1.0</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundlePackageType</key>     <string>APPL</string>
    <key>CFBundleExecutable</key>      <string>QwenToggle</string>
    <key>LSMinimumSystemVersion</key>  <string>14.0</string>
    <!-- 菜单栏应用：不在 Dock 显示，无主窗口 -->
    <key>LSUIElement</key>             <true/>
</dict>
</plist>
PLIST

# 本地自签名，避免每次启动被 Gatekeeper 拦
codesign --force --deep --sign - "$APP_DIR" 2>/dev/null || echo "  (签名跳过，不影响本地运行)"

if [ "$DEST" != "." ]; then
    echo "▸ 安装到 $DEST…"
    rm -rf "$DEST/$APP_DIR"
    cp -R "$APP_DIR" "$DEST/"
    echo "✅ 完成：$DEST/$APP_DIR"
else
    echo "✅ 完成：$(pwd)/$APP_DIR"
fi

echo
echo "启动：open $APP_DIR"
