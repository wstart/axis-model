// 画 Axis Model.app 的图标：深色圆角底上一个芯片里的 A，与网页界面的标志同一图形
// （mlx_server/dsh-axis/lib/client.js 的 AxisMark，24 单位的画布）。
// 由 make_icns.sh 调用：swift make_icon.swift <输出的 1024 像素 PNG>
import AppKit

let size = 1024.0
let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size), pixelsHigh: Int(size),
                           bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                           colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
let cg = NSGraphicsContext.current!.cgContext

// 底：macOS 图标网格的 824 见方、圆角约 22%，留出系统阴影的边距
let body = CGRect(x: 100, y: 100, width: 824, height: 824)
let shape = CGPath(roundedRect: body, cornerWidth: 185, cornerHeight: 185, transform: nil)
cg.saveGState()
cg.setShadow(offset: CGSize(width: 0, height: -10), blur: 28,
             color: NSColor.black.withAlphaComponent(0.35).cgColor)
cg.addPath(shape)
cg.setFillColor(NSColor.black.cgColor)
cg.fillPath()
cg.restoreGState()

cg.saveGState()
cg.addPath(shape)
cg.clip()
let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: [
    NSColor(srgbRed: 0.20, green: 0.23, blue: 0.30, alpha: 1).cgColor,     // 上：带一点蓝的石墨
    NSColor(srgbRed: 0.07, green: 0.08, blue: 0.11, alpha: 1).cgColor,     // 下：近黑
] as CFArray, locations: [0, 1])!
cg.drawLinearGradient(gradient, start: CGPoint(x: 0, y: body.maxY), end: CGPoint(x: 0, y: body.minY),
                      options: [])
cg.restoreGState()

// 底的上沿一道细高光，深色底在浅色桌面上也有轮廓
cg.saveGState()
cg.addPath(CGPath(roundedRect: body.insetBy(dx: 1.5, dy: 1.5), cornerWidth: 184, cornerHeight: 184,
                  transform: nil))
cg.setStrokeColor(NSColor.white.withAlphaComponent(0.14).cgColor)
cg.setLineWidth(3)
cg.strokePath()
cg.restoreGState()

// 图形：24 单位画布放大到 600 像素见方、居中；y 轴朝下（与 SVG 一致）
let scale = 600.0 / 24.0
cg.translateBy(x: size / 2 - 12 * scale, y: size / 2 + 12 * scale)
cg.scaleBy(x: scale, y: -scale)
cg.setStrokeColor(NSColor.white.cgColor)
cg.setLineWidth(1.6)
cg.setLineCap(.round)
cg.setLineJoin(.round)
cg.addPath(CGPath(roundedRect: CGRect(x: 5, y: 5, width: 14, height: 14), cornerWidth: 3,
                  cornerHeight: 3, transform: nil))
for x in [9.0, 15.0] {                                  // 上下两排引脚
    cg.move(to: CGPoint(x: x, y: 2.5)); cg.addLine(to: CGPoint(x: x, y: 5))
    cg.move(to: CGPoint(x: x, y: 19)); cg.addLine(to: CGPoint(x: x, y: 21.5))
}
for y in [9.0, 15.0] {                                  // 左右两排引脚
    cg.move(to: CGPoint(x: 2.5, y: y)); cg.addLine(to: CGPoint(x: 5, y: y))
    cg.move(to: CGPoint(x: 19, y: y)); cg.addLine(to: CGPoint(x: 21.5, y: y))
}
cg.move(to: CGPoint(x: 9.6, y: 15.5))                   // A
cg.addLine(to: CGPoint(x: 12, y: 8.5))
cg.addLine(to: CGPoint(x: 14.4, y: 15.5))
cg.move(to: CGPoint(x: 10.4, y: 13.2))
cg.addLine(to: CGPoint(x: 13.6, y: 13.2))
cg.strokePath()

NSGraphicsContext.current = nil
let out = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "icon-1024.png")
try rep.representation(using: .png, properties: [:])!.write(to: out)
print("写好 \(out.path)")
