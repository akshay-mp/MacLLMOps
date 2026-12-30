import AppKit
import CoreGraphics
import Foundation

// Generates a crisp, bespoke macOS squircle icon (minimalist obsidian/slate
// precision tile with interlocking verification nodes and subtle blue highlight).
let outputDir = CommandLine.arguments.count > 1
    ? URL(fileURLWithPath: CommandLine.arguments[1])
    : URL(fileURLWithPath: "AppIcon.iconset")

try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

func renderIcon(pixelSize: Int) -> Data {
    let size = CGFloat(pixelSize)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(
        data: nil,
        width: pixelSize,
        height: pixelSize,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        fatalError("Unable to create graphics context")
    }

    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)

    // macOS standard icon inset (~9.5% margin)
    let inset = size * 0.095
    let rect = CGRect(x: inset, y: inset, width: size - inset * 2, height: size - inset * 2)
    let cornerRadius = rect.width * 0.225
    let bgPath = CGPath(roundedRect: rect, cornerWidth: cornerRadius, cornerHeight: cornerRadius, transform: nil)

    // Subtle soft shadow
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -size * 0.02), blur: size * 0.04, color: CGColor(gray: 0, alpha: 0.28))
    ctx.addPath(bgPath)
    ctx.setFillColor(CGColor(srgbRed: 0.09, green: 0.10, blue: 0.125, alpha: 1.0))
    ctx.fillPath()
    ctx.restoreGState()

    // Clip to squircle for subtle top-lit graphite gradient
    ctx.saveGState()
    ctx.addPath(bgPath)
    ctx.clip()

    let gradColors = [
        CGColor(srgbRed: 0.145, green: 0.165, blue: 0.210, alpha: 1.0),
        CGColor(srgbRed: 0.082, green: 0.090, blue: 0.114, alpha: 1.0),
    ] as CFArray
    if let gradient = CGGradient(colorsSpace: colorSpace, colors: gradColors, locations: [0.0, 1.0]) {
        ctx.drawLinearGradient(
            gradient,
            start: CGPoint(x: rect.midX, y: rect.maxY),
            end: CGPoint(x: rect.midX, y: rect.minY),
            options: []
        )
    }

    // Crisp hairline inner rim
    ctx.addPath(bgPath)
    ctx.setStrokeColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 0.14))
    ctx.setLineWidth(max(1, size * 0.006))
    ctx.strokePath()

    // Precision geometric harness emblem: 3 connected agent nodes + central blue verified ring
    let cx = rect.midX
    let cy = rect.midY
    let r = rect.width * 0.26

    let topNode = CGPoint(x: cx, y: cy + r * 0.88)
    let leftNode = CGPoint(x: cx - r * 0.92, y: cy - r * 0.56)
    let rightNode = CGPoint(x: cx + r * 0.92, y: cy - r * 0.56)
    let center = CGPoint(x: cx, y: cy - r * 0.05)

    // Connection arms
    let lineWidth = max(2, size * 0.036)
    ctx.setLineCap(.round)
    ctx.setStrokeColor(CGColor(srgbRed: 0.90, green: 0.93, blue: 0.98, alpha: 0.26))
    ctx.setLineWidth(lineWidth)
    for target in [topNode, leftNode, rightNode] {
        ctx.move(to: center)
        ctx.addLine(to: target)
    }
    ctx.strokePath()

    // Outer perimeter hairline triangle
    ctx.setStrokeColor(CGColor(srgbRed: 0.23, green: 0.51, blue: 0.96, alpha: 0.52))
    ctx.setLineWidth(max(1.2, size * 0.014))
    ctx.move(to: topNode)
    ctx.addLine(to: leftNode)
    ctx.addLine(to: rightNode)
    ctx.closePath()
    ctx.strokePath()

    // Satellite nodes (studio light)
    let satRadius = rect.width * 0.072
    for pt in [topNode, leftNode, rightNode] {
        let dotRect = CGRect(x: pt.x - satRadius, y: pt.y - satRadius, width: satRadius * 2, height: satRadius * 2)
        ctx.setFillColor(CGColor(srgbRed: 0.94, green: 0.96, blue: 0.99, alpha: 1.0))
        ctx.fillEllipse(in: dotRect)
    }

    // Center hub (accent blue)
    let hubRadius = rect.width * 0.105
    let hubRect = CGRect(x: center.x - hubRadius, y: center.y - hubRadius, width: hubRadius * 2, height: hubRadius * 2)
    ctx.setFillColor(CGColor(srgbRed: 0.231, green: 0.510, blue: 0.965, alpha: 1.0))
    ctx.fillEllipse(in: hubRect)

    // Crisp inner checkmark dot inside hub
    let innerR = hubRadius * 0.42
    ctx.setFillColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
    ctx.fillEllipse(in: CGRect(x: center.x - innerR, y: center.y - innerR, width: innerR * 2, height: innerR * 2))

    ctx.restoreGState()

    guard let image = ctx.makeImage() else {
        fatalError("Unable to finalize CGImage")
    }
    let rep = NSBitmapImageRep(cgImage: image)
    guard let png = rep.representation(using: .png, properties: [:]) else {
        fatalError("Unable to encode PNG")
    }
    return png
}

let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]

for (filename, px) in specs {
    let data = renderIcon(pixelSize: px)
    try data.write(to: outputDir.appendingPathComponent(filename))
}
print("Generated iconset at \(outputDir.path)")
