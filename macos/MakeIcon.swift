import AppKit

guard CommandLine.arguments.count == 2,
      let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 1024, pixelsHigh: 1024,
                                    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
      let context = NSGraphicsContext(bitmapImageRep: bitmap) else {
    fatalError("Usage: swift MakeIcon.swift OUTPUT.png")
}

NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = context
let background = NSBezierPath(roundedRect: NSRect(x: 64, y: 64, width: 896, height: 896),
                              xRadius: 198, yRadius: 198)
NSColor(srgbRed: 0.067, green: 0.067, blue: 0.078, alpha: 1).setFill()
background.fill()
NSColor(srgbRed: 0.208, green: 0.208, blue: 0.235, alpha: 1).setStroke()
background.lineWidth = 8
background.stroke()

let octagon = NSBezierPath()
octagon.move(to: NSPoint(x: 374, y: 207))
for (x, y) in [(650, 207), (817, 374), (817, 650), (650, 817),
               (374, 817), (207, 650), (207, 374)] {
    octagon.line(to: NSPoint(x: x, y: y))
}
octagon.close()
NSColor(srgbRed: 1, green: 0.424, blue: 0.294, alpha: 1).setFill()
octagon.fill()

let letter = NSBezierPath()
letter.move(to: NSPoint(x: 397, y: 643))
letter.line(to: NSPoint(x: 397, y: 501))
letter.curve(to: NSPoint(x: 512, y: 374), controlPoint1: NSPoint(x: 397, y: 419),
             controlPoint2: NSPoint(x: 441, y: 374))
letter.curve(to: NSPoint(x: 627, y: 501), controlPoint1: NSPoint(x: 583, y: 374),
             controlPoint2: NSPoint(x: 627, y: 419))
letter.line(to: NSPoint(x: 627, y: 643))
letter.lineWidth = 69
letter.lineCapStyle = .round
NSColor(srgbRed: 0.086, green: 0.075, blue: 0.067, alpha: 1).setStroke()
letter.stroke()
NSGraphicsContext.restoreGraphicsState()

try bitmap.representation(using: .png, properties: [:])!
    .write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
