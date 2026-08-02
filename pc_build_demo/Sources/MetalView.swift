import AppKit
import MetalKit
import QuartzCore

final class MetalView: MTKView {
    var renderer: MetalRenderer?
    private var trackingArea: NSTrackingArea?
    private var lastMousePos: NSPoint = .zero
    private var isDragging = false

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        wantsLayer = true
        layer?.isOpaque = true

        if renderer == nil {
            renderer = MetalRenderer(view: self)
            delegate = renderer
            preferredFramesPerSecond = 60
        }

        setupTracking()
        window?.makeFirstResponder(self)
    }

    private func setupTracking() {
        if let ta = trackingArea { removeTrackingArea(ta) }
        trackingArea = NSTrackingArea(
            rect: bounds,
            options: [.activeInKeyWindow, .mouseMoved, .inVisibleRect],
            owner: self, userInfo: nil
        )
        addTrackingArea(trackingArea!)
    }

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        isDragging = true
        lastMousePos = event.locationInWindow
    }

    override func mouseDragged(with event: NSEvent) {
        guard isDragging else { return }
        let pos = event.locationInWindow
        let dx = Float(pos.x - lastMousePos.x)
        let dy = Float(pos.y - lastMousePos.y)
        renderer?.camera.orbit(deltaX: dx, deltaY: -dy)
        lastMousePos = pos
    }

    override func mouseUp(with event: NSEvent) { isDragging = false }

    override func scrollWheel(with event: NSEvent) {
        renderer?.camera.zoom(Float(event.deltaY) * 0.05)
    }

    override func keyDown(with event: NSEvent) {
        guard let renderer = renderer else { return }
        switch event.charactersIgnoringModifiers?.lowercased() {
        case "d": renderer.toggleShadowDebug()
        case "g": renderer.toggleGTAO()
        case "i": renderer.toggleSSGI()
        case "s": renderer.toggleShadows()
        case "r": renderer.toggleSSR()
        case "t": renderer.toggleRT()
        case " ":
            renderer.scene.restartAnimation()
            renderer.resetTemporalHistory()
            renderer.camera.resetOrbit()
            print("↺ 重新播放装机动画")
        case "p":
            renderer.scene.toggleAnimation()
            print(renderer.scene.animator.isPlaying ? "▶ 继续播放" : "⏸ 暂停")
        case "tab":
            if event.modifierFlags.contains(.shift) { renderer.scene.selectPrevious() }
            else { renderer.scene.selectNext() }
            print("选中: \(renderer.scene.selectedName)")
        case "[":
            renderer.scene.selectPrevious()
            print("选中: \(renderer.scene.selectedName)")
        case "]":
            renderer.scene.selectNext()
            print("选中: \(renderer.scene.selectedName)")
        default: super.keyDown(with: event)
        }
    }
}
