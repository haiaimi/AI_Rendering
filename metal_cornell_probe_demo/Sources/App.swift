import AppKit
import MetalKit

final class CornellDemoView: MTKView {
    private var renderer: CornellRenderer!
    private var lastMouse = NSPoint.zero
    private var titleTimer: Timer?
    private var renderPopup: NSPopUpButton!
    private var viewSideControl: NSSegmentedControl!
    private var antiLeakButton: NSButton!
    private var offsetSourceControl: NSSegmentedControl!
    private var probeButton: NSButton!
    private var surfelButton: NSButton!
    private var surfelDebugControl: NSSegmentedControl!
    private var probeSizeSlider: NSSlider!
    private var probeSizeLabel: NSTextField!
    private var statsLabel: NSTextField!

    override init(frame frameRect: NSRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device ?? MTLCreateSystemDefaultDevice())
        framebufferOnly = true
        enableSetNeedsDisplay = false
        isPaused = false
        renderer = CornellRenderer(view: self)
        delegate = renderer
        if CommandLine.arguments.contains("--ground-truth") {
            renderer.groundTruthEnabled = true
        }
        if CommandLine.arguments.contains("--show-probes") {
            renderer.showProbes = true
        }
        if CommandLine.arguments.contains("--outside-view") {
            renderer.yaw = Float.pi
        }
        if CommandLine.arguments.contains("--oblique-view") {
            renderer.yaw = 0.28
            renderer.pitch = -0.08
            renderer.distance = 3.45
        }
        if CommandLine.arguments.contains("--ddgi") {
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = true
            renderer.offsetSource = .ddgiVisibility
        }
        if CommandLine.arguments.contains("--mlp") {
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = true
            renderer.offsetSource = .mlpOffset
        }
        if CommandLine.arguments.contains("--surfel") {
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = true
            renderer.offsetSource = .surfelGI
        }
        installControlPanel()
        applySurfelDebugLaunchOverrides()
        syncControls()
        // AppKit may finish restoring control state after the view is added to
        // its window. Re-apply explicit diagnostic launch flags on that turn.
        DispatchQueue.main.async { [weak self] in
            self?.applySurfelDebugLaunchOverrides()
            self?.syncControls()
        }
        titleTimer = Timer.scheduledTimer(withTimeInterval: 0.35, repeats: true) {
            [weak self] _ in self?.refreshTitle()
        }
    }

    required init(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit { titleTimer?.invalidate() }

    override var acceptsFirstResponder: Bool { true }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        window?.makeFirstResponder(self)
        refreshTitle()
    }

    override func keyDown(with event: NSEvent) {
        switch event.charactersIgnoringModifiers?.lowercased() {
        case "1":
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = false
        case "2":
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = true
            renderer.offsetSource = .analyticOffset
        case "3":
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = true
            renderer.offsetSource = .mlpOffset
        case "d":
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = true
            renderer.offsetSource = .ddgiVisibility
        case "s":
            renderer.groundTruthEnabled = false
            renderer.antiLeakEnabled = true
            renderer.offsetSource = .surfelGI
        case "4": renderer.groundTruthEnabled = true
        case "p": renderer.showProbes.toggle()
        case "f": renderer.showSurfels.toggle()
        case "o":
            renderer.yaw = cos(renderer.yaw) < 0 ? 0 : Float.pi
        default: super.keyDown(with: event); return
        }
        syncControls()
        refreshTitle()
    }

    override func mouseDown(with event: NSEvent) {
        lastMouse = convert(event.locationInWindow, from: nil)
    }

    override func mouseDragged(with event: NSEvent) {
        let current = convert(event.locationInWindow, from: nil)
        renderer.yaw -= Float(current.x - lastMouse.x) * 0.008
        renderer.pitch = min(0.75, max(-0.55,
            renderer.pitch + Float(current.y - lastMouse.y) * 0.006))
        lastMouse = current
    }

    override func scrollWheel(with event: NSEvent) {
        renderer.distance = min(6.5, max(2.6,
            renderer.distance + Float(event.scrollingDeltaY) * 0.035))
    }

    private func refreshTitle() {
        let probeState = renderer.showProbes ? "Probes ON" : "Probes OFF"
        window?.title = "Cornell GI Lab | \(renderer.statusText) | \(probeState)"
        statsLabel?.stringValue = String(
            format: "PT: %u spp   GPU: %.2f ms\nOffset active: %.1f%%   MLP RMSE: %.4f\nRGBA8 atlas: %.1f KiB   MLP: %.1f KiB\nDDGI oct depth: %.1f KiB\nGIBS: %d surfels   %d rays/frame   %.1f KiB",
            renderer.pathTraceSampleCount, renderer.gpuMilliseconds,
            renderer.activeOffsetFraction * 100, renderer.mlpRMSE,
            Float(renderer.offsetTextureBytes) / 1024,
            Float(renderer.mlpParameterBytes) / 1024,
            Float(renderer.ddgiDepthBytes) / 1024,
            renderer.surfelCount, renderer.surfelRaysPerFrame,
            Float(renderer.surfelMemoryBytes) / 1024)
    }

    private func installControlPanel() {
        let panel = NSVisualEffectView()
        panel.translatesAutoresizingMaskIntoConstraints = false
        panel.material = .hudWindow
        panel.blendingMode = .withinWindow
        panel.state = .active
        panel.wantsLayer = true
        panel.layer?.cornerRadius = 10

        let title = NSTextField(labelWithString: "GI Comparison / Ground Truth")
        title.font = .boldSystemFont(ofSize: 14)

        let renderLabel = NSTextField(labelWithString: "Renderer")
        renderLabel.textColor = .secondaryLabelColor
        let outdoorLightEnabled = CommandLine.arguments.contains("--outdoor-light")
        let outdoorLightLabel = NSTextField(wrappingLabelWithString:
            outdoorLightEnabled
                ? "Outdoor key: ON  (−Z → +Z)"
                : "Outdoor key: OFF  (use --outdoor-light)")
        outdoorLightLabel.font = .systemFont(ofSize: 9.5)
        outdoorLightLabel.textColor = .secondaryLabelColor
        outdoorLightLabel.maximumNumberOfLines = 2
        viewSideControl = NSSegmentedControl(
            labels: ["Front interior", "Back exterior"], trackingMode: .selectOne,
            target: self, action: #selector(viewSideChanged))
        renderPopup = NSPopUpButton(frame: .zero, pullsDown: false)
        renderPopup.addItems(withTitles: ["Realtime GI Comparison", "Path Tracing Ground Truth"])
        renderPopup.target = self
        renderPopup.action = #selector(renderModeChanged)

        antiLeakButton = NSButton(checkboxWithTitle: "Realtime GI reconstruction", target: self,
                                  action: #selector(antiLeakChanged))
        offsetSourceControl = NSSegmentedControl(
            labels: ["Offset", "MLP", "DDGI", "Surfel"], trackingMode: .selectOne,
            target: self, action: #selector(offsetSourceChanged))
        offsetSourceControl.selectedSegment = 0
        probeButton = NSButton(checkboxWithTitle: "Show probe positions", target: self,
                               action: #selector(probeVisibilityChanged))
        surfelButton = NSButton(checkboxWithTitle: "Show Surfel cache", target: self,
                                action: #selector(surfelVisibilityChanged))
        surfelDebugControl = NSSegmentedControl(
            labels: ["Raw", "Filtered", "Cell IDs"], trackingMode: .selectOne,
            target: self, action: #selector(surfelDebugModeChanged))
        surfelDebugControl.selectedSegment = 0
        probeSizeLabel = NSTextField(labelWithString: "Probe sphere radius: 0.075")
        probeSizeLabel.font = .systemFont(ofSize: 10)
        probeSizeLabel.textColor = .secondaryLabelColor
        probeSizeSlider = NSSlider(value: Double(renderer.probeDebugRadius),
                                   minValue: 0.035, maxValue: 0.16,
                                   target: self, action: #selector(probeSizeChanged))
        probeSizeSlider.isContinuous = true
        let probeLegend = NSTextField(wrappingLabelWithString:
            "8×8×8 probes • L1 SH (4 RGB coefficients)\n" +
            "Bounds: xz ±1.25, y −0.25…2.25\n" +
            "Sphere surface: directional SH radiance\n" +
            "Cyan rim: outside room   Magenta: invalid")
        probeLegend.font = .systemFont(ofSize: 9.5)
        probeLegend.textColor = .secondaryLabelColor
        probeLegend.maximumNumberOfLines = 4
        let resetButton = NSButton(title: "Reset path-trace accumulation", target: self,
                                   action: #selector(resetPathTracing))
        resetButton.bezelStyle = .rounded

        statsLabel = NSTextField(wrappingLabelWithString: "")
        statsLabel.font = .monospacedSystemFont(ofSize: 10, weight: .regular)
        statsLabel.textColor = .secondaryLabelColor
        statsLabel.maximumNumberOfLines = 5

        let hint = NSTextField(wrappingLabelWithString:
            "Mouse: orbit / zoom    Keys: 1 naive, 2 offset, 3 MLP, D DDGI, S Surfel, 4 GT, P probes, F surfels, O view")
        hint.font = .systemFont(ofSize: 9)
        hint.textColor = .tertiaryLabelColor
        hint.maximumNumberOfLines = 2

        let stack = NSStackView(views: [title, renderLabel, renderPopup,
                                        outdoorLightLabel, viewSideControl,
                                        antiLeakButton, offsetSourceControl,
                                        probeButton, surfelButton, surfelDebugControl,
                                        probeSizeLabel, probeSizeSlider,
                                        probeLegend, resetButton,
                                        statsLabel, hint])
        stack.translatesAutoresizingMaskIntoConstraints = false
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 8
        stack.setCustomSpacing(3, after: renderLabel)
        renderPopup.widthAnchor.constraint(equalToConstant: 244).isActive = true
        outdoorLightLabel.widthAnchor.constraint(equalToConstant: 244).isActive = true
        viewSideControl.widthAnchor.constraint(equalToConstant: 244).isActive = true
        offsetSourceControl.widthAnchor.constraint(equalToConstant: 244).isActive = true
        surfelDebugControl.widthAnchor.constraint(equalToConstant: 244).isActive = true
        probeSizeSlider.widthAnchor.constraint(equalToConstant: 244).isActive = true
        resetButton.widthAnchor.constraint(equalToConstant: 244).isActive = true
        probeLegend.widthAnchor.constraint(equalToConstant: 244).isActive = true
        statsLabel.widthAnchor.constraint(equalToConstant: 244).isActive = true
        hint.widthAnchor.constraint(equalToConstant: 244).isActive = true

        panel.addSubview(stack)
        addSubview(panel)
        NSLayoutConstraint.activate([
            panel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 16),
            panel.topAnchor.constraint(equalTo: topAnchor, constant: 16),
            panel.widthAnchor.constraint(equalToConstant: 272),
            stack.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 14),
            stack.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -14),
            stack.topAnchor.constraint(equalTo: panel.topAnchor, constant: 14),
            stack.bottomAnchor.constraint(equalTo: panel.bottomAnchor, constant: -14)
        ])
        syncControls()
        refreshTitle()
    }

    @objc private func renderModeChanged() {
        renderer.groundTruthEnabled = renderPopup.indexOfSelectedItem == 1
        syncControls()
    }

    @objc private func viewSideChanged() {
        renderer.yaw = viewSideControl.selectedSegment == 1 ? Float.pi : 0
        renderer.pitch = -0.03
        syncControls()
    }

    @objc private func antiLeakChanged() {
        renderer.antiLeakEnabled = antiLeakButton.state == .on
        syncControls()
    }

    @objc private func offsetSourceChanged() {
        switch offsetSourceControl.selectedSegment {
        case 0: renderer.offsetSource = .analyticOffset
        case 1: renderer.offsetSource = .mlpOffset
        case 2: renderer.offsetSource = .ddgiVisibility
        default: renderer.offsetSource = .surfelGI
        }
    }

    @objc private func probeVisibilityChanged() {
        renderer.showProbes = probeButton.state == .on
    }

    @objc private func surfelVisibilityChanged() {
        if CommandLine.arguments.contains("--show-surfels") ||
            CommandLine.arguments.contains("--surfel-debug-filtered") ||
            CommandLine.arguments.contains("--surfel-debug-cells") {
            renderer.showSurfels = true
            surfelButton.state = .on
            return
        }
        renderer.showSurfels = surfelButton.state == .on
        syncControls()
    }

    @objc private func surfelDebugModeChanged() {
        if CommandLine.arguments.contains("--surfel-debug-cells") {
            renderer.surfelDebugMode = .worldCellID
            surfelDebugControl.selectedSegment = 2
            return
        }
        if CommandLine.arguments.contains("--surfel-debug-filtered") {
            renderer.surfelDebugMode = .filteredIrradiance
            surfelDebugControl.selectedSegment = 1
            return
        }
        renderer.surfelDebugMode = SurfelDebugMode(
            rawValue: UInt32(surfelDebugControl.selectedSegment)) ?? .rawIrradiance
    }

    private func applySurfelDebugLaunchOverrides() {
        if CommandLine.arguments.contains("--show-surfels") {
            renderer.showSurfels = true
        }
        if CommandLine.arguments.contains("--surfel-debug-filtered") {
            renderer.showSurfels = true
            renderer.surfelDebugMode = .filteredIrradiance
        }
        if CommandLine.arguments.contains("--surfel-debug-cells") {
            renderer.showSurfels = true
            renderer.surfelDebugMode = .worldCellID
        }
        if CommandLine.arguments.contains("--show-surfels") ||
            CommandLine.arguments.contains("--surfel-debug-filtered") ||
            CommandLine.arguments.contains("--surfel-debug-cells") {
            print("[GIBS debug] show=\(renderer.showSurfels), mode=\(renderer.surfelDebugMode.rawValue)")
        }
    }

    @objc private func probeSizeChanged() {
        renderer.probeDebugRadius = Float(probeSizeSlider.doubleValue)
        probeSizeLabel.stringValue = String(
            format: "Probe sphere radius: %.3f", renderer.probeDebugRadius)
    }

    @objc private func resetPathTracing() {
        renderer.resetPathTracing()
    }

    private func syncControls() {
        renderPopup?.selectItem(at: renderer.groundTruthEnabled ? 1 : 0)
        viewSideControl?.selectedSegment = cos(renderer.yaw) < 0 ? 1 : 0
        antiLeakButton?.state = renderer.antiLeakEnabled ? .on : .off
        switch renderer.offsetSource {
        case .analyticOffset, .naive: offsetSourceControl?.selectedSegment = 0
        case .mlpOffset: offsetSourceControl?.selectedSegment = 1
        case .ddgiVisibility: offsetSourceControl?.selectedSegment = 2
        case .surfelGI: offsetSourceControl?.selectedSegment = 3
        }
        probeButton?.state = renderer.showProbes ? .on : .off
        surfelButton?.state = renderer.showSurfels ? .on : .off
        surfelDebugControl?.selectedSegment = Int(renderer.surfelDebugMode.rawValue)
        probeSizeSlider?.doubleValue = Double(renderer.probeDebugRadius)
        probeSizeLabel?.stringValue = String(
            format: "Probe sphere radius: %.3f", renderer.probeDebugRadius)
        antiLeakButton?.isEnabled = !renderer.groundTruthEnabled
        offsetSourceControl?.isEnabled = !renderer.groundTruthEnabled && renderer.antiLeakEnabled
        surfelButton?.isEnabled = !renderer.groundTruthEnabled &&
                                  renderer.runtimeMode == .surfelGI
        surfelDebugControl?.isEnabled = surfelButton?.isEnabled == true &&
                                        renderer.showSurfels
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var window: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let frame = NSRect(x: 0, y: 0, width: 1100, height: 780)
        let window = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false)
        window.center()
        window.minSize = NSSize(width: 720, height: 540)
        window.delegate = self
        window.contentView = CornellDemoView(frame: frame, device: MTLCreateSystemDefaultDevice())
        window.makeKeyAndOrderFront(nil)
        self.window = window
        NSApp.activate(ignoringOtherApps: true)
    }

    func windowWillClose(_ notification: Notification) {
        NSApp.terminate(nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
