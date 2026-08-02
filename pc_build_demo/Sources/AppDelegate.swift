import AppKit

final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!

    func applicationDidFinishLaunching(_ notification: Notification) {
        let screenSize = NSScreen.main?.frame.size ?? CGSize(width: 1280, height: 720)
        let w: CGFloat = min(1280, screenSize.width * 0.8)
        let h: CGFloat = min(720, screenSize.height * 0.8)

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: w, height: h),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false
        )
        window.title = "PC Build Demo — 装机动画"
        window.center()

        let metalView = MetalView(frame: NSRect(x: 0, y: 0, width: w, height: h))
        metalView.autoresizingMask = [.width, .height]
        window.contentView = metalView
        window.makeKeyAndOrderFront(nil)

        NSApp.activate(ignoringOtherApps: true)
        print("""
        ╔══════════════════════════════════════════╗
        ║     PC Build Demo — 装机动画             ║
        ╠══════════════════════════════════════════╣
        ║  空格:  重新播放装机动画                  ║
        ║  P:     暂停 / 继续                      ║
        ║  鼠标:   旋转视角 (自动环绕可恢复)         ║
        ║  滚轮:   缩放                            ║
        ║  G/I/R/T/S: GTAO / SSGI / SSR / 光追 / 阴影  ║
        ║  100% 渲染 + 内置 TAA                      ║
        ╚══════════════════════════════════════════╝
        """)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
