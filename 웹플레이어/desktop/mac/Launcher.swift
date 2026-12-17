import Cocoa

final class Launcher: NSObject, NSApplicationDelegate {
    let server = Process()
    var address: URL?
    var quitting = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        let app = NSMenu()
        let rootItem = NSMenuItem()
        menu.addItem(rootItem)
        rootItem.submenu = app
        let item = app.addItem(withTitle: "플레이어 열기", action: #selector(showPlayer), keyEquivalent: "o")
        item.target = self
        app.addItem(withTitle: "LUMI 종료", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        NSApp.mainMenu = menu
        NSApp.dockTile.badgeLabel = "준비 중"
        let root = Bundle.main.resourceURL!
        let pipe = Pipe()
        server.executableURL = root.appendingPathComponent("python/bin/python3.12")
        server.arguments = ["-I", "-B", "-u", root.appendingPathComponent("launch.py").path]
        server.standardOutput = pipe
        server.terminationHandler = { _ in
            DispatchQueue.main.async { if !self.quitting { self.failed() } }
        }
        do {
            try server.run()
        } catch { failed(); return }
        DispatchQueue.global().async {
            let data = pipe.fileHandleForReading.availableData
            guard let string = String(data: data, encoding: .utf8),
                  let url = URL(string: string.trimmingCharacters(in: .whitespacesAndNewlines)),
                  url.scheme == "http", url.host == "127.0.0.1", url.port != nil else { return }
            DispatchQueue.main.async {
                self.address = url
                NSApp.dockTile.badgeLabel = nil
                if CommandLine.arguments.contains("--check-launch") {
                    print(url.absoluteString)
                    fflush(stdout)
                    DispatchQueue.global().async {
                        _ = readLine()
                        DispatchQueue.main.async { NSApp.terminate(nil) }
                    }
                } else { self.showPlayer() }
            }
        }
    }
    @objc func showPlayer() {
        if let url = address { NSWorkspace.shared.open(url) }
    }
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showPlayer()
        return true
    }
    func failed() {
        if CommandLine.arguments.contains("--check-launch") { exit(1) }
        let alert = NSAlert()
        alert.messageText = "LUMI를 실행할 수 없습니다."
        alert.informativeText = "다른 LUMI가 실행 중인지 확인해 주세요.\n로그 위치  ~/Library/Application Support/LUMI/"
        alert.runModal()
        NSApp.terminate(nil)
    }
    func applicationWillTerminate(_ notification: Notification) {
        quitting = true
        if server.isRunning { server.terminate(); server.waitUntilExit() }
    }
}

let application = NSApplication.shared
let launcher = Launcher()
application.delegate = launcher
application.setActivationPolicy(.regular)
application.run()
