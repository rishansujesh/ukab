import AppKit
import WebKit

private struct Configuration: Decodable {
    let projectPath: String
    let pythonPath: String
    let dotenvPath: String?
}

private enum ServerAvailability {
    case ready
    case occupied
    case unreachable
}

@MainActor
@main
final class UKAB: NSObject, NSApplicationDelegate, WKNavigationDelegate {
    private let dashboard = URL(string: "http://127.0.0.1:8765/")!
    private let web = WKWebView()
    private let titleLabel = NSTextField(labelWithString: "Starting UKAB")
    private let detailLabel = NSTextField(wrappingLabelWithString: "Loading your local fight dashboard.")
    private let retry = NSButton(title: "Retry", target: nil, action: nil)
    private let revealLog = NSButton(title: "Show Backend Log", target: nil, action: nil)
    private let spinner = NSProgressIndicator()
    private var launchPanel: NSStackView!
    private var window: NSWindow!
    private var server: Process?
    private var boot: Task<Void, Never>?
    private var logHandle: FileHandle?
    private let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 1
        config.timeoutIntervalForResource = 2
        return URLSession(configuration: config)
    }()
    private var logURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/UKAB/backend.log")
    }

    static func main() {
        let delegate = UKAB()
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.delegate = delegate
        app.run()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        makeMenu()
        makeWindow()
        NSApplication.shared.activate(ignoringOtherApps: true)
        restart()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        boot?.cancel()
        if let server, server.isRunning {
            server.terminate()
        }
        try? logHandle?.close()
    }

    private func makeWindow() {
        let content = NSView()
        content.wantsLayer = true
        content.layer?.backgroundColor = NSColor(
            srgbRed: 0.067, green: 0.067, blue: 0.078, alpha: 1
        ).cgColor

        web.navigationDelegate = self
        web.translatesAutoresizingMaskIntoConstraints = false
        web.isHidden = true
        content.addSubview(web)

        titleLabel.font = .systemFont(ofSize: 28, weight: .bold)
        titleLabel.textColor = .white
        detailLabel.textColor = NSColor(white: 0.83, alpha: 1)
        detailLabel.alignment = .center
        detailLabel.preferredMaxLayoutWidth = 430
        spinner.style = .spinning
        spinner.controlSize = .small
        retry.target = self
        retry.action = #selector(restart)
        revealLog.target = self
        revealLog.action = #selector(showLog)
        let buttons = NSStackView(views: [retry, revealLog])
        buttons.spacing = 8
        launchPanel = NSStackView(views: [spinner, titleLabel, detailLabel, buttons])
        launchPanel.orientation = .vertical
        launchPanel.alignment = .centerX
        launchPanel.spacing = 13
        launchPanel.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(launchPanel)

        NSLayoutConstraint.activate([
            web.topAnchor.constraint(equalTo: content.topAnchor),
            web.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            web.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            launchPanel.centerXAnchor.constraint(equalTo: content.centerXAnchor),
            launchPanel.centerYAnchor.constraint(equalTo: content.centerYAnchor),
            launchPanel.widthAnchor.constraint(lessThanOrEqualTo: content.widthAnchor, constant: -48),
        ])

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1230, height: 850),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false
        )
        window.title = "UKAB"
        window.minSize = NSSize(width: 720, height: 510)
        window.tabbingMode = .disallowed
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = content
        window.setFrameAutosaveName("UKAB-Window")
        window.center()
        window.makeKeyAndOrderFront(nil)
    }

    private func makeMenu() {
        let main = NSMenu()
        let app = NSMenuItem()
        let edit = NSMenuItem()
        let view = NSMenuItem()
        main.addItem(app)
        main.addItem(edit)
        main.addItem(view)

        let appMenu = NSMenu(title: "UKAB")
        appMenu.addItem(withTitle: "About UKAB", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit UKAB", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        app.submenu = appMenu

        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        edit.submenu = editMenu

        let viewMenu = NSMenu(title: "View")
        let reload = NSMenuItem(title: "Reload Dashboard", action: #selector(reloadDashboard), keyEquivalent: "r")
        reload.target = self
        viewMenu.addItem(reload)
        view.submenu = viewMenu
        NSApplication.shared.mainMenu = main
    }

    @objc private func reloadDashboard() {
        if web.isHidden {
            restart()
        } else {
            web.reload()
        }
    }

    @objc private func showLog() {
        NSWorkspace.shared.activateFileViewerSelecting([logURL])
    }

    private func displayStartup() {
        web.isHidden = true
        launchPanel.isHidden = false
        titleLabel.stringValue = "Starting UKAB"
        detailLabel.stringValue = "Loading your local fight dashboard."
        retry.isHidden = true
        revealLog.isHidden = true
        spinner.isHidden = false
        spinner.startAnimation(nil)
    }

    private func showError(_ message: String) {
        web.isHidden = true
        launchPanel.isHidden = false
        titleLabel.stringValue = "UKAB couldn’t start"
        detailLabel.stringValue = message
        spinner.stopAnimation(nil)
        spinner.isHidden = true
        retry.isHidden = false
        revealLog.isHidden = !FileManager.default.fileExists(atPath: logURL.path)
    }

    @objc private func restart() {
        boot?.cancel()
        displayStartup()
        boot = Task { await startDashboard() }
    }

    private func startDashboard() async {
        switch await probe() {
        case .ready:
            if !Task.isCancelled { web.load(URLRequest(url: dashboard)) }
            return
        case .occupied:
            showError("Another service is using localhost port 8765. Close it and retry.")
            return
        case .unreachable:
            break
        }
        guard !Task.isCancelled else { return }

        do {
            if server?.isRunning != true {
                try spawnBackend()
            }
        } catch {
            showError(error.localizedDescription)
            return
        }

        for _ in 0..<72 {
            if Task.isCancelled { return }
            if await probe() == .ready {
                if !Task.isCancelled { web.load(URLRequest(url: dashboard)) }
                return
            }
            if server?.isRunning != true { break }
            do {
                try await Task.sleep(for: .milliseconds(250))
            } catch {
                return
            }
        }
        showError("The local dashboard didn’t respond. See the backend log for details.")
    }

    private func probe() async -> ServerAvailability {
        let endpoint = dashboard.appendingPathComponent("openapi.json")
        var request = URLRequest(url: endpoint, cachePolicy: .reloadIgnoringLocalCacheData)
        request.timeoutInterval = 1
        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse,
                  http.url == endpoint, http.statusCode == 200,
                  let schema = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let paths = schema["paths"] as? [String: Any],
                  paths["/api/dashboard"] != nil, paths["/api/model/update"] != nil else {
                return .occupied
            }
            return .ready
        } catch {
            return .unreachable
        }
    }

    private func spawnBackend() throws {
        guard let file = Bundle.main.url(forResource: "UKABConfiguration", withExtension: "plist") else {
            throw StartupError("Run the UKAB installer from the repository to configure this copy.")
        }
        let config = try PropertyListDecoder().decode(Configuration.self, from: Data(contentsOf: file))
        guard FileManager.default.isExecutableFile(atPath: config.pythonPath) else {
            throw StartupError("UKAB’s Python environment moved or is missing. Run the installer again.")
        }

        try FileManager.default.createDirectory(at: logURL.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: logURL.path) {
            try Data().write(to: logURL, options: .withoutOverwriting)
        }
        let log = try FileHandle(forWritingTo: logURL)
        try log.seekToEnd()
        try logHandle?.close()
        logHandle = log

        let process = Process()
        process.executableURL = URL(fileURLWithPath: config.pythonPath)
        process.currentDirectoryURL = URL(fileURLWithPath: config.projectPath, isDirectory: true)
        var arguments = [
            "-m", "uvicorn", "ukab.app.main:app", "--host", "127.0.0.1",
            "--port", "8765", "--no-access-log",
        ]
        if let path = config.dotenvPath {
            arguments += ["--env-file", path]
        }
        process.arguments = arguments
        process.standardOutput = log
        process.standardError = log
        try process.run()
        server = process
    }

    func webView(
        _ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.cancel)
            return
        }
        let local = url.scheme == dashboard.scheme && url.host == dashboard.host && url.port == dashboard.port
        decisionHandler(local ? .allow : .cancel)
        if !local && navigationAction.navigationType == .linkActivated && url.scheme == "https" {
            NSWorkspace.shared.open(url)
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        spinner.stopAnimation(nil)
        launchPanel.isHidden = true
        web.isHidden = false
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) {
        showError("The local dashboard connection closed. Retry to reconnect.")
    }
}

private struct StartupError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
