import Cocoa
import Foundation

/// Update checker against GitHub Releases (`releases/latest`).
/// Contacts GitHub only when the user explicitly clicks the menu item, or has
/// opted into "每日自動檢查更新" (off by default). Never calls `NSAlert.runModal()`
/// (which could block an `LSBackgroundOnly` input method's main thread); instead
/// it opens the browser directly when a new version is found and uses a brief
/// non-activating toast panel for up-to-date / error feedback.
enum UpdateChecker {
    struct ReleaseInfo {
        let version: String
        let pageURL: URL
        let pkgURL: URL?
    }

    private static let latestAPI = URL(string: "https://api.github.com/repos/mtmatt/zhiyin/releases/latest")!
    private static let releasesPage = URL(string: "https://github.com/mtmatt/zhiyin/releases")!
    private static let checkInterval: TimeInterval = 24 * 60 * 60
    private static let lastCheckKey = "lastUpdateCheckTime"
    /// Written directly by InputController's menu toggle (opt-in, default false).
    static let autoCheckKey = "autoCheckUpdates"

    private static var isChecking = false
    private static var pendingInteractive = false
    /// Populated when a check discovers a version newer than `currentVersion`.
    private(set) static var availableUpdate: ReleaseInfo?
    /// Brief non-activating toast panel shown for manual check feedback.
    private static var toastPanel: NSPanel?
    private static var toastSerial = 0

    static var currentVersion: String {
        (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "0.0.0"
    }

    static var autoCheckEnabled: Bool {
        UserDefaults.standard.bool(forKey: autoCheckKey)
    }

    /// Triggered by clicking the menu item. If a newer version was already
    /// discovered in the background, opens the download immediately without
    /// re-fetching; otherwise queries GitHub and acts on the result.
    static func handleMenuClick() {
        DispatchQueue.main.async {
            if let avail = availableUpdate {
                NSWorkspace.shared.open(avail.pkgURL ?? avail.pageURL)
                return
            }
            runCheck(interactive: true)
        }
    }

    /// Silent background check at most once every 24h when the user opted in.
    /// Records `availableUpdate` for the input menu without interrupting typing.
    static func checkInBackgroundIfDue() {
        runCheck(interactive: false)
    }

    /// Single main-queue entry point for both manual and background checks so
    /// gating (`autoCheckEnabled`, 24h window, `isChecking`) is atomic.
    private static func runCheck(interactive: Bool) {
        DispatchQueue.main.async {
            if !interactive {
                guard autoCheckEnabled else { return }
                let now = Date().timeIntervalSince1970
                let last = UserDefaults.standard.double(forKey: lastCheckKey)
                guard now - last >= checkInterval else { return }
            }
            if isChecking {
                if interactive { pendingInteractive = true }
                return
            }
            isChecking = true
            pendingInteractive = interactive
            // Record the attempt timestamp up front (also rate-limits retries
            // after transient network failures to once per 24h).
            UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: lastCheckKey)

            fetchLatest { result in
                DispatchQueue.main.async {
                    isChecking = false
                    let interactiveNow = pendingInteractive
                    pendingInteractive = false
                    if case .success(let info) = result {
                        availableUpdate = isNewer(info.version, than: currentVersion) ? info : nil
                    }
                    if interactiveNow {
                        presentNonBlocking(result)
                    }
                }
            }
        }
    }

    private enum CheckError: Error {
        case network(String)
        case badResponse(String)
    }

    private static func fetchLatest(completion: @escaping (Result<ReleaseInfo, CheckError>) -> Void) {
        var req = URLRequest(url: latestAPI, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10)
        req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        req.setValue("Zhiyin/\(currentVersion)", forHTTPHeaderField: "User-Agent")

        URLSession.shared.dataTask(with: req) { data, response, error in
            if let error = error {
                completion(.failure(.network(error.localizedDescription)))
                return
            }
            if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                completion(.failure(.badResponse("HTTP \(http.statusCode)")))
                return
            }
            guard let data = data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let tag = json["tag_name"] as? String else {
                completion(.failure(.badResponse("無法解析版本資訊")))
                return
            }
            let version = (tag.hasPrefix("v") || tag.hasPrefix("V")) ? String(tag.dropFirst()) : tag
            let pageURL = (json["html_url"] as? String).flatMap(URL.init(string:)) ?? releasesPage
            var pkgURL: URL? = nil
            if let assets = json["assets"] as? [[String: Any]] {
                for asset in assets {
                    if let name = asset["name"] as? String, name.hasSuffix(".pkg"),
                       let raw = asset["browser_download_url"] as? String,
                       let url = URL(string: raw),
                       isAllowedDownloadURL(url) {
                        pkgURL = url
                        break
                    }
                }
            }
            let safePage = isAllowedDownloadURL(pageURL) ? pageURL : releasesPage
            completion(.success(ReleaseInfo(version: version, pageURL: safePage, pkgURL: pkgURL)))
        }.resume()
    }

    private static func isAllowedDownloadURL(_ url: URL) -> Bool {
        guard url.scheme == "https", let host = url.host?.lowercased() else { return false }
        return host == "github.com" || host.hasSuffix(".github.com") || host.hasSuffix(".githubusercontent.com")
    }

    /// Compares dotted numeric release versions (e.g. "0.1.4" vs "0.1.10").
    /// Assumes `releases/latest` returns stable numeric tags (no prerelease suffixes).
    static func isNewer(_ candidate: String, than current: String) -> Bool {
        let a = candidate.split(separator: ".").map { Int($0) ?? 0 }
        let b = current.split(separator: ".").map { Int($0) ?? 0 }
        let count = max(a.count, b.count)
        for i in 0..<count {
            let va = i < a.count ? a[i] : 0
            let vb = i < b.count ? b[i] : 0
            if va != vb { return va > vb }
        }
        return false
    }

    private static func presentNonBlocking(_ result: Result<ReleaseInfo, CheckError>) {
        switch result {
        case .success(let info):
            if isNewer(info.version, than: currentVersion) {
                showToast("發現新版知音 \(info.version)，正在開啟下載頁面…")
                NSWorkspace.shared.open(info.pageURL)
            } else {
                showToast("知音已是最新版本（\(currentVersion)）")
            }
        case .failure(let err):
            let detail: String
            switch err {
            case .network(let msg): detail = msg
            case .badResponse(let msg): detail = msg
            }
            showToast("無法檢查更新（\(detail)）")
        }
    }

    /// Displays a brief non-activating HUD near the top-right of the main screen
    /// so feedback never steals focus or blocks IME key events.
    private static func showToast(_ message: String) {
        let label = NSTextField(labelWithString: message)
        label.font = NSFont.systemFont(ofSize: 13, weight: .medium)
        label.textColor = .labelColor
        label.sizeToFit()

        let padX: CGFloat = 14
        let padY: CGFloat = 9
        let size = NSSize(width: label.frame.width + padX * 2, height: label.frame.height + padY * 2)
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1200, height: 800)
        let origin = NSPoint(x: screenFrame.maxX - size.width - 16, y: screenFrame.maxY - size.height - 12)

        let panel = toastPanel ?? {
            let p = NSPanel(
                contentRect: NSRect(origin: origin, size: size),
                styleMask: [.borderless, .nonactivatingPanel],
                backing: .buffered,
                defer: false
            )
            p.level = .statusBar
            p.isOpaque = false
            p.backgroundColor = .clear
            p.hasShadow = true
            p.ignoresMouseEvents = true
            p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            toastPanel = p
            return p
        }()

        let bg = NSVisualEffectView(frame: NSRect(origin: .zero, size: size))
        bg.material = .hudWindow
        bg.blendingMode = .behindWindow
        bg.state = .active
        bg.wantsLayer = true
        bg.layer?.cornerRadius = 8
        bg.layer?.masksToBounds = true
        label.frame.origin = NSPoint(x: padX, y: padY)
        bg.addSubview(label)

        panel.setFrame(NSRect(origin: origin, size: size), display: true)
        panel.contentView = bg
        panel.orderFrontRegardless()

        toastSerial += 1
        let mine = toastSerial
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.8) {
            if toastSerial == mine { panel.orderOut(nil) }
        }
    }
}
