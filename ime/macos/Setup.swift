import AppKit
import ApplicationServices
import Carbon
import Darwin
import Foundation

/// What the native v1.0 app does besides typing: the command-line modes used
/// by the installer, the uninstaller, and native diagnostics (see main.swift).
/// There is no Python runtime, Unix socket, or background LaunchAgent daemon.
enum Setup {
    private static let lsregisterPath =
        "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
    private static let systemBundlePath = "/Library/Input Methods/Zhiyin.app"
    private static let legacyLaunchAgentPath = "/Library/LaunchAgents/org.zhiyin.engine.app.plist"
    private static let intlModDatePasteboard = "AppleIntlFileCacheModificationDatePasteboard"

    private static func log(_ message: String) {
        print(message)
        NSLog("知音 setup: %@", message)
    }

    /// The input sources of this bundle (the input method, and its modes if
    /// it had any): those the user has enabled, or with `all` every
    /// registered one.
    private static func inputSources(_ bundleID: String, all: Bool) -> [TISInputSource] {
        let filter = [kTISPropertyBundleID as String: bundleID] as CFDictionary
        guard let list = TISCreateInputSourceList(filter, all)?.takeRetainedValue()
            as? [TISInputSource] else { return [] }
        return list
    }

    private static func property(_ source: TISInputSource, _ key: CFString) -> AnyObject? {
        guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue()
    }

    /// Ensures Launch Services points `bundleID` at this bundle (and, when
    /// running from `/Library/Input Methods/Zhiyin.app`, unregisters any stale
    /// build directories so `open -g` and `imklaunchagent` never collide with
    /// an unsigned checkout build).
    private static func syncLaunchServices(bundleURL: URL, bundleID: String) {
        let targetPath = bundleURL.standardizedFileURL.path
        if targetPath == systemBundlePath {
            for url in NSWorkspace.shared.urlsForApplications(withBundleIdentifier: bundleID) {
                let otherPath = url.standardizedFileURL.path
                if otherPath != targetPath {
                    _ = run(lsregisterPath, ["-u", otherPath])
                    log("unregistered stale bundle path from Launch Services: \(otherPath)")
                }
            }
        }
        if FileManager.default.isExecutableFile(atPath: lsregisterPath) {
            _ = run(lsregisterPath, ["-f", "-R", "-trusted", targetPath])
        }
    }

    /// Clears HIToolbox's pasteboard modification-date cache
    /// (`AppleIntlFileCacheModificationDatePasteboard` in the user's `pboard`,
    /// which `loginwindow` on macOS 26 fails to update across user sessions)
    /// and deletes per-user `com.apple.IntlDataCache*` files before any `TIS*`
    /// call initializes HIToolbox's in-process table.
    private static func clearInputSourceCaches(quitKeyboardSettings: Bool) {
        let uid = String(getuid())
        if quitKeyboardSettings {
            let kbRunning = !NSRunningApplication
                .runningApplications(withBundleIdentifier: "com.apple.Keyboard-Settings.extension")
                .isEmpty || run("/usr/bin/pgrep", ["-u", uid, "-x", "KeyboardSettings"]) == 0
            if kbRunning {
                for app in NSRunningApplication.runningApplications(
                    withBundleIdentifier: "com.apple.systempreferences"
                ) {
                    _ = app.terminate()
                }
                for _ in 0..<15 {
                    if NSRunningApplication
                        .runningApplications(withBundleIdentifier: "com.apple.systempreferences")
                        .isEmpty {
                        break
                    }
                    Thread.sleep(forTimeInterval: 0.1)
                }
                _ = run("/usr/bin/pkill", ["-u", uid, "-x", "KeyboardSettings"])
            }
        }

        var pasteboard: Pasteboard?
        if PasteboardCreate(intlModDatePasteboard as CFString, &pasteboard) == noErr,
           let pasteboard = pasteboard {
            _ = PasteboardClear(pasteboard)
            _ = PasteboardSynchronize(pasteboard)
        }

        var buf = [CChar](repeating: 0, count: Int(PATH_MAX))
        let len = confstr(_CS_DARWIN_USER_CACHE_DIR, &buf, buf.count)
        guard len > 0 else { return }
        let cacheDir = String(cString: buf)
        let fm = FileManager.default
        let rootURL = URL(fileURLWithPath: cacheDir, isDirectory: true)
        guard let topEntries = try? fm.contentsOfDirectory(
            at: rootURL, includingPropertiesForKeys: [.isDirectoryKey], options: []
        ) else { return }

        var removed = 0
        for entry in topEntries {
            if entry.lastPathComponent.hasPrefix("com.apple.IntlDataCache") {
                if (try? fm.removeItem(at: entry)) != nil { removed += 1 }
                continue
            }
            let isDir = (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            if isDir, let subEntries = try? fm.contentsOfDirectory(
                at: entry, includingPropertiesForKeys: nil, options: []
            ) {
                for sub in subEntries where sub.lastPathComponent.hasPrefix("com.apple.IntlDataCache") {
                    if (try? fm.removeItem(at: sub)) != nil { removed += 1 }
                }
            }
        }
        log("refreshed IntlDataCache (removed \(removed) cached files and cleared pasteboard timestamp)")
    }

    /// Restarts the user's IMK launcher, menu-bar input menu, Ctrl-Space
    /// switcher and cursor indicator (all managed by launchd and relaunched
    /// automatically) so `imklaunchagent` drops any stale bundle CDHash / Mach
    /// port from before an upgrade (especially `brew upgrade --cask zhiyin`,
    /// which removes and recreates `/Library/Input Methods/Zhiyin.app`) and
    /// the UI agents load the freshly rebuilt `IntlDataCache.le.kbdx`.
    private static func restartInputSourceUI() {
        let uid = String(getuid())
        for proc in ["imklaunchagent", "TextInputMenuAgent", "TextInputSwitcher", "CursorUIViewService"] {
            _ = run("/usr/bin/pkill", ["-u", uid, "-x", proc])
        }
    }

    /// Waits until `installd` finishes touching and registering the installed
    /// bundle after `postinstall` returns (without waiting for the user to
    /// close the `Installer.app` summary window).
    private static func waitForInstallDaemon(maxSeconds: TimeInterval = 12) {
        Thread.sleep(forTimeInterval: 3.0)
        let deadline = Date().addingTimeInterval(maxSeconds)
        while Date() < deadline {
            let monitorBusy = run("/usr/bin/pgrep", ["-x", "install_monitor"]) == 0
            let scriptBusy = run("/usr/bin/pgrep", ["-x", "package_script_service"]) == 0
            if !monitorBusy && !scriptBusy { break }
            Thread.sleep(forTimeInterval: 0.5)
        }
    }

    /// `Zhiyin --register`: refreshes Launch Services and HIToolbox input-source
    /// caches, registers the bundle with TIS, restarts the input-menu UI
    /// agents, and enables 知音 if the user does not have it enabled yet.
    /// On an upgrade where 知音 is already enabled, `TISEnableInputSource` is
    /// skipped so System Settings does not pop up.
    static func register() -> Int32 {
        let bundle = Bundle.main
        guard let bundleID = bundle.bundleIdentifier else {
            log("no bundle identifier")
            return 1
        }

        syncLaunchServices(bundleURL: bundle.bundleURL, bundleID: bundleID)
        clearInputSourceCaches(quitKeyboardSettings: true)

        var status = TISRegisterInputSource(bundle.bundleURL as CFURL)
        log("TISRegisterInputSource(\(bundle.bundlePath)): \(status)")
        var sources = inputSources(bundleID, all: true)
        if status != noErr || sources.isEmpty {
            Thread.sleep(forTimeInterval: 2.0)
            syncLaunchServices(bundleURL: bundle.bundleURL, bundleID: bundleID)
            clearInputSourceCaches(quitKeyboardSettings: false)
            status = TISRegisterInputSource(bundle.bundleURL as CFURL)
            log("TISRegisterInputSource retry(\(bundle.bundlePath)): \(status)")
            sources = inputSources(bundleID, all: true)
        }

        // Restart TextInputMenuAgent and TextInputSwitcher *after* TIS has
        // written the new IntlDataCache.le.kbdx and pasteboard timestamp, so
        // their in-memory catalog already contains 知音 before the user enables
        // or switches to it.
        restartInputSourceUI()

        if !inputSources(bundleID, all: false).isEmpty {
            log("\(bundleID) is already among the enabled input sources")
            return 0
        }
        if status != noErr || sources.isEmpty {
            log("no input source of \(bundleID) is registered yet: opening Keyboard Settings")
            _ = run("/usr/bin/open", ["x-apple.systempreferences:com.apple.Keyboard-Settings.extension"])
            return 1
        }

        var failed = false
        for source in sources {
            let id = property(source, kTISPropertyInputSourceID) as? String ?? "?"
            let capable = property(source, kTISPropertyInputSourceIsEnableCapable) as? Bool ?? false
            if !capable {
                log("\(id): cannot be enabled on its own")
                continue
            }
            let result = TISEnableInputSource(source)
            log("TISEnableInputSource(\(id)): \(result)")
            failed = failed || result != noErr
        }

        // On macOS 14-15 TISEnableInputSource enables 知音 immediately; on
        // macOS 26+ it opens System Settings (KeyboardSettings) to ask for
        // confirmation. If neither happened within 1.5 s, open Keyboard
        // Settings directly so the user can add 知音 right away.
        Thread.sleep(forTimeInterval: 1.5)
        if !inputSources(bundleID, all: false).isEmpty {
            restartInputSourceUI()
        } else if NSRunningApplication
            .runningApplications(withBundleIdentifier: "com.apple.systempreferences")
            .isEmpty {
            _ = run("/usr/bin/open", ["x-apple.systempreferences:com.apple.Keyboard-Settings.extension"])
        }
        return failed ? 1 : 0
    }

    /// Launches `Zhiyin.app` via Launch Services *after* this `--register-later`
    /// CLI process exits. Calling `open -g` synchronously while this process is
    /// still alive fails with `NSOSStatusErrorDomain Code=-600 (procNotFound)`
    /// because Carbon TIS checked this short-lived CLI process in as the active
    /// instance of `org.zhiyin.inputmethod.Zhiyin`.
    private static func startInputMethodAfterExit(bundlePath: String) {
        let uid = String(getuid())
        let script = """
        for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
          /usr/bin/pgrep -u "$2" -x Zhiyin >/dev/null 2>&1 || break
          sleep 0.2
        done
        sleep 0.3
        /usr/bin/pgrep -u "$2" -x Zhiyin >/dev/null 2>&1 || /usr/bin/open -g "$1"
        """
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", script, "--", bundlePath, uid]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            log("could not schedule open -g \(bundlePath): \(error.localizedDescription)")
        }
    }

    /// `Zhiyin --register-later`: the one-shot launchd job `postinstall`
    /// starts in the user's login session (`org.zhiyin.register`). Waits for
    /// `installd` to finish, refreshes input-source caches and registers 知音
    /// once, then spawns a background starter that launches the IMK server as
    /// soon as this helper process exits.
    static func registerLater() -> Int32 {
        waitForInstallDaemon()
        let status = register()
        startInputMethodAfterExit(bundlePath: Bundle.main.bundlePath)
        return status
    }

    /// Runs a program and waits for it; its exit status, or 1 if it could
    /// not be started.
    private static func run(_ path: String, _ arguments: [String]) -> Int32 {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = arguments
        do {
            try process.run()
        } catch {
            log("\(path): \(error.localizedDescription)")
            return 1
        }
        process.waitUntilExit()
        return process.terminationStatus
    }

    /// `Zhiyin --unregister`, run by release/uninstall.sh as the user:
    /// disables the input sources and clears the pasteboard timestamp cache.
    static func unregister() -> Int32 {
        if let bundleID = Bundle.main.bundleIdentifier {
            for source in inputSources(bundleID, all: true) {
                let id = property(source, kTISPropertyInputSourceID) as? String ?? "?"
                log("TISDisableInputSource(\(id)): \(TISDisableInputSource(source))")
            }
        }
        var pasteboard: Pasteboard?
        if PasteboardCreate(intlModDatePasteboard as CFString, &pasteboard) == noErr,
           let pasteboard = pasteboard {
            _ = PasteboardClear(pasteboard)
            _ = PasteboardSynchronize(pasteboard)
        }
        return 0
    }

    /// `Zhiyin --status`: prints native runtime configuration, C-ABI version,
    /// resolved asset paths, TIS registration state, and checks for any
    /// obsolete 0.7.x LaunchAgent plist. Returns 0 when the C-ABI matches.
    static func status() -> Int32 {
        let bundle = Bundle.main
        let version = (bundle.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "unknown"
        let runtimeAPI = zy_api_version()
        let expectedAPI = UInt32(ZY_API_VERSION)
        let paths = NativeEnginePaths.resolve(bundle: bundle)
        let fm = FileManager.default

        func mark(_ path: String?) -> String {
            guard let path = path else { return "none" }
            return fm.fileExists(atPath: path) ? path : "\(path) (missing)"
        }

        print("Zhiyin \(version) (native single-process, zero Python)")
        print("  bundle:       \(bundle.bundlePath)")
        print("  c-abi:        v\(runtimeAPI) (expected v\(expectedAPI))")
        print("  backend:      \(paths.disableLM ? "disabled (ZHIYIN_NO_LM)" : paths.backendDescription)")
        print("  low_memory:   \(paths.lowMemoryMode ? "yes" : "no")")
        print("  data_dir:     \(mark(paths.dataDir))")
        print("  lexicon_mmap: \(mark(paths.lexiconMmap))")
        print("  ngram_mmap:   \(mark(paths.ngramMmap))")
        print("  gguf:         \(mark(paths.ggufPath))")
        print("  ple:          \(mark(paths.plePath))")
        print("  tokenizer:    \(mark(paths.tokenizerPath))")
        print("  v03_dir:      \(mark(paths.v03Dir))")
        print("  builtin_packs:\(paths.builtinPacksDir.map { " \(mark($0))" } ?? " none")")
        let personalDesc = paths.personalPathExplicit
            ? mark(paths.personalPath)
            : "\(mark(paths.personalPath)) (auto via config.json)"
        print("  personal:     \(personalDesc)")
        print("  config:       \(mark(paths.configPath))")

        if let bundleID = bundle.bundleIdentifier {
            let registered = !inputSources(bundleID, all: true).isEmpty
            let enabled = !inputSources(bundleID, all: false).isEmpty
            print("  input_source: registered=\(registered), enabled=\(enabled)")
        }

        if fm.fileExists(atPath: legacyLaunchAgentPath) {
            print("  warning:      obsolete 0.7.x LaunchAgent found at \(legacyLaunchAgentPath)")
        }
        return runtimeAPI == expectedAPI ? 0 : 1
    }
}
