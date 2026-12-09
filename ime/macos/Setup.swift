import Carbon
import Foundation

/// What the release build does besides typing: the command-line modes the
/// installer, the uninstaller and the login agent run (see main.swift). The
/// login agent itself, /Library/LaunchAgents/org.zhiyin.engine.app.plist,
/// is installed and removed by the package's scripts.
enum Setup {
    /// The input sources of this bundle (the input method, and its modes if
    /// it had any), including ones not enabled yet.
    private static func inputSources(_ bundleID: String) -> [TISInputSource] {
        let filter = [kTISPropertyBundleID as String: bundleID] as CFDictionary
        guard let list = TISCreateInputSourceList(filter, true)?.takeRetainedValue()
            as? [TISInputSource] else { return [] }
        return list
    }

    private static func property(_ source: TISInputSource, _ key: CFString) -> AnyObject? {
        guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue()
    }

    /// `Zhiyin --register`, run by the installer's postinstall as the user
    /// at the console: registers this bundle with the Text Input Sources
    /// system and enables its input sources, so 知音 is in the input menu
    /// without a visit to System Settings. A bundle macOS has not seen
    /// before (a first install, or a new location) is often not enabled
    /// until the user logs out and in: TISEnableInputSource then answers
    /// noErr and changes nothing, so this checks the result. Returns 0 when
    /// every input source is enabled, 2 when one is waiting for a new
    /// login, 1 on any other failure.
    static func register() -> Int32 {
        let bundle = Bundle.main
        guard let bundleID = bundle.bundleIdentifier else {
            print("no bundle identifier")
            return 1
        }
        let status = TISRegisterInputSource(bundle.bundleURL as CFURL)
        print("TISRegisterInputSource(\(bundle.bundlePath)): \(status)")
        if status != noErr { return 1 }
        let sources = inputSources(bundleID)
        if sources.isEmpty {
            print("no input source of \(bundleID) is registered yet: log out and back in")
            return 2
        }
        var failed = false
        for source in sources {
            let id = property(source, kTISPropertyInputSourceID) as? String ?? "?"
            let capable = property(source, kTISPropertyInputSourceIsEnableCapable) as? Bool ?? false
            let enabled = property(source, kTISPropertyInputSourceIsEnabled) as? Bool ?? false
            if enabled || !capable {
                print("\(id): \(enabled ? "already enabled" : "cannot be enabled on its own")")
                continue
            }
            let result = TISEnableInputSource(source)
            print("TISEnableInputSource(\(id)): \(result)")
            failed = failed || result != noErr
        }
        if failed { return 1 }
        // TIS applies changes asynchronously: a list read at once can still
        // show the old state, and replacing the app on disk (an upgrade) can
        // make it drop this bundle's sources a few seconds later. Watch for
        // about 6 s, registering and enabling again whenever they are gone,
        // and succeed only if the last four readings (2 s) were all good.
        var good = 0
        for _ in 0..<12 {
            Thread.sleep(forTimeInterval: 0.5)
            let now = inputSources(bundleID)
            if now.isEmpty {
                good = 0
                _ = TISRegisterInputSource(bundle.bundleURL as CFURL)
                inputSources(bundleID).forEach { _ = TISEnableInputSource($0) }
                continue
            }
            let waiting = now.filter {
                (property($0, kTISPropertyInputSourceIsEnableCapable) as? Bool ?? false)
                    && !(property($0, kTISPropertyInputSourceIsEnabled) as? Bool ?? false)
            }
            good = waiting.isEmpty ? good + 1 : 0
        }
        if good >= 4 { return 0 }
        print("not enabled yet: 知音 appears in the input menu after logging out and back in")
        return 2
    }

    /// `Zhiyin --unregister`, run by release/uninstall.sh as the user:
    /// disables the input sources.
    static func unregister() -> Int32 {
        if let bundleID = Bundle.main.bundleIdentifier {
            for source in inputSources(bundleID) {
                let id = property(source, kTISPropertyInputSourceID) as? String ?? "?"
                print("TISDisableInputSource(\(id)): \(TISDisableInputSource(source))")
            }
        }
        return 0
    }

    /// `Zhiyin --run-daemon`, the login agent's program: becomes the ranking
    /// daemon (execve, so launchd watches the daemon itself), started the
    /// way the input method starts it, with its output in server.log.
    /// Returns only if that fails.
    static func runDaemon() -> Int32 {
        guard let command = DaemonCommand.current else {
            print("no daemon command")
            return 1
        }
        let argv = [command.executable] + command.arguments + ["--redirect-output"]
        let env = command.environment.map { "\($0.key)=\($0.value)" }
        var cArgv: [UnsafeMutablePointer<CChar>?] = argv.map { strdup($0) } + [nil]
        var cEnv: [UnsafeMutablePointer<CChar>?] = env.map { strdup($0) } + [nil]
        execve(command.executable, &cArgv, &cEnv)
        perror("execve \(command.executable)")
        return 1
    }
}
