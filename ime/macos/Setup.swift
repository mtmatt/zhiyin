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
    /// before (a first install) may still be listed only after the user
    /// logs out and in. Returns 0 when registering and enabling answered
    /// noErr, 1 otherwise.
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
            return 1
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
        return failed ? 1 : 0
    }

    /// `Zhiyin --register-later`: the one-shot launchd job postinstall
    /// starts in the user's login session (org.zhiyin.register). The
    /// installer swaps the app in and registers it with Launch Services only
    /// after postinstall has run, and that drops the input sources a
    /// --register made moments before. So this waits for the installer to
    /// finish, then runs `Zhiyin --register` twice, a few seconds apart,
    /// each in a new process: TIS caches the input sources per process, so a
    /// second pass in this one would still see its own first enable and skip
    /// it. Last, it starts the input method, which macOS does not always
    /// start again by itself after an upgrade stopped it.
    static func registerLater() -> Int32 {
        var status: Int32 = 0
        for wait in [10.0, 5.0] {
            Thread.sleep(forTimeInterval: wait)
            status = max(status, run(Bundle.main.executablePath ?? "", ["--register"]))
        }
        _ = run("/usr/bin/open", ["-g", Bundle.main.bundlePath])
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
            print("\(path): \(error.localizedDescription)")
            return 1
        }
        process.waitUntilExit()
        return process.terminationStatus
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
