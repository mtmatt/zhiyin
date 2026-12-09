import Carbon
import Foundation
import ServiceManagement

/// What the release build does besides typing: the command-line modes the
/// installer and uninstaller run (see main.swift), and the login agent that
/// starts the ranking daemon before the first keystroke.
enum Setup {
    /// The release build's launchd agent (Contents/Library/LaunchAgents),
    /// registered with SMAppService. Its label differs from the developer
    /// agent's (org.zhiyin.engine, ime/agent.sh); both start a daemon that
    /// takes the same lock, so only one ever runs.
    static let agentPlist = "org.zhiyin.engine.app.plist"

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
    /// without a visit to System Settings; then registers the login agent.
    /// Returns the exit status: 0 when the input method is enabled.
    static func register() -> Int32 {
        let bundle = Bundle.main
        guard let bundleID = bundle.bundleIdentifier else {
            print("no bundle identifier")
            return 1
        }
        let status = TISRegisterInputSource(bundle.bundleURL as CFURL)
        print("TISRegisterInputSource(\(bundle.bundlePath)): \(status)")
        let sources = inputSources(bundleID)
        if sources.isEmpty {
            print("no input source of \(bundleID) is registered; add 知音 in System Settings → Keyboard → Input Sources")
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
        registerLoginAgent(verbose: true)
        return failed ? 1 : 0
    }

    /// `Zhiyin --unregister`, run by release/uninstall.sh as the user:
    /// disables the input sources and removes the login agent.
    static func unregister() -> Int32 {
        if let bundleID = Bundle.main.bundleIdentifier {
            for source in inputSources(bundleID) {
                let id = property(source, kTISPropertyInputSourceID) as? String ?? "?"
                print("TISDisableInputSource(\(id)): \(TISDisableInputSource(source))")
            }
        }
        do {
            try SMAppService.agent(plistName: agentPlist).unregister()
            print("login agent removed")
        } catch {
            print("login agent: \(error.localizedDescription)")
        }
        return 0
    }

    /// Registers the login agent unless it is registered already or the
    /// user turned it off (System Settings → General → Login Items). Errors
    /// are only printed: without the agent the input method still starts
    /// the daemon on its first keystroke, a few seconds later.
    static func registerLoginAgent(verbose: Bool = false) {
        guard DaemonCommand.current?.bundled == true else { return }  // dev builds: ime/agent.sh
        let service = SMAppService.agent(plistName: agentPlist)
        guard service.status == .notRegistered else {
            if verbose { print("login agent: \(service.status.rawValue) (1 enabled, 2 needs approval)") }
            return
        }
        do {
            try service.register()
            if verbose { print("login agent registered") }
        } catch {
            NSLog("知音: could not register the login agent: \(error.localizedDescription)")
            if verbose { print("login agent: \(error.localizedDescription)") }
        }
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
