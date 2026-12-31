import Cocoa
import Darwin
import InputMethodKit

// Single-process native macOS input method (zero Python, zero Unix socket,
// zero LaunchAgent daemon): registers the IMK server under the connection name
// from Info.plist, initializes the in-process Rust `zhiyin-core` engine on a
// serial background queue, and serves key events until macOS stops the process.
//
// Command-line utility modes (see Setup.swift):
//   --register        register/enable 知音 in macOS Text Input Sources
//   --register-later  post-install one-shot registration job
//   --unregister      disable input sources (used by uninstall.sh)
//   --status          print native engine paths, C-ABI version, and TIS status
let modes: [String: () -> Int32] = [
    "--register": Setup.register,
    "--register-later": Setup.registerLater,
    "--unregister": Setup.unregister,
    "--status": Setup.status,
]
if CommandLine.arguments.count > 1, let mode = modes[CommandLine.arguments[1]] {
    exit(mode())
}

// Gracefully flush learned personal counts (`zy_engine_save`) if stopped by
// SIGTERM / SIGINT (e.g., during an installer upgrade or logout).
let signalQueue = DispatchQueue(label: "org.zhiyin.signals")
var signalSources: [DispatchSourceSignal] = []
var shuttingDownFromSignal = false
for sig in [SIGTERM, SIGINT] {
    signal(sig, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: sig, queue: signalQueue)
    source.setEventHandler {
        guard !shuttingDownFromSignal else { return }
        shuttingDownFromSignal = true
        let completed = EngineClient.shared.shutdown(timeout: 4.5)
        if completed {
            DispatchQueue.main.async {
                NSApplication.shared.terminate(nil)
            }
            // Fallback if the main run loop does not process terminate promptly.
            signalQueue.asyncAfter(deadline: .now() + 0.4) {
                exit(0)
            }
        } else {
            // Engine or off-queue libllama/Metal loader is still active; skip
            // C++ static destructors so they never race live threads.
            _exit(0)
        }
    }
    source.resume()
    signalSources.append(source)
}

let connectionName = Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String
    ?? "org.zhiyin.inputmethod.Zhiyin_Connection"
guard let server = IMKServer(name: connectionName, bundleIdentifier: Bundle.main.bundleIdentifier)
else {
    NSLog("知音: could not start the IMK server \(connectionName)")
    exit(1)
}
EngineClient.shared.startEngineIfNeeded()
withExtendedLifetime((server, signalSources)) {
    NSApplication.shared.run()
}
if !EngineClient.shared.shutdown(timeout: 4.5) {
    _exit(0)
}
