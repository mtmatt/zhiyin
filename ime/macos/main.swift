import Cocoa
import InputMethodKit

// The input method's process: register the IMK server under the connection
// name from Info.plist, start the ranking daemon if it is not running, and
// serve key events until the system stops the input method.
//
// Run with one of these arguments it does that job instead and exits (see
// Setup.swift): --register (the installer: enable 知音 and its login
// agent), --unregister (the uninstaller), --run-daemon (the login agent).
let modes: [String: () -> Int32] = [
    "--register": Setup.register,
    "--unregister": Setup.unregister,
    "--run-daemon": Setup.runDaemon,
]
if CommandLine.arguments.count > 1, let mode = modes[CommandLine.arguments[1]] {
    exit(mode())
}

let connectionName = Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String
    ?? "org.zhiyin.inputmethod.Zhiyin_Connection"
guard let server = IMKServer(name: connectionName, bundleIdentifier: Bundle.main.bundleIdentifier)
else {
    NSLog("知音: could not start the IMK server \(connectionName)")
    exit(1)
}
EngineClient.shared.startServerIfNeeded()
// Release builds: start the daemon at login from now on (once; off the main
// thread, as registering talks to launchd).
DispatchQueue.global(qos: .utility).async { Setup.registerLoginAgent() }
withExtendedLifetime(server) {
    NSApplication.shared.run()
}
