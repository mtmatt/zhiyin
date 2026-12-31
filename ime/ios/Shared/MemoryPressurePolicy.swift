import Foundation

/// Decides what to give up when memory runs short, and when the language model
/// may come back (docs/native_v1_rfc.md, section 5.3). The keyboard must always be
/// able to type, so the lexicon and the n-gram are never given up.
struct MemoryPressurePolicy {
    enum Relief: Equatable {
        /// Clear the caches and let go of the mapped pages.
        case releaseCaches
        /// Also drop the language model: rank by frequency and n-gram only.
        case unloadModel
    }

    /// Every live view controller gets the same warning: those this close
    /// together are one.
    static let sameWarning: TimeInterval = 1
    /// A second warning this soon means that releasing caches was not enough.
    static let escalation: TimeInterval = 60
    /// How long to do without the model before trying it again.
    static let cooldown: TimeInterval = 120
    /// A model unloaded this often in one process does not fit: stop trying.
    static let maximumUnloads = 2

    private var lastWarning: TimeInterval?
    private var lastUnload: TimeInterval?
    private var unloads = 0

    /// What to do about a warning at `now` (seconds, monotonic); nil when it
    /// repeats the one just handled. `critical`: the system is about to
    /// terminate the process. `hasModel`: the model is loaded, or loading.
    mutating func warned(at now: TimeInterval, critical: Bool, hasModel: Bool) -> Relief? {
        let sinceLast = lastWarning.map { now - $0 }
        if !critical, let sinceLast, sinceLast < Self.sameWarning { return nil }
        lastWarning = now
        let repeated = sinceLast.map { $0 < Self.escalation } ?? false
        guard hasModel, critical || repeated else { return .releaseCaches }
        lastUnload = now
        unloads += 1
        return .unloadModel
    }

    /// Whether the model may be loaded at `now`.
    func mayLoadModel(at now: TimeInterval) -> Bool {
        guard let lastUnload else { return true }
        return unloads < Self.maximumUnloads && now - lastUnload >= Self.cooldown
    }
}
