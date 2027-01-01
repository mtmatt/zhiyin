import Foundation

/// The read-only files bundled with the keyboard, which the engine maps from
/// disk. tools/stage_ios_data.sh lays them out; any of them may be missing, and
/// the keyboard then ranks with what there is.
struct ZhiyinData {
    static let folderName = "ZhiyinData"

    let folder: URL

    /// `ZYLX0001`, the merged lexicon.
    var lexicon: URL { folder.appendingPathComponent("lexicon.zylx") }
    /// `ZYNG0001`, the character n-gram table.
    var ngram: URL { folder.appendingPathComponent("char3.zyng") }
    /// Zhiyin-2.1-Tone-30M, Q8_0.
    var model: URL { folder.appendingPathComponent("models/zhiyin-2.1-tone-30m-q8_0.gguf") }
    /// `ZYPLE001`, that model's layer-0 embedding table.
    var layerZeroTable: URL { folder.appendingPathComponent("models/zhiyin-2.1-tone-30m-q8_0.ple_layer0.zyple") }
    /// `ZYTOK001`, that model's mmap tokenizer (falls back to JSON if absent).
    var tokenizer: URL {
        let native = folder.appendingPathComponent("models/zhiyin-2.1-tone-30m.zytok")
        if Self.exists(native) { return native }
        let json = folder.appendingPathComponent("models/zhiyin-2.1-tone-30m-tokenizer.json")
        return Self.exists(json) ? json : native
    }
    var packs: URL { folder.appendingPathComponent("packs", isDirectory: true) }

    /// The files in the bundle of the keyboard itself.
    static func inKeyboard(bundle: Bundle = .main) -> ZhiyinData {
        ZhiyinData(folder: (bundle.resourceURL ?? bundle.bundleURL).appendingPathComponent(folderName))
    }

    /// The files of the keyboard embedded in the host app. They are bundled
    /// once, with the keyboard, which cannot read the app's bundle.
    static func ofEmbeddedKeyboard(in app: Bundle = .main) -> ZhiyinData? {
        guard let plugIns = app.builtInPlugInsURL,
              let contents = try? FileManager.default.contentsOfDirectory(
                  at: plugIns, includingPropertiesForKeys: nil),
              let keyboard = contents.first(where: { $0.pathExtension == "appex" }).flatMap(Bundle.init(url:))
        else { return nil }
        return inKeyboard(bundle: keyboard)
    }

    static func exists(_ file: URL) -> Bool {
        FileManager.default.fileExists(atPath: file.path)
    }
}
