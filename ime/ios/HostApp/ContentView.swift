import SwiftUI

/// How to turn the keyboard on, somewhere to try it, and what it carries.
struct ContentView: View {
    private let contents = KeyboardContents()

    var body: some View {
        NavigationStack {
            Form {
                setup
                trialLink
                usage
                about
            }
            .navigationTitle("知音")
        }
    }

    private var setup: some View {
        Section {
            Label("打開「設定」，點「鍵盤」", systemImage: "1.circle")
            Label("開啟「知音」", systemImage: "2.circle")
            Label("打字時按住地球鍵，選「知音」", systemImage: "3.circle")
            Button("打開設定") {
                guard let url = URL(string: UIApplication.openSettingsURLString) else { return }
                UIApplication.shared.open(url)
            }
        } header: {
            Text("啟用鍵盤")
        } footer: {
            Text("""
                如果「設定」裡沒有「鍵盤」，請到「一般 › 鍵盤 › 鍵盤 › 新增鍵盤」加入知音。
                知音不需要「允許完整取用」。它不連網，學到的詞只存在這支手機的鍵盤裡，移除 app 時一併刪除。
                """)
        }
    }

    private var trialLink: some View {
        Section {
            NavigationLink("試打") { TrialPad() }
        }
    }

    private var usage: some View {
        Section("用法") {
            Text("每個字可以只打第一個注音，也可以打完整。例如打「ㄐㄊㄊㄑㄏㄏ」就能找「今天天氣很好」。")
            Text("「確定」送出第一個候選字，點其他候選字就送出那一個。向下箭頭會展開全部候選字。")
            Text("打字時空白鍵是一聲。長按刪除鍵可以連續刪除。")
        }
    }

    private var about: some View {
        Section("內容") {
            LabeledContent("版本", value: contents.version)
            ForEach(contents.components, id: \.name) { component in
                LabeledContent(component.name, value: component.size ?? "未附")
            }
            if !contents.packs.isEmpty {
                NavigationLink("領域詞庫（尚未啟用）") { PackList(packs: contents.packs) }
            }
            NavigationLink("授權") { Licenses() }
        }
    }
}

/// A page of its own, so that the keyboard never covers the text.
private struct TrialPad: View {
    @State private var text = ""
    @FocusState private var isFocused: Bool

    var body: some View {
        TextEditor(text: $text)
            .font(.title3)
            .padding(.horizontal)
            .focused($isFocused)
            .onAppear { isFocused = true }
            .navigationTitle("試打")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("清除") { text = "" }.disabled(text.isEmpty) }
    }
}

private struct PackList: View {
    let packs: [KeyboardContents.Pack]

    var body: some View {
        List(packs) { pack in
            VStack(alignment: .leading, spacing: 4) {
                LabeledContent(pack.name, value: "\(pack.count) 詞")
                Text(pack.description).font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle("領域詞庫")
    }
}

private struct Licenses: View {
    private static let files = [
        ("知音", "LICENSE", ""), ("語言模型", "MODEL_LICENSE", "txt"), ("第三方元件", "THIRD_PARTY_NOTICES", "md"),
    ]

    var body: some View {
        List(Self.files, id: \.0) { title, name, type in
            NavigationLink(title) {
                ScrollView {
                    Text(verbatim: Self.text(name, type))
                        .font(.footnote.monospaced())
                        .textSelection(.enabled)
                        .padding()
                }
                .navigationTitle(title)
            }
        }
        .navigationTitle("授權")
    }

    private static func text(_ name: String, _ type: String) -> String {
        Bundle.main.url(forResource: name, withExtension: type)
            .flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? "這個版本沒有附上授權文字。"
    }
}

/// What the embedded keyboard was built with, read from its bundle.
private struct KeyboardContents {
    struct Component {
        let name: String
        /// Nil when the build left it out.
        let size: String?
    }

    /// The part of packs/*/pack.json shown here.
    struct Pack: Decodable, Identifiable {
        let id: String
        let name: String
        let description: String
        let count: Int
    }

    let version: String
    let components: [Component]
    let packs: [Pack]

    init() {
        let info = Bundle.main.infoDictionary ?? [:]
        version = info["CFBundleShortVersionString"] as? String ?? "—"
        guard let data = ZhiyinData.ofEmbeddedKeyboard() else {
            components = []
            packs = []
            return
        }
        components = [
            ("語言模型 Tone-30M", [data.model, data.layerZeroTable, data.tokenizer]),
            ("詞庫", [data.lexicon]),
            ("字 n-gram", [data.ngram]),
        ].map { Component(name: $0.0, size: Self.size(of: $0.1)) }
        let folders = (try? FileManager.default.contentsOfDirectory(
            at: data.packs, includingPropertiesForKeys: nil)) ?? []
        packs = folders
            .compactMap { try? Data(contentsOf: $0.appendingPathComponent("pack.json")) }
            .compactMap { try? JSONDecoder().decode(Pack.self, from: $0) }
            .sorted { $0.id < $1.id }
    }

    /// The files' size together; nil when one is missing.
    private static func size(of files: [URL]) -> String? {
        let sizes = files.compactMap { try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize }
        guard sizes.count == files.count else { return nil }
        return ByteCountFormatter.string(fromByteCount: Int64(sizes.reduce(0, +)), countStyle: .file)
    }
}
