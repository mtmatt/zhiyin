import UIKit

/// The keyboard. Zhuyin typed in full or by first symbols becomes marked text
/// in the app; Return commits the first candidate, a tap commits any other.
/// The engine ranks in the background: see `finishWord` for keys that come
/// before its answer.
final class KeyboardViewController: UIInputViewController {
    private let engine = ZhiyinCoreEngine.shared

    // MARK: State

    /// A word that is to be committed as soon as its last symbol is ranked.
    private struct PendingCommit {
        /// The key that ended it and is handled after it; nil for Return,
        /// which only commits.
        let trigger: KeyAction?
        /// The keys typed since, handled after that.
        var laterKeys: [KeyAction] = []
        let timeout: Timer
    }

    private var buffer = ComposingBuffer()
    /// The last answer, perhaps for fewer symbols than `buffer` has by now.
    private var ranking: ZhiyinCoreEngine.Ranking?
    private var rankingFailed = false
    private var pendingCommit: PendingCommit?
    /// Whether there was text around the cursor when the word began, not
    /// counting a selection, which the word replaces.
    private var wordHasSurroundings = false

    /// The mark just inserted and what it can be changed to.
    private var offeredMarks: [Punctuation] = []
    /// What the last key inserted; nil after a key that the engine is not told of.
    private var lastInserted: String?
    /// The Zhuyin that the last commit replaced. An app slow to tell what
    /// precedes the cursor may still show it there.
    private var lastZhuyin = ""
    /// Whether we inserted text just now, which the app cannot show yet.
    private var isAppBehind = false
    /// Deleting keys the app got since the engine last inserted text.
    private var deletedSinceInsert = 0
    private var hasInsertedHere = false
    private var documentID: UUID?
    private var resignObserver: NSObjectProtocol?

    private var plane = KeyboardPlane.zhuyin
    private var shiftTappedAt: TimeInterval = 0
    private var isExpanded = false

    /// Characters of context: CLIENT_CONTEXT_CHARS in zhiyin/engine/tuning.py.
    private static let contextLength = 200
    private static let contextAfterLength = 10
    /// How long a commit waits for a slow answer (the model being read from
    /// disk) before the Zhuyin is inserted as it is.
    private static let commitTimeout: TimeInterval = 2
    private static let doubleTap: TimeInterval = 0.35

    // MARK: Views

    private let bar = CandidateBar()
    private let keyboard = KeyboardView()
    private var grid: CandidateGrid?
    private lazy var barHeight = bar.heightAnchor.constraint(equalToConstant: 0)
    private lazy var keysHeight = keyboard.heightAnchor.constraint(equalToConstant: 0)
    private var shownLayout: (plane: KeyboardPlane, nextKeyboardKey: Bool)?

    private var isComposing: Bool { !buffer.isEmpty }
    private var isRankingCurrent: Bool { ranking?.symbols == buffer.text }

    // MARK: - Life cycle

    override func viewDidLoad() {
        super.viewDidLoad()
        engine.start()
        keyboard.delegate = self
        bar.list.onPick = { [weak self] in self?.pick($0) }
        bar.onToggleExpanded = { [weak self] in
            guard let self else { return }
            self.setExpanded(!self.isExpanded)
        }
        addViews()
        // By the time the view disappears with its app, the app no longer takes text.
        resignObserver = NotificationCenter.default.addObserver(
            forName: .NSExtensionHostWillResignActive, object: nil, queue: .main
        ) { [weak self] _ in self?.finishNow() }
    }

    deinit {
        if let resignObserver { NotificationCenter.default.removeObserver(resignObserver) }
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        engine.resume()
        noteDocument()
        updateForDocument()
        updateHeight()
        updateBar()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        // The first key is quicker when the text before it is already read.
        if !isComposing { tellContext() }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        finishNow()
        setExpanded(false)
        hasInsertedHere = false
        engine.suspend()
    }

    override func didReceiveMemoryWarning() {
        super.didReceiveMemoryWarning()
        engine.relieveMemory()
    }

    override func traitCollectionDidChange(_ previous: UITraitCollection?) {
        super.traitCollectionDidChange(previous)
        updateHeight()
    }

    override func viewWillLayoutSubviews() {
        super.viewWillLayoutSubviews()
        showPlane()  // whether the next-keyboard key is needed is known only now
    }

    /// The bar above the keys; their heights make the keyboard's. A height on
    /// the input view itself grows with every rotation.
    private func addViews() {
        inputView?.allowsSelfSizing = true
        for subview in [bar, keyboard] {
            subview.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(subview)
        }
        // Below the required ones the system adds while it rotates or resizes.
        keysHeight.priority = UILayoutPriority(999)
        NSLayoutConstraint.activate([
            bar.topAnchor.constraint(equalTo: view.topAnchor),
            bar.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            barHeight,
            keyboard.topAnchor.constraint(equalTo: bar.bottomAnchor),
            keyboard.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 2),
            keyboard.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -2),
            keyboard.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            keysHeight,
        ])
    }

    private var isCompact: Bool { traitCollection.verticalSizeClass == .compact }

    private func updateHeight() {
        barHeight.constant = isCompact ? 46 : 54
        keysHeight.constant = isCompact ? 160 : 230
    }

    // MARK: - The document

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        documentChanged()
    }

    override func selectionDidChange(_ textInput: UITextInput?) {
        super.selectionDidChange(textInput)
        documentChanged()
    }

    private func documentChanged() {
        let isOther = noteDocument()
        // The app does not say what became of the marked text. It is gone with
        // its field, or when the text before it is, as after sending a message.
        if isComposing, isOther || (wordHasSurroundings && !textDocumentProxy.hasText) { clearWord() }
        if isOther { updateForDocument() }
        updateEnterKey()
    }

    /// Whether the text field is another than the last time. Two fields of one
    /// app may share this controller.
    @discardableResult
    private func noteDocument() -> Bool {
        // UIKit declares it nonnull, and bridging a nil would crash: ask
        // through KVC, as there is no document yet while the keyboard loads.
        let proxy = textDocumentProxy as? NSObject
        let key = "documentIdentifier"
        let id = proxy?.responds(to: NSSelectorFromString(key)) == true ? proxy?.value(forKey: key) as? UUID : nil
        guard let id, id != documentID else { return false }
        documentID = id
        hasInsertedHere = false
        deletedSinceInsert = 0
        lastInserted = nil
        offeredMarks = []
        return true
    }

    /// Starts with the keys that the field is for.
    private func updateForDocument() {
        switch textDocumentProxy.keyboardType {
        case .URL, .emailAddress, .asciiCapable: plane = .english
        case .numberPad, .decimalPad, .phonePad, .numbersAndPunctuation, .asciiCapableNumberPad: plane = .symbols
        default: plane = .zhuyin
        }
        view.overrideUserInterfaceStyle = textDocumentProxy.keyboardAppearance == .dark ? .dark : .unspecified
        showPlane()
        updateEnterKey()
        updateBar()
    }

    /// Tells the engine what surrounds the cursor, unless the app does not say.
    private func tellContext() {
        guard !isAppBehind else { return }  // the engine's own record is newer
        let before = textDocumentProxy.documentContextBeforeInput
        let after = textDocumentProxy.documentContextAfterInput
        if !lastZhuyin.isEmpty, before?.hasSuffix(lastZhuyin) == true { return }
        // Nil means that nothing precedes the cursor, but some apps never tell
        // more. If there is text, and it is not after the cursor, it must be
        // before it: what the engine knows is then better than nothing.
        if before == nil, textDocumentProxy.hasText, after?.isEmpty != false, hasInsertedHere,
           deletedSinceInsert == 0 { return }
        let text = before ?? ""
        let deleted = deletedSinceInsert
        deletedSinceInsert = 0
        engine.setContext(.init(
            before: String(text.suffix(Self.contextLength)),
            after: after.map { String($0.prefix(Self.contextAfterLength)) },
            deleted: deleted,
            // Below our limit the app may still have cut it, at a line or a sentence.
            isCut: text.count > Self.contextLength ? true : nil))
    }

    // MARK: - Keys

    private func handle(_ action: KeyAction) {
        if pendingCommit != nil {
            pendingCommit?.laterKeys.append(action)
            return
        }
        switch action {
        case .zhuyin(let symbol, let rawKey):
            type(symbol, rawKey: rawKey)
        case .space where isComposing:
            type("ˉ", rawKey: " ")
        case .character, .mark, .plane(.english):
            // These end the word being typed.
            if isComposing { finishWord(then: action) } else { performOutsideWord(action) }
        case .enter where isComposing:
            finishWord(then: nil)
        case .delete where isComposing:
            deleteSymbol()
        case .space, .enter, .delete, .plane, .shift, .nextKeyboard:
            performOutsideWord(action)
        }
    }

    /// What a key does when it has nothing to do with a word being typed.
    private func performOutsideWord(_ action: KeyAction) {
        if case .shift = action {} else { offeredMarks = [] }
        switch action {
        case .character(let text):
            insertCharacter(text)
        case .mark(let key, let halfWidth):
            tellContext()
            let before = isAppBehind ? lastInserted : textDocumentProxy.documentContextBeforeInput
            offeredMarks = Punctuation.candidates(forKey: key, afterEnglish: false)
            if Punctuation.isEnglish(before ?? ""), let index = offeredMarks.firstIndex(where: { $0.text == halfWidth }) {
                offeredMarks.insert(offeredMarks.remove(at: index), at: 0)
            }
            if let mark = offeredMarks.first { insertMark(mark.text) }
        case .space:
            passToApp(" ")
        case .enter:
            passToApp("\n")
        case .delete:
            textDocumentProxy.deleteBackward()
            deletedSinceInsert += 1
            lastInserted = nil
        case .plane(let new):
            plane = new
            keyboard.shift = .off
            showPlane()
        case .shift:
            tapShift()
        case .zhuyin, .nextKeyboard:
            break  // typed into a word; handled by the system
        }
        updateBar()
    }

    private func insertCharacter(_ text: String) {
        guard text.allSatisfy(\.isASCII) else {
            tellContext()
            insertMark(text)
            if plane == .punctuation { performOutsideWord(.plane(.zhuyin)) }
            return
        }
        passToApp(keyboard.shift == .off ? text : text.uppercased())
        if keyboard.shift == .once { keyboard.shift = .off }
    }

    private func tapShift() {
        let now = ProcessInfo.processInfo.systemUptime
        switch keyboard.shift {
        case .off: keyboard.shift = .once
        case .once: keyboard.shift = now - shiftTappedAt < Self.doubleTap ? .locked : .off
        case .locked: keyboard.shift = .off
        }
        shiftTappedAt = now
    }

    // MARK: - The word being typed

    private func type(_ symbol: String, rawKey: String) {
        if !isComposing {
            offeredMarks = []
            tellContext()
            let around = [textDocumentProxy.documentContextBeforeInput, textDocumentProxy.documentContextAfterInput]
            wordHasSurroundings = around.contains { $0?.isEmpty == false }
        }
        guard buffer.append(symbol, rawKey: rawKey) else { return }
        refresh()
    }

    private func deleteSymbol() {
        buffer.deleteLast()
        guard !isComposing else {
            refresh()
            return
        }
        textDocumentProxy.setMarkedText("", selectedRange: NSRange(location: 0, length: 0))
        textDocumentProxy.unmarkText()
        clearWord()
    }

    /// Shows the symbols in the app and ranks them.
    private func refresh() {
        let text = buffer.text
        textDocumentProxy.setMarkedText(text, selectedRange: NSRange(location: text.utf16.count, length: 0))
        rankingFailed = false
        engine.rank(symbols: text, rawKeys: buffer.rawText) { [weak self] ranking in
            guard let self, self.buffer.text == text else { return }
            self.ranking = ranking ?? .init(symbols: text, candidates: [], milliseconds: 0)
            self.rankingFailed = ranking == nil
            self.updateBar()
            self.commitPending()
        }
        updateBar()
    }

    /// Commits the first candidate, then handles `key`. If the last symbol is
    /// not ranked yet, that waits for the ranking, and so do the keys typed
    /// meanwhile: the main thread does not.
    private func finishWord(then key: KeyAction?) {
        guard isRankingCurrent else {
            let timeout = Timer.scheduledTimer(withTimeInterval: Self.commitTimeout, repeats: false) {
                [weak self] _ in self?.commitPending()
            }
            pendingCommit = PendingCommit(trigger: key, timeout: timeout)
            return
        }
        if ranking?.candidates.isEmpty == false {
            commitCandidate(0)
        } else if key != nil || rankingFailed {
            commitZhuyin()
        }  // else Return with no such word: leave it to be corrected
        if let key { handle(key) }
    }

    /// Commits the word that waits, if one does: its ranking came, or took too
    /// long. The keys typed since may make the next word wait in turn.
    private func commitPending() {
        guard let pending = pendingCommit else { return }
        dropPendingCommit()
        if isRankingCurrent {
            finishWord(then: pending.trigger)
        } else {
            commitZhuyin()
            if let trigger = pending.trigger { handle(trigger) }
        }
        pending.laterKeys.forEach(handle)
    }

    private func dropPendingCommit() {
        pendingCommit?.timeout.invalidate()
        pendingCommit = nil
    }

    /// Commits a candidate as shown. The symbols typed after it was ranked, if
    /// any, start the next word.
    private func commitCandidate(_ index: Int) {
        guard let ranking, ranking.candidates.indices.contains(index) else { return }
        let word = ranking.candidates[index]
        engine.cancelRanking()
        insert(word)
        engine.commit(word, symbols: index > 0 ? ranking.symbols : nil)
        var rest = buffer
        rest.removePrefix(ranking.symbols)
        clearWord()
        if !rest.isEmpty {
            buffer = rest
            refresh()
        }
    }

    /// Nothing to convert it to: keep what was typed.
    private func commitZhuyin() {
        let text = buffer.text
        insert(text)
        engine.commitText(text)
        clearWord()
    }

    /// The keyboard or its app is going away: there is no time to wait for an answer.
    private func finishNow() {
        while pendingCommit != nil { commitPending() }
        guard isComposing else { return }
        if isRankingCurrent, ranking?.candidates.isEmpty == false { commitCandidate(0) } else { commitZhuyin() }
    }

    private func clearWord() {
        engine.cancelRanking()
        dropPendingCommit()
        buffer.clear()
        ranking = nil
        rankingFailed = false
        setExpanded(false)
        updateBar()
    }

    // MARK: - Inserting

    /// Inserts text that the engine is told of, in place of the marked text.
    private func insert(_ text: String) {
        textDocumentProxy.insertText(text)
        isAppBehind = true
        DispatchQueue.main.async { [weak self] in self?.isAppBehind = false }
        lastInserted = text
        lastZhuyin = buffer.text
        deletedSinceInsert = 0
        hasInsertedHere = true
    }

    private func insertMark(_ mark: String) {
        insert(mark)
        engine.commitText(mark)
    }

    /// Inserts what the engine reads from the app when the next word begins.
    private func passToApp(_ text: String) {
        textDocumentProxy.insertText(text)
        lastInserted = nil
        deletedSinceInsert = 0
    }

    // MARK: - Choices

    private func pick(_ index: Int) {
        guard pendingCommit == nil else { return }
        if isComposing {
            commitCandidate(index)
        } else if offeredMarks.indices.contains(index), let old = lastInserted {
            // Unless the cursor has been moved away from the mark since.
            if textDocumentProxy.documentContextBeforeInput?.hasSuffix(old) != false {
                old.forEach { _ in textDocumentProxy.deleteBackward() }
                engine.undo()
                insertMark(offeredMarks[index].text)
            }
            offeredMarks = []
            setExpanded(false)
        }
        updateBar()
    }

    private func updateBar() {
        let choices = isComposing
            ? (ranking?.candidates ?? []).map { Choice(text: $0) }
            : offeredMarks.map { Choice(text: $0.text, name: $0.name) }
        bar.show(composing: buffer.text, choices: choices, isExpanded: isExpanded, message: message)
        grid?.list.show(choices)
        if choices.isEmpty { setExpanded(false) }
        keyboard.spaceTitle = isComposing ? "一聲" : "空白"
        updateEnterKey()
    }

    private var message: String? {
        if case .failed = engine.state { return "排序引擎無法啟動，目前只能輸入注音" }
        guard isComposing, isRankingCurrent, ranking?.candidates.isEmpty == true else { return nil }
        return buffer.text + (rankingFailed ? "　暫時無法排序" : "　沒有符合的詞")
    }

    private func setExpanded(_ expanded: Bool) {
        guard expanded != isExpanded else { return }
        isExpanded = expanded
        keyboard.isHidden = expanded
        if expanded {
            let grid = CandidateGrid { [weak self] in self?.handle(.delete) }
            grid.list.onPick = { [weak self] in self?.pick($0) }
            grid.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(grid)
            NSLayoutConstraint.activate([
                grid.topAnchor.constraint(equalTo: keyboard.topAnchor),
                grid.bottomAnchor.constraint(equalTo: keyboard.bottomAnchor),
                grid.leadingAnchor.constraint(equalTo: view.leadingAnchor),
                grid.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            ])
            self.grid = grid
        } else {
            grid?.removeFromSuperview()
            grid = nil
        }
        updateBar()
    }

    // MARK: - Showing the keys

    private func showPlane() {
        let needsKey = needsInputModeSwitchKey
        if let shownLayout, shownLayout == (plane, needsKey) { return }
        shownLayout = (plane, needsKey)
        keyboard.show(.layout(for: plane, needsNextKeyboardKey: needsKey))
    }

    private func updateEnterKey() {
        guard !isComposing else {
            keyboard.enterTitle = "確定"
            return
        }
        switch textDocumentProxy.returnKeyType {
        case .go: keyboard.enterTitle = "前往"
        case .search, .google, .yahoo: keyboard.enterTitle = "搜尋"
        case .send: keyboard.enterTitle = "傳送"
        case .done: keyboard.enterTitle = "完成"
        case .next: keyboard.enterTitle = "下一個"
        case .continue: keyboard.enterTitle = "繼續"
        case .join: keyboard.enterTitle = "加入"
        default: keyboard.enterTitle = "換行"
        }
    }
}

extension KeyboardViewController: KeyboardViewDelegate {
    func keyboardView(_ view: KeyboardView, didTap action: KeyAction) {
        handle(action)
    }

    func keyboardViewShouldRepeatDelete(_ view: KeyboardView) -> Bool {
        let wasComposing = isComposing
        handle(.delete)
        // Clearing the word must not go on into the text before it.
        return isComposing == wasComposing
    }

    func keyboardView(_ view: KeyboardView, configureNextKeyboardButton button: UIButton) {
        button.addTarget(self, action: #selector(handleInputModeList(from:with:)), for: .allTouchEvents)
    }
}
