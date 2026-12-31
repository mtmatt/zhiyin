import UIKit

/// Something to choose above the keys: a candidate, or a punctuation mark.
struct Choice: Equatable {
    let text: String
    /// What VoiceOver says of a mark, which it may not read out.
    var name: String?
}

/// Choices in a line that scrolls sideways, or in lines that scroll down. The
/// first is the one that Return commits.
final class ChoiceList: UICollectionView, UICollectionViewDataSource, UICollectionViewDelegateFlowLayout {
    var onPick: ((Int) -> Void)?
    private(set) var choices: [Choice] = []
    private let isVertical: Bool

    init(direction: UICollectionView.ScrollDirection) {
        isVertical = direction == .vertical
        let layout = UICollectionViewFlowLayout()
        layout.scrollDirection = direction
        layout.minimumLineSpacing = 0
        layout.minimumInteritemSpacing = 0
        super.init(frame: .zero, collectionViewLayout: layout)
        backgroundColor = .clear
        showsHorizontalScrollIndicator = false
        dataSource = self
        delegate = self
        register(ChoiceCell.self, forCellWithReuseIdentifier: ChoiceCell.identifier)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used from a nib") }

    func show(_ choices: [Choice]) {
        guard choices != self.choices else { return }
        self.choices = choices
        reloadData()
        setContentOffset(.zero, animated: false)
    }

    /// Scrolls the vertical list by what it shows, `direction` 1 or -1.
    func turnPage(_ direction: CGFloat) {
        let last = max(0, contentSize.height - bounds.height)
        let y = min(max(0, contentOffset.y + direction * bounds.height), last)
        setContentOffset(CGPoint(x: 0, y: y), animated: true)
    }

    func collectionView(_ collectionView: UICollectionView, numberOfItemsInSection section: Int) -> Int {
        choices.count
    }

    func collectionView(_ collectionView: UICollectionView, cellForItemAt indexPath: IndexPath) -> UICollectionViewCell {
        let cell = dequeueReusableCell(withReuseIdentifier: ChoiceCell.identifier, for: indexPath)
        (cell as? ChoiceCell)?.show(choices[indexPath.item], isFirst: indexPath.item == 0)
        return cell
    }

    func collectionView(
        _ collectionView: UICollectionView, layout: UICollectionViewLayout, sizeForItemAt indexPath: IndexPath
    ) -> CGSize {
        let text = choices[indexPath.item].text as NSString
        let width = ceil(text.size(withAttributes: [.font: ChoiceCell.font]).width) + 24
        return CGSize(
            width: min(max(width, 44), max(bounds.width, 44)), height: isVertical ? 44 : max(bounds.height, 1))
    }

    func collectionView(_ collectionView: UICollectionView, didSelectItemAt indexPath: IndexPath) {
        onPick?(indexPath.item)
    }

    override var bounds: CGRect {
        didSet {
            // Cell sizes follow the list's.
            if bounds.size != oldValue.size { collectionViewLayout.invalidateLayout() }
        }
    }
}

private final class ChoiceCell: UICollectionViewCell {
    static let identifier = "choice"
    static let font = UIFont.systemFont(ofSize: 20)
    private let label = UILabel()

    override init(frame: CGRect) {
        super.init(frame: frame)
        label.font = Self.font
        label.textAlignment = .center
        label.adjustsFontSizeToFitWidth = true
        label.minimumScaleFactor = 0.5
        label.lineBreakMode = .byTruncatingHead  // sentences differ most at their end
        label.layer.cornerRadius = 6
        label.clipsToBounds = true
        contentView.addSubview(label)
        isAccessibilityElement = true
        accessibilityTraits = .button
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used from a nib") }

    func show(_ choice: Choice, isFirst: Bool) {
        label.text = choice.text == "　" ? "空格" : choice.text
        label.backgroundColor = isFirst ? .tertiarySystemFill : .clear
        accessibilityLabel = choice.name ?? choice.text
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        label.frame = contentView.bounds.insetBy(dx: 3, dy: 3)
    }
}

/// The strip above the keys: the Zhuyin being typed, the choices, and a button
/// that shows all of them in place of the keys.
final class CandidateBar: UIView {
    let list = ChoiceList(direction: .horizontal)
    var onToggleExpanded: (() -> Void)?

    private let composing = UILabel()
    private let expandButton = UIButton(type: .system)
    private static let composingHeight: CGFloat = 15

    override init(frame: CGRect) {
        super.init(frame: frame)
        composing.font = .systemFont(ofSize: 12)
        composing.textColor = .secondaryLabel
        composing.lineBreakMode = .byTruncatingHead
        expandButton.addAction(UIAction { [weak self] _ in self?.onToggleExpanded?() }, for: .touchUpInside)
        [composing, list, expandButton].forEach(addSubview)
        show(composing: "", choices: [], isExpanded: false)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used from a nib") }

    /// `message` takes the place of the Zhuyin when there is something to say.
    func show(composing text: String, choices: [Choice], isExpanded: Bool, message: String? = nil) {
        composing.text = message ?? text
        list.show(choices)
        list.isHidden = isExpanded
        expandButton.isHidden = choices.isEmpty
        expandButton.setImage(UIImage(systemName: isExpanded ? "chevron.up" : "chevron.down"), for: .normal)
        expandButton.accessibilityLabel = isExpanded ? "收起候選字" : "展開候選字"
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let buttonWidth: CGFloat = 44
        composing.frame = CGRect(x: 18, y: 4, width: bounds.width - 36, height: Self.composingHeight)
        let listHeight = bounds.height - composing.frame.maxY
        list.frame = CGRect(x: 0, y: composing.frame.maxY, width: bounds.width - buttonWidth, height: listHeight)
        expandButton.frame = CGRect(
            x: bounds.width - buttonWidth, y: composing.frame.maxY, width: buttonWidth, height: listHeight)
    }
}

/// All the choices, in place of the keys, with buttons to turn the page and to
/// delete. Made when needed, and thrown away after.
final class CandidateGrid: UIView {
    let list = ChoiceList(direction: .vertical)
    private let buttons: UIStackView

    init(onDelete: @escaping () -> Void) {
        buttons = UIStackView()
        super.init(frame: .zero)
        buttons.axis = .vertical
        buttons.distribution = .fillEqually
        addButton("chevron.up", "上一頁") { [weak self] in self?.list.turnPage(-1) }
        addButton("chevron.down", "下一頁") { [weak self] in self?.list.turnPage(1) }
        addButton("delete.left", "刪除", onDelete)
        addSubview(list)
        addSubview(buttons)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used from a nib") }

    private func addButton(_ symbol: String, _ name: String, _ body: @escaping () -> Void) {
        let button = UIButton(type: .system, primaryAction: UIAction { _ in body() })
        button.setImage(UIImage(systemName: symbol), for: .normal)
        button.tintColor = .label
        button.accessibilityLabel = name
        buttons.addArrangedSubview(button)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let column: CGFloat = 48
        list.frame = CGRect(x: 0, y: 0, width: bounds.width - column, height: bounds.height)
        buttons.frame = CGRect(x: bounds.width - column, y: 0, width: column, height: bounds.height)
    }
}
