#!/usr/bin/env python3
"""使用者體感評測：用一般人看得懂的兩個數字說明知音好不好打。

  1. 每打 100 字要手動修正幾次：整句第一個候選和目標逐字比對，錯、多、少一個字各算一次。
     同時列出整句完全命中率（Top-1、Top-4）和常見的錯字類別（在／再、的／得……）。
  2. 省下多少按鍵：和「每個字都打完整注音加聲調」相比，各種打法少按幾成的鍵。

引擎是真正的 zhiyin/engine（Engine），但不載入任何個人資料：個人詞頻是空的、不存檔，
也不用從訊息學到的英文術語，所以量到的是剛安裝好時的表現。

題目（--set）：
  blind360     360 句（維基百科、PTT、台灣新聞、對話各 90 句），同 evals/sentence_eval.py 的 seed 0
  pub480       480 題短句（PTT、維基百科各 240 題），同 evals/typing_eval.py 的 seed 0
  檔案.jsonl   一行一題：{"target": "目標文字", "context": "前文", "reading": ["ㄇㄨˋ", ...]}。
               只有 target 必填；沒有 reading 時由詞庫推出一般人會打的讀音

打法（--styles）：
  tones    每個字打完整注音和聲調（一聲按空白鍵），也就是省鍵率的比較基準
  full     每個字打完整注音，不打聲調
  butlast  不打聲調，最後一個字只打首注音
  first    每個字只打首注音

「異體字算對」和 README 的正確率用同一張表（tuning.VARIANT_CLASSES，例如台／臺）。表裡有些字
在部分詞裡不能互換（例如干／乾／幹），所以另外列出不寬容的「嚴格」次數。

「含選字與重打」把首選不對時的代價也算進按鍵數，估法見 correction_keys()。

用法：.venv/bin/python evals/ux_metrics.py [--set blind360|pub480|檔案.jsonl] [--styles tones,full,butlast,first]
          [--conditions with_ctx,no_ctx] [--limit 題數] [--model MLX模型資料夾] [--out 結果.json]
      .venv/bin/python evals/ux_metrics.py --set blind360 --save-cases 題目.jsonl   # 只存題目，之後重跑較快

--rust 改量 Rust 引擎（evals/rust_engine.py）。--compare-to 和之前用 --out 存的結果比每 100 字修正次數，
任何一種打法相差超過 0.1 就以結束碼 1 結束。比較 Python 和 Rust 時，兩邊要用同一個 GGUF 檔：

  export ZHIYIN_LM_BACKEND=llama ZHIYIN_GGUF=模型.gguf
  .venv/bin/python evals/ux_metrics.py --set blind360 --out python.json
  .venv/bin/python evals/ux_metrics.py --set blind360 --rust --compare-to python.json
"""

import argparse
import collections
import dataclasses
import hashlib
import json
import operator
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
sys.path.insert(0, HERE)

import engine as eg  # noqa: E402
import engine.core as engine_core  # noqa: E402
import rust_engine  # noqa: E402
import sentence_eval as se  # noqa: E402
import typing_eval as te  # noqa: E402

PAGE = te.PAGE  # 候選視窗一頁幾個（Shift+1..4）
STYLES = ("tones", "full", "butlast", "first")
STYLE_NAMES = {
    "tones": "完整注音＋聲調",
    "full": "不打聲調",
    "butlast": "末字只打首注音",
    "first": "只打首注音",
}
CONDITIONS = {"with_ctx": "有前文", "no_ctx": "沒有前文"}
PUB480_CASES_PER_SET = 240
BLIND360_CASES_PER_DOMAIN = 90
BUILT_IN_SEED = 0
REPORTED_EDITS = 5  # 報告裡每種打法列幾個最常見的錯字
MAX_EDITS_DELTA = 0.1  # --compare-to：每 100 字修正次數最多可以差多少（docs/native_v1_rfc.md 的 M2 驗收）

# 名稱 -> 這一類的字。目標字和打出的字都在同一類裡，就算這一類的錯。
CONFUSIONS = {
    "在／再": "在再",
    "的／得／地": "的得地",
    "哪／那": "哪那",
    "常／嚐": "常嚐嘗",
    "他／她／它": "他她它牠祂",
    "你／妳": "你妳",
    "做／作": "做作",
    "因／應": "因應",
    "以／已": "以已",
    "像／象／向": "像象向",
    "坐／座": "坐座",
    "帶／代": "帶代",
    "嗎／嘛": "嗎嘛",
}
OTHER_CONFUSION = "其他字"
LENGTH_CONFUSION = "多字或少字"


@dataclasses.dataclass(frozen=True)
class UxCase:
    target: str
    reading: tuple[str, ...]  # 每個字一個音節，都帶聲調（一聲是 ˉ）
    context: str = ""
    prev: str | None = None  # 前文最後一個詞（te.start_typing 用）

    @classmethod
    def from_eval(cls, case):
        """sentence_eval 或 typing_eval 的題目 -> UxCase。"""
        return cls(case.target, tuple(case.reading), case.context, case.prev)


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """一題用一種打法打完的結果。edits：[(目標字或 None, 打出的字或 None)]。"""

    target: str
    top1: str
    rank: int | None  # 目標在候選裡的名次，從 0 起；None：候選裡沒有
    edits: list
    strict_edits: int  # 異體字不算對時要改的字數
    typed_keys: int
    toned_keys: int
    ms: float


# ------------------------------------------------------------ 題目


def load_cases(name):
    """`name`（內建題組的名稱或 JSONL 檔）的題目。"""
    if os.path.splitext(os.path.basename(name))[0].casefold() == "dev180":
        sys.exit("dev180 是調參用的題組，不能拿來報告成績；請用 blind360、pub480 或自己的 JSONL")
    if name == "blind360":
        cases = se.build_cases(se.DOMAINS, BLIND360_CASES_PER_DOMAIN, BUILT_IN_SEED)
        return [UxCase.from_eval(case) for case in cases]
    lexicon = te.Lexicon()
    if name == "pub480":
        pools = (te.ptt_candidates(lexicon), te.gsd_candidates(lexicon))
        return [
            UxCase.from_eval(case)
            for pool in pools
            for case in te.sample(pool, PUB480_CASES_PER_SET, BUILT_IN_SEED, lexicon)
        ]
    return read_jsonl_cases(name, lexicon)


def read_jsonl_cases(path, lexicon):
    """自訂 JSONL 的題目；格式不對就指出是哪一行。"""
    refuse_personal_file(path)
    if not os.path.isfile(path):
        sys.exit(f"找不到題組 {path!r}：請給 blind360、pub480 或 JSONL 檔")
    cases = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                cases.append(parse_case(json.loads(line), lexicon))
            except ValueError as error:  # 包含 json.JSONDecodeError
                sys.exit(f"{path} 第 {number} 行：{error}")
    if not cases:
        sys.exit(f"{path} 沒有題目")
    return cases


def refuse_personal_file(path):
    """個人資料（data/personal/）不能當題目：結果會引用題目的文字。
    符號連結兩端的路徑都要查；macOS 的檔名預設不分大小寫，所以比對時也不分。"""
    folders = (os.path.join("data", "personal"), os.path.realpath(os.path.dirname(eg.PERSONAL)))
    for location in (os.path.abspath(path), os.path.realpath(path)):
        if any((folder + os.sep).casefold() in location.casefold() for folder in folders):
            sys.exit("這個工具不讀個人資料（data/personal/）")


def parse_case(row, lexicon):
    """JSONL 一行的內容 -> UxCase；內容不對時丟出 ValueError。"""
    target = row.get("target") if isinstance(row, dict) else None
    if not isinstance(target, str) or not target:
        raise ValueError("要有 target（目標文字）")
    context = row.get("context") or ""
    if not isinstance(context, str):
        raise ValueError("context（前文）要是文字")
    context = context[-te.CONTEXT_CHARS:]
    reading = row.get("reading") or lexicon.fair_reading(lexicon.words(target))
    if reading is None:
        raise ValueError("詞庫不知道 target 裡某個字的讀音，請自己加上 reading")
    if not isinstance(reading, list) or not all(isinstance(syllable, str) for syllable in reading):
        raise ValueError("reading 要是音節的陣列，例如 [\"ㄇㄨˋ\"]")
    if len(reading) != len(target):
        raise ValueError(f"reading 有 {len(reading)} 個音節，target 有 {len(target)} 個字")
    if not all(map(is_toned_syllable, reading)):
        raise ValueError("reading 的每個音節都要是注音加上結尾的聲調（一聲寫 ˉ）")
    return UxCase(target, tuple(reading), context, lexicon.last_word(context))


def is_toned_syllable(syllable):
    """一個以上的注音符號，最後接一個聲調。"""
    symbols, tone = syllable[:-1], syllable[-1:]
    return (
        bool(symbols)
        and tone in eg.TONE_SYMBOLS
        and all(symbol in eg.KEY_OF and symbol not in eg.TONE_SYMBOLS for symbol in symbols)
    )


def jsonl_row(case):
    row = {"target": case.target, "context": case.context, "reading": list(case.reading)}
    return json.dumps(row, ensure_ascii=False) + "\n"


def write_jsonl_cases(cases, path):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(map(jsonl_row, cases))


def cases_digest(cases):
    """題目的雜湊，用來確認兩次評測打的是同一批題目。"""
    return hashlib.sha256("".join(map(jsonl_row, cases)).encode()).hexdigest()[:16]


# ------------------------------------------------------------ 計分


def same_ignoring_variants(char, other):
    """兩個字是同一個字，或是同一組異體字（台／臺）。"""
    return se.fold_variants(char) == se.fold_variants(other)


def align_edits(target, typed, same=operator.eq):
    """把 `typed` 改成 `target` 最少要改哪些字：[(目標字, 打出的字)]，照文字順序。
    漏打的字，打出的字是 None；多打的字，目標字是 None。`same`：怎樣算同一個字。"""
    rows, columns = len(target) + 1, len(typed) + 1
    cost = [[i + j if i == 0 or j == 0 else 0 for j in range(columns)] for i in range(rows)]
    for i in range(1, rows):
        for j in range(1, columns):
            substitution = cost[i - 1][j - 1] + (not same(target[i - 1], typed[j - 1]))
            cost[i][j] = min(substitution, cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    edits = []
    i, j = len(target), len(typed)
    while i or j:
        different = bool(i and j) and not same(target[i - 1], typed[j - 1])
        if i and j and cost[i][j] == cost[i - 1][j - 1] + different:
            i, j = i - 1, j - 1
            if different:
                edits.append((target[i], typed[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            edits.append((target[i], None))
        else:
            j -= 1
            edits.append((None, typed[j]))
    return edits[::-1]


def confusion_of(target_char, typed_char):
    """這個錯字屬於 CONFUSIONS 的哪一類。"""
    if target_char is None or typed_char is None:
        return LENGTH_CONFUSION
    for name, chars in CONFUSIONS.items():
        if target_char in chars and typed_char in chars:
            return name
    return OTHER_CONFUSION


def correction_keys(rank, toned_keys):
    """首選不對時，估計還要多按幾個鍵才能打出目標。

    候選裡有：每翻一頁一鍵，再按 Shift+數字選字（算一鍵）。
    候選裡沒有：Shift+Backspace 清掉（算一鍵），整句改用完整注音加聲調重打，
    並當作重打後就對了，所以這是樂觀的估計。"""
    if rank == 0:
        return 0
    if rank is None:
        return 1 + toned_keys
    return rank // PAGE + 1


def score_case(case, style, ranked, ms):
    """`ranked`（引擎排出的候選）對這一題的 CaseResult。"""
    top1 = ranked[0] if ranked else ""
    folded_target = se.fold_variants(case.target)
    rank = next((i for i, text in enumerate(ranked) if se.fold_variants(text) == folded_target), None)
    return CaseResult(
        target=case.target,
        top1=top1,
        rank=rank,
        edits=align_edits(case.target, top1, same_ignoring_variants),
        strict_edits=len(align_edits(case.target, top1)),
        typed_keys=len(te.STYLES[style](case.reading)),
        toned_keys=len(te.STYLES["tones"](case.reading)),
        ms=ms,
    )


def summarize(results):
    """一種打法所有題目的結果 -> 報告用的數字（比率都是百分比）。"""
    chars = sum(len(r.target) for r in results)
    typed_keys = sum(r.typed_keys for r in results)
    toned_keys = sum(r.toned_keys for r in results)
    keys_with_corrections = typed_keys + sum(correction_keys(r.rank, r.toned_keys) for r in results)
    edits = [edit for r in results for edit in r.edits]
    return {
        "cases": len(results),
        "chars": chars,
        "edits_per_100_chars": 100 * len(edits) / chars,
        "strict_edits_per_100_chars": 100 * sum(r.strict_edits for r in results) / chars,
        "top1_pct": 100 * sum(r.rank == 0 for r in results) / len(results),
        "top4_pct": 100 * sum(r.rank is not None and r.rank < PAGE for r in results) / len(results),
        "typed_keys": typed_keys,
        "toned_keys": toned_keys,
        "keys_per_char": typed_keys / chars,
        "keys_saved_pct": 100 * (1 - typed_keys / toned_keys),
        "keys_saved_with_corrections_pct": 100 * (1 - keys_with_corrections / toned_keys),
        "confusions": dict(collections.Counter(confusion_of(*edit) for edit in edits).most_common()),
        "common_edits": [
            {"target": target, "typed": typed, "count": count}
            for (target, typed), count in collections.Counter(edits).most_common(10)
        ],
        "ms_p50": statistics.median(r.ms for r in results),
        "ms_p95": te.p95([r.ms for r in results]),
    }


# ------------------------------------------------------------ 引擎


def make_clean_engine(model=None):
    """剛安裝好的引擎：沒有個人詞頻（也不會存檔），沒有從訊息學到的英文術語。
    `model`：MLX 模型資料夾；None 用引擎預設的模型。"""
    personal = eg.PersonalModel(os.devnull + ".none")
    kwargs = {"model_id": os.path.abspath(model)} if model else {}
    messages = engine_core.MESSAGES
    engine_core.MESSAGES = ""  # Engine 建立時會讀使用者的訊息檔，換成空路徑就不會打開它
    try:
        return eg.Engine(personal, **kwargs)
    finally:
        engine_core.MESSAGES = messages


def lm_label(args):
    """這次用的語言模型。Python 和 Rust 用同一個 GGUF 檔時，兩邊的名稱相同。"""
    if args.rust:
        return te.lm_label("llama", {}, rust_engine.chosen_gguf(args))
    overrides = {"engine": {"model_id": os.path.abspath(args.model)}} if args.model else {}
    return te.lm_label(eg.lm_backend(), overrides, eg.gguf_model())


def type_cases(engine, cases, style, with_context):
    """每題用 `style` 一次打完、排序一次，回傳各題的 CaseResult。"""
    results = []
    for case in cases:
        if with_context:
            te.start_typing(engine, case.context, case.prev)
        else:
            te.start_typing(engine, "", None)
        ranked, timing = engine.rank(te.STYLES[style](case.reading))
        results.append(score_case(case, style, ranked, timing["total"]))
    return results


# ------------------------------------------------------------ 報告


def render_report(set_name, summaries):
    """`summaries`：{前文條件: {打法: summarize() 的結果}} -> Markdown。"""
    lines = [f"# 使用者體感評測：{set_name}"]
    for condition, by_style in summaries.items():
        first = next(iter(by_style.values()))
        lines += [
            "",
            f"## {CONDITIONS[condition]}（{first['cases']} 題，{first['chars']} 字）",
            "",
            "| 打法 | 每 100 字修正次數 | 嚴格（異體字算錯） | 整句 Top-1 | 整句 Top-4 "
            "| 每字按鍵 | 省下按鍵 | 含選字與重打 | 排序 p50／p95 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for style, s in by_style.items():
            lines.append(
                f"| {STYLE_NAMES[style]}（`{style}`） | {s['edits_per_100_chars']:.1f} "
                f"| {s['strict_edits_per_100_chars']:.1f} | {s['top1_pct']:.1f}% | {s['top4_pct']:.1f}% "
                f"| {s['keys_per_char']:.2f} | {s['keys_saved_pct']:.1f}% "
                f"| {s['keys_saved_with_corrections_pct']:.1f}% | {s['ms_p50']:.0f}／{s['ms_p95']:.0f} ms |"
            )
        lines += ["", "錯字類別（次數），和最常見的錯字（目標→打出）：", ""]
        for style, s in by_style.items():
            confusions = "、".join(f"{name} {count}" for name, count in s["confusions"].items()) or "沒有錯字"
            lines.append(f"- {STYLE_NAMES[style]}：{confusions}")
            if s["common_edits"]:
                examples = "、".join(map(describe_edit, s["common_edits"][:REPORTED_EDITS]))
                lines.append(f"  - {examples}")
    return "\n".join(lines)


def edits_deltas(baseline, summaries):
    """兩份 summaries 都有的打法：[(前文條件, 打法, baseline 的每 100 字修正次數, summaries 的)]。"""
    return [
        (condition, style, baseline[condition][style]["edits_per_100_chars"], s["edits_per_100_chars"])
        for condition, by_style in summaries.items()
        for style, s in by_style.items()
        if style in baseline.get(condition, {})
    ]


def is_within_delta(before, after):
    return abs(after - before) <= MAX_EDITS_DELTA + 1e-9  # 加一點點，剛好差 0.1 時才不會被浮點誤差判成超過


def render_comparison(baseline, current):
    """--compare-to 的報告（Markdown）。兩個參數都是 --out 存的內容。"""
    lines = [
        "## 每 100 字修正次數的差距",
        "",
        f"- 之前：{baseline['engine']}，{baseline['lm']}",
        f"- 這次：{current['engine']}，{current['lm']}",
    ]
    if baseline["lm"] != current["lm"]:
        lines.append("- 注意：兩次的語言模型不同，差距不全是引擎造成的")
    lines += ["", f"| 前文 | 打法 | 之前 | 這次 | 差距 | {MAX_EDITS_DELTA} 以內 |", "| --- | --- | ---: | ---: | ---: | --- |"]
    for condition, style, before, after in edits_deltas(baseline["summaries"], current["summaries"]):
        verdict = "是" if is_within_delta(before, after) else "**否**"
        lines.append(f"| {CONDITIONS[condition]} | {STYLE_NAMES[style]}（`{style}`） | {before:.2f} | {after:.2f} "
                     f"| {after - before:+.2f} | {verdict} |")
    return "\n".join(lines)


def load_baseline(path, digest, conditions, styles):
    """--compare-to 的檔案。題目不同，或少了這次要打的打法，就不能比。"""
    with open(path, encoding="utf-8") as f:
        baseline = json.load(f)
    if baseline.get("cases_digest") != digest:
        sys.exit(f"{path} 打的不是同一批題目（或是舊版存的，沒有記錄題目），請用同樣的 --set 和 --limit 重跑")
    missing = [f"{condition}/{style}" for condition in conditions for style in styles
               if style not in baseline["summaries"].get(condition, {})]
    if missing:
        sys.exit(f"{path} 沒有 {'、'.join(missing)} 的結果")
    return baseline


def describe_edit(edit):
    """summarize() 的 common_edits 裡的一項，例如「再→在 3 次」。"""
    return f"{edit['target'] or '（多字）'}→{edit['typed'] or '（漏字）'} {edit['count']} 次"


def comma_list(allowed):
    """argparse 的 type：逗號分隔、每一項都在 `allowed` 裡。"""

    def parse(text):
        items = [item.strip() for item in text.split(",") if item.strip()]
        unknown = [item for item in items if item not in allowed]
        if unknown or not items:
            raise argparse.ArgumentTypeError(f"要從 {','.join(allowed)} 裡選，不認得 {','.join(unknown) or '空白'}")
        return items

    return parse


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("要是 1 以上的整數")
    return value


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="blind360", help="blind360、pub480 或 JSONL 檔")
    ap.add_argument("--styles", type=comma_list(STYLES), default=list(STYLES))
    ap.add_argument("--conditions", type=comma_list(tuple(CONDITIONS)), default=["with_ctx"])
    ap.add_argument("--limit", type=positive_int, help="只跑平均散布在題組裡的這麼多題（煙霧測試用）")
    ap.add_argument("--model", help="MLX 模型資料夾（預設：引擎的預設模型）")
    ap.add_argument("--out", help="把所有數字存成 JSON")
    ap.add_argument("--save-cases", help="把題目存成 JSONL 就結束，不載入引擎")
    ap.add_argument("--compare-to", type=rust_engine.existing_file, metavar="JSON", help="和之前 --out 存的結果比每 100 字修正次數")
    rust_engine.add_arguments(ap, "量 Rust 引擎，不量 Python 引擎")
    args = ap.parse_args()
    rust_engine.check_arguments(ap, args)
    if args.model and args.rust:
        ap.error("--model 是 MLX 模型；Rust 引擎請用 --rust-gguf")
    if args.model and not os.path.isdir(args.model):
        ap.error(f"沒有模型資料夾 {args.model}")
    if args.model and eg.lm_backend() != "mlx":
        ap.error("--model 只適用 MLX；用 llama.cpp 時請以環境變數 ZHIYIN_GGUF 指定模型")
    return args


def spread(cases, limit):
    """從 `cases` 等距取 `limit` 題，讓每個領域都取得到（題組照領域排列）。"""
    if not limit or limit >= len(cases):
        return cases
    return [cases[i * len(cases) // limit] for i in range(limit)]


def main():
    args = parse_args()
    cases = spread(load_cases(args.set), args.limit)
    if args.save_cases:
        write_jsonl_cases(cases, args.save_cases)
        print(f"{len(cases)} 題存到 {args.save_cases}")
        return
    digest = cases_digest(cases)
    baseline = load_baseline(args.compare_to, digest, args.conditions, args.styles) if args.compare_to else None
    engine = rust_engine.engine_from_arguments(args) if args.rust else make_clean_engine(args.model)
    summaries = {}
    for condition in args.conditions:
        summaries[condition] = {}
        for style in args.styles:
            print(f"打字中：{CONDITIONS[condition]}、{STYLE_NAMES[style]}，{len(cases)} 題", file=sys.stderr, flush=True)
            results = type_cases(engine, cases, style, with_context=condition == "with_ctx")
            summaries[condition][style] = summarize(results)
    set_name = os.path.basename(args.set)
    output = {"set": set_name, "engine": "rust" if args.rust else "python", "lm": lm_label(args),
              "cases_digest": digest, "summaries": summaries}
    print(render_report(set_name, summaries))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
    if baseline:
        print("\n" + render_comparison(baseline, output))
        deltas = edits_deltas(baseline["summaries"], summaries)
        if not all(is_within_delta(before, after) for _, _, before, after in deltas):
            sys.exit(1)


if __name__ == "__main__":
    main()
