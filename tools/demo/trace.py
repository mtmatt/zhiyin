#!/usr/bin/env python3
"""Type the videos' scenes into the engine and save what it ranks.

Each scene is typed one key at a time, as the input method does: after every
key the engine ranks what has been typed so far, and the first page of
candidates is saved with the page count the macOS panel would show. Two
videos replay the files: the README demo (demo.html, trace.json) and the
promo (promo.html, promo_trace.json; --promo). The candidates and the times
are the engine's own, only the window around them is drawn for the video.

The engine starts with no personal counts and none of the user's messages,
so the videos show what a fresh install ranks. The run stops if anything
opens the user's own files (refuse_personal_files).

Usage: .venv/bin/python tools/demo/trace.py [--promo] [--out FILE]
"""

import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
sys.path.insert(0, os.path.join(ROOT, "evals"))
import platforms  # noqa: E402

PERSONAL_DIRS = tuple(
    folder + os.sep for folder in (os.path.join(ROOT, "data", "personal"), platforms.SUPPORT, platforms.OLD_SUPPORT)
)


def refuse_personal_files(event, args):
    """Audit hook: stop before Python opens one of the user's own files."""
    if event == "open" and isinstance(args[0], str) and os.path.abspath(args[0]).startswith(PERSONAL_DIRS):
        raise PermissionError(f"the videos must not read the user's own files: {args[0]}")


sys.addaudithook(refuse_personal_files)  # before the engine is imported, so it covers all of it
import engine as eg  # noqa: E402
import engine.core as engine_core  # noqa: E402
from engine.zhuyin import DACHEN, KEY_OF  # noqa: E402
import typing_eval as te  # noqa: E402

PAGE = te.PAGE  # candidates per page in the macOS panel (pageSize in InputController.swift)
SERVER_MAX_CANDIDATES = 400  # what ime/server.py sends the panel (MAX_CANDIDATES): its pages end there
NO_FILE = os.devnull + ".none"  # a path that never exists: start empty, read nothing
VERSION = os.path.join(ROOT, "release", "VERSION")

# A scene has the text before the cursor (context) and what its last key must
# rank first (target: the video commits it with Enter), typed in one of three
# ways:
#   style     one of typing_eval's: first (each character's first symbol),
#             full (no tones), butlast (the last character's first symbol
#             only) or tones
#   zhuyin    these symbols in this order, with `meant`, the order they
#             belong in: keys hit out of order
#   raw_keys  these keys, Shift and spaces included: English, or Chinese with
#             English in it, typed with the input method still in Zhuyin mode
# caption is the README demo's line above the window, id the promo's name for
# the scene.
SCENES = [
    {"caption": "每個字只打第一個注音", "context": "", "target": "我不知道", "style": "first"},
    {"caption": "依前文排序", "context": "明天晚上要不要一起", "target": "去看電影", "style": "first"},
    {"caption": "整句打完一次送出（不打聲調）", "context": "", "target": "這個輸入法真的很好用", "style": "full"},
    {"caption": "中英混打，大寫按 Shift", "context": "", "target": "我在 M4 上跑 PyTorch",
     "raw_keys": "jiy9 M4 g;ql PyTorch"},
    {"caption": "注音順序打反，自動救回", "context": "下班記得關", "target": "電腦",
     "zhuyin": "ㄉㄢㄧˋㄋㄠˇ", "meant": "ㄉㄧㄢˋㄋㄠˇ"},
    {"caption": "法律用語，一樣不用打聲調", "context": "律師要我先", "target": "聲請本票裁定", "style": "full"},
    {"caption": "指令也行，不用切換", "context": "", "target": "git commit -m", "raw_keys": "git commit -m"},
]
PROMO_SCENES = [
    {"id": "first", "context": "", "target": "我不知道", "style": "first"},
    # The same two keys after two texts.
    {"id": "context_a", "context": "他們下個月要", "target": "結婚", "style": "first"},
    {"id": "context_b", "context": "明年的工作", "target": "計畫", "style": "first"},
    {"id": "sentence", "context": "", "target": "這個週末想去台南吃牛肉湯", "style": "full"},
    {"id": "mixed", "context": "", "target": "我把程式碼推到 GitHub 了", "raw_keys": "ji18t/ga8wjo2l GitHub xk"},
    {"id": "rescue", "context": "冰箱裡還", "target": "缺什麼", "zhuyin": "ㄩㄑㄝㄕㄇㄣ", "meant": "ㄑㄩㄝㄕㄣㄇ"},
    {"id": "chips", "context": "", "target": "先進封裝", "style": "full"},
    {"id": "health", "context": "先進封裝、", "target": "健保給付", "style": "full"},
    {"id": "law", "context": "先進封裝、健保給付、", "target": "本票裁定", "style": "full"},
    {"id": "themes", "context": "", "target": "今天想換個心情", "style": "full"},
]


def scene_keys(scene, lexicon):
    """The keys the scene types, Shift as an uppercase letter."""
    if "raw_keys" in scene:
        return scene["raw_keys"]
    if "zhuyin" in scene:
        return "".join(KEY_OF[symbol] for symbol in scene["zhuyin"])
    reading = lexicon.fair_reading(lexicon.segment(scene["target"]))
    if reading is None:
        sys.exit(f"no reading for {scene['target']}")
    return "".join(KEY_OF[symbol] for symbol in te.STYLES[scene["style"]](reading))


def places_meant(typed, meant):
    """For each typed symbol, its index in `meant`, the same symbols in the
    right order."""
    if sorted(typed) != sorted(meant):
        sys.exit(f"{typed} and {meant} are not the same symbols")
    free = {symbol: [i for i, m in enumerate(meant) if m == symbol] for symbol in set(meant)}
    return [free[symbol].pop(0) for symbol in typed]


def english_keys(keys, target):
    """The indexes of the keys that type the target's English words, and the
    spaces around them (which are not first tones)."""
    words = {word.lower().replace("'", "") for word in target.split() if word.isascii()}  # dont types don't
    found, start = set(), 0
    for word in keys.split(" "):
        if word.lower() in words:
            found.update(range(max(0, start - 1), min(len(keys), start + len(word) + 1)))
        start += len(word) + 1
    return found


def lm_name():
    """The LM the engine ranks with, by file name, as load_lm picks it."""
    if eg.lm_backend() == "llama":
        return "llama " + os.path.basename(eg.gguf_model())
    if os.path.isdir(eg.MLX_MODEL):
        return "mlx " + os.path.basename(eg.MLX_MODEL)
    return "mlx " + eg.LM_ID


def chip_name():
    """The processor the times were measured on, e.g. Apple M4 Pro (None
    where macOS does not say)."""
    if sys.platform != "darwin":
        return None
    return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()


def type_scene(engine, scene, keys):
    """The scene's keystrokes: each key, the symbols so far, and the first page."""
    # As InputController does: a Shift-typed letter stays itself, every other
    # key is its Zhuyin symbol, and the engine gets the keys too.
    symbols = [DACHEN.get(key, key) for key in keys]
    english = english_keys(keys, scene["target"])
    te.start_typing(engine, scene["context"], None)
    steps = []
    for k in range(1, len(symbols) + 1):
        ranked, timing = engine.rank(symbols[:k], raw_keys=keys[:k])
        step = {
            "key": keys[k - 1],
            "symbols": "".join(symbols[:k]),
            "page": ranked[:PAGE],
            "pages": max(1, math.ceil(min(len(ranked), SERVER_MAX_CANDIDATES) / PAGE)),
            "ms": round(timing["total"], 1),
        }
        if k - 1 in english:
            step["english"] = True
        steps.append(step)
    # The video commits the first candidate with Enter, as the input method
    # does; a scene is only true if that is its target.
    if not ranked or ranked[0] != scene["target"]:
        first = ranked[0] if ranked else None
        sys.exit(f"after its last key {scene['target']!r} is not the first candidate (it is {first!r})")
    return steps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--promo", action="store_true", help="type the promo's scenes, not the README demo's")
    ap.add_argument("--out", help="default: trace.json, or promo_trace.json with --promo, beside this script")
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, "promo_trace.json" if args.promo else "trace.json")
    with open(VERSION, encoding="utf-8") as f:
        version = f.read().strip()

    # Engine.__init__ learns the user's English terms from their own messages,
    # the file engine.core.MESSAGES names; point it, and the counts, at nothing.
    engine_core.MESSAGES = NO_FILE
    lexicon = te.Lexicon()
    engine = eg.Engine(eg.PersonalModel(NO_FILE))

    scenes = []
    for scene in PROMO_SCENES if args.promo else SCENES:
        steps = type_scene(engine, scene, scene_keys(scene, lexicon))
        moved = {"places": places_meant(scene["zhuyin"], scene["meant"])} if "zhuyin" in scene else {}
        scenes.append({**scene, **moved, "steps": steps})
        last = steps[-1]
        print(f"{scene['context']}[{last['symbols']}] {len(steps)} keys, last key {last['ms']} ms, page {last['page']}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"version": version, "lm": lm_name(), "chip": chip_name(), "scenes": scenes}, f,
                  ensure_ascii=False, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
