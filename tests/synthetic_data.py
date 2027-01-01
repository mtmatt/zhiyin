"""A minimal McBopomofo lexicon for tests that run engine.Engine offline."""

import os


def write_synthetic_data(data_dir):
    """Write a minimal McBopomofo lexicon so engine.Engine runs offline."""
    mc = os.path.join(data_dir, "mcbopomofo")
    os.makedirs(mc, exist_ok=True)
    with open(os.path.join(mc, "BPMFBase.txt"), "w", encoding="utf-8") as f:
        f.write(
            "我 ㄨㄛˇ wo3 ji3 big5\n"
            "不 ㄅㄨˋ bu4 1j4 big5\n"
            "知 ㄓ zhi 5 big5\n"
            "道 ㄉㄠˋ dao4 2l4 big5\n"
            "你 ㄋㄧˇ ni3 su3 big5\n"
            "好 ㄏㄠˇ hao3 cl3 big5\n"
            "嗎 ㄇㄚ˙ ma5 a87 big5\n"
            "的 ㄉㄜ˙ de5 2k7 big5\n"
            "是 ㄕˋ shi4 g4 big5\n"
        )
    with open(os.path.join(mc, "BPMFMappings.txt"), "w", encoding="utf-8") as f:
        f.write(
            "我不知道 ㄨㄛˇ ㄅㄨˋ ㄓ ㄉㄠˋ\n"
            "我不到 ㄨㄛˇ ㄅㄨˋ ㄉㄠˋ\n"
            "你好 ㄋㄧˇ ㄏㄠˇ\n"
            "你好嗎 ㄋㄧˇ ㄏㄠˇ ㄇㄚ˙\n"
            "知道 ㄓ ㄉㄠˋ\n"
            "不是 ㄅㄨˋ ㄕˋ\n"
        )
    with open(os.path.join(mc, "phrase.occ"), "w", encoding="utf-8") as f:
        f.write(
            "我不知道 5000\n"
            "我不到 100\n"
            "你好 8000\n"
            "你好嗎 1200\n"
            "知道 4000\n"
            "不是 3000\n"
            "你 6000\n"
            "我 9000\n"
            "好 5000\n"
            "是 7000\n"
        )
