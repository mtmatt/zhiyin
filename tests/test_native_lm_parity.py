"""Comprehensive parity tests for native zero-Python Rust `zhiyin-lm` vs Python `tokenizers` / `zhiyin/llama_lm.py`.

Verifies:
1. ZYPLE001 interleaved-row PLE exporter & header/layout integrity (synthetic, always runs; the math check needs llama-cpp-python).
2. 100% exact token-ID parity of Rust `BpeTokenizer` vs Python `tokenizers` across 2,000+ sentences.
3. Layer-0 PLE embedding parity (`max_abs_diff < 1e-4`) vs `zhiyin/llama_lm.py` on Tone-30M & Motif-0.1B.
4. Tree-attention next-token & log-prob parity (RFC M1 criterion: top-10 100% match, log-prob diff < 0.01)
   on both Tone-30M and Motif-0.1B with real PLE enabled.
5. Exact `BPE_TOKEN_HEALING` (`EvalBase::Prev` + Bayes normalization) parity and `trim(Aggressive)` safety.

Runtime model paths are resolved via `ZHIYIN_DATA` (or `<repo>/data`), never hardcoded.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "zhiyin"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from export_ple_native import export_ple_native  # noqa: E402

# The Python reference, zhiyin/llama_lm.py, imports llama-cpp-python, which
# requirements.txt installs only off macOS.
_HAS_LLAMA_CPP = importlib.util.find_spec("llama_cpp") is not None


def _find_data_dir() -> Path | None:
    env = os.environ.get("ZHIYIN_DATA")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    local = ROOT / "data"
    if (local / "models").is_dir():
        return local
    return None


def _find_rust_lib() -> Path | None:
    ext = "dylib" if sys.platform == "darwin" else "so"
    for base in (ROOT / "rust" / "target", ROOT / "rust" / "zhiyin-lm" / "target"):
        for profile in ("release", "debug"):
            p = base / profile / f"libzhiyin_lm.{ext}"
            if p.is_file():
                return p
    return None


def _ensure_rust_lib() -> Path:
    lib = _find_rust_lib()
    if lib is not None:
        return lib
    subprocess.run(
        ["cargo", "build", "--release"],
        cwd=str(ROOT / "rust" / "zhiyin-lm"),
        check=True,
    )
    lib = _find_rust_lib()
    if lib is None:
        raise RuntimeError("Failed to build libzhiyin_lm")
    return lib


def _find_llama_lib() -> str | None:
    env = os.environ.get("ZHIYIN_LLAMA_LIB")
    if env and os.path.isfile(env):
        return env
    try:
        import llama_cpp.llama_cpp as lll

        name = getattr(lll._lib, "_name", None)
        if name and os.path.isfile(name):
            return name
    except Exception:
        pass
    return None


def _load_cdylib() -> ctypes.CDLL:
    lib_path = _ensure_rust_lib()
    cdll = ctypes.CDLL(str(lib_path))

    cdll.zy_lm_last_error.argtypes = []
    cdll.zy_lm_last_error.restype = ctypes.c_char_p

    cdll.zy_tok_open.argtypes = [ctypes.c_char_p]
    cdll.zy_tok_open.restype = ctypes.c_void_p
    cdll.zy_tok_free.argtypes = [ctypes.c_void_p]
    cdll.zy_tok_free.restype = None
    cdll.zy_tok_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    cdll.zy_tok_encode.restype = ctypes.c_int

    cdll.zy_ple_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    cdll.zy_ple_open.restype = ctypes.c_void_p
    cdll.zy_ple_free.argtypes = [ctypes.c_void_p]
    cdll.zy_ple_free.restype = None
    cdll.zy_ple_hidden_dim.argtypes = [ctypes.c_void_p]
    cdll.zy_ple_hidden_dim.restype = ctypes.c_int
    cdll.zy_ple_compute_embd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    cdll.zy_ple_compute_embd.restype = ctypes.c_int

    cdll.zy_lm_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    cdll.zy_lm_open.restype = ctypes.c_void_p
    cdll.zy_lm_free.argtypes = [ctypes.c_void_p]
    cdll.zy_lm_free.restype = None
    cdll.zy_lm_set_tail_healing.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cdll.zy_lm_set_tail_healing.restype = None
    cdll.zy_lm_vocab_size.argtypes = [ctypes.c_void_p]
    cdll.zy_lm_vocab_size.restype = ctypes.c_int
    cdll.zy_lm_reset_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cdll.zy_lm_reset_text.restype = ctypes.c_int
    cdll.zy_lm_feed_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cdll.zy_lm_feed_text.restype = ctypes.c_int
    cdll.zy_lm_last_lp.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    cdll.zy_lm_last_lp.restype = ctypes.c_int
    cdll.zy_lm_eval_tree.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    cdll.zy_lm_eval_tree.restype = ctypes.c_int
    cdll.zy_lm_score_tree.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    cdll.zy_lm_score_tree.restype = ctypes.c_int
    cdll.zy_lm_tail_heal_active.argtypes = [ctypes.c_void_p]
    cdll.zy_lm_tail_heal_active.restype = ctypes.c_int
    cdll.zy_lm_trim.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cdll.zy_lm_trim.restype = None

    return cdll


def _build_tokenizer_corpus() -> list[str]:
    """Generate 2,200+ diverse Traditional Chinese, mixed ASCII, punctuation,
    whitespace, and special-token test strings for exhaustive BPE parity."""
    subjects = [
        "我們", "台灣工程師", "今天早上", "昨天晚上", "這個專案", "系統架構師",
        "開發團隊", "使用者", "產品經理", "語言模型", "注音輸入法", "台北捷運",
        "高鐵列車", "咖啡廳老闆", "同學們", "人工智慧", "作業系統", "編譯器",
    ]
    verbs = [
        "正在討論", "剛剛完成", "決定重新設計", "已經測試過", "希望優化",
        "準備部署", "開始實作", "持續追蹤", "仔細檢查", "成功驗證",
        "暫時保留", "徹底解決", "分析比較", "整理記錄", "快速切換",
    ]
    objects = [
        "記憶體足跡與延遲表現", "原生執行期的詞庫查詢", "樹狀注意力計算流程",
        "跨字詞的斷詞邊界問題", "中英文混打的空白規則", "晚餐要吃牛肉麵還是滷肉飯",
        "週末去陽明山看夜景的行程", "最新版本的功能驗收測試", "手機鍵盤擴充的穩定度",
        "高頻詞彙與罕見異體字", "檔案對映與頁面回收機制", "系統效能分析報告",
    ]
    suffixes = [
        "。", "！", "？", "，大家覺得怎麼樣？", "（詳見第 4.5 節）",
        "「完全一致」", "；同時保留備案。", "，預計下週上線！",
        " --release", " in Rust & Python 3.12", "<|commit|>", " <|commit|>",
    ]
    sentences: list[str] = [
        "",
        " ",
        "  ",
        "   ",
        "\t",
        "\n",
        "\r\n",
        "\n\n",
        "a",
        "Z",
        "0",
        "9",
        "眼",
        "睛",
        "眼睛",
        "<|commit|>",
        "<|endoftext|>",
        "<|key|>",
        "今天<|commit|>明天",
        "<|endoftext|>今天去吃唐揚雞<|commit|>",
        "Hello, world! Don't won't I'm I'VE can't we'll they'd she's",
        "  hello   world  \n\n  test\t\tfoo   \r\nbar  ",
        "剛剛在寫 Python 程式 brew install --cask zhiyin-v1.0.0",
        "價格是 NT$1,250.50（含稅 5%），聯絡信箱 test_user+01@example.com",
        "C++20 / Rust 2021 / Swift 6.0 -> 0.01ms @ 64-node tree!",
        "㐀㐁㐂㐃 豈更車",  # CJK Ext A + CJK Compatibility Ideographs
        "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˉˊˇˋ˙",
        "\U0001F600\U0001F389\U0001F680\u2728",
        "4byte \U0001F600 中間夾雜中文和 English 12345！",
        "a\tb   \nc   d\r\n\r\ne",
    ]
    # Deterministic combinatorial expansion to >2,200 distinct sentences.
    for i, s in enumerate(subjects):
        for j, v in enumerate(verbs):
            for k in range(8):
                o = objects[(i * 3 + j * 5 + k) % len(objects)]
                sf = suffixes[(i + j + k) % len(suffixes)]
                if (i + j + k) % 5 == 0:
                    sent = f"{s}在 {2020 + (i + k) % 7} 年{v}{o}{sf}"
                elif (i + j + k) % 5 == 1:
                    sent = f"請問{s}{v}「{o}」嗎{sf}"
                elif (i + j + k) % 5 == 2:
                    sent = f"{s} {v} CPU/Metal {o} (v{(i % 3) + 1}.{j % 10}){sf}"
                elif (i + j + k) % 5 == 3:
                    sent = f"  {s}，{v}{o}、並回報結果{sf}"
                else:
                    sent = f"{s}{v}{o}{sf}"
                sentences.append(sent)
    assert len(sentences) >= 2100
    return sentences


class TestNativePleExporterSynthetic(unittest.TestCase):
    """Self-contained synthetic tests for ZYPLE001 export + Rust PLE math parity."""

    def test_synthetic_zyple_export_and_math_parity(self):
        from test_llama_ple import _write_minimal_gguf

        rng = np.random.default_rng(1234)
        n_vocab, hidden_dim, gate_dim = 64, 64, 32
        buckets, h2, h3, head_dim = 256, 4, 4, 8
        n_heads = h2 + h3
        ple_dim = n_heads * head_dim

        embd_w = rng.normal(0.0, 0.25, size=(n_vocab, hidden_dim)).astype(np.float32)
        ple_npz = {
            "buckets": np.array(buckets, dtype=np.int64),
            "h2": np.array(h2, dtype=np.int32),
            "h3": np.array(h3, dtype=np.int32),
            "head_dim": np.array(head_dim, dtype=np.int32),
            "rms_norm_eps": np.array(1e-6, dtype=np.float32),
            "w_q": rng.normal(0.0, 0.2, size=(gate_dim, hidden_dim)).astype(np.float16),
            "w_k": rng.normal(0.0, 0.2, size=(gate_dim, ple_dim)).astype(np.float16),
            "w_v": rng.normal(0.0, 0.2, size=(hidden_dim, ple_dim)).astype(np.float16),
            "q_norm": rng.uniform(0.5, 1.5, size=(gate_dim,)).astype(np.float32),
            "k_norm": rng.uniform(0.5, 1.5, size=(gate_dim,)).astype(np.float32),
            "res_scale": np.array(0.12, dtype=np.float32),
        }
        for k in range(n_heads):
            ple_npz[f"table_q_{k}"] = rng.integers(-127, 128, size=(buckets, head_dim), dtype=np.int8)
            ple_npz[f"table_s_{k}"] = rng.uniform(0.001, 0.05, size=(buckets,)).astype(np.float16)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            npz_path = tmp_p / "synth.ple_layer0.npz"
            zyple_path = tmp_p / "synth.zyple"
            gguf_path = tmp_p / "synth.gguf"
            np.savez(npz_path, **ple_npz)
            _write_minimal_gguf(str(gguf_path), embd_w, ttype=8, alignment=32)

            info = export_ple_native(npz_path, zyple_path)
            self.assertEqual(info["tables_offset"] % 16384, 0)
            self.assertEqual(info["row_stride"], 2 + head_dim)
            self.assertEqual(zyple_path.stat().st_size, info["total_size"])

            cdll = _load_cdylib()
            ev = cdll.zy_ple_open(str(zyple_path).encode(), str(gguf_path).encode())
            self.assertTrue(ev, f"zy_ple_open failed: {cdll.zy_lm_last_error()}")
            try:
                self.assertEqual(cdll.zy_ple_hidden_dim(ev), hidden_dim)
                if not _HAS_LLAMA_CPP:
                    self.skipTest("llama-cpp-python not installed (zhiyin/llama_lm.py needs it)")
                import llama_lm

                ref_embd = llama_lm._GGUFEmbeddingTable(str(gguf_path))
                ref_ple = llama_lm.LlamaContextLM._load_ple_layer0(str(npz_path))

                # Build dummy holder to reuse llama_lm exact math methods.
                class _Holder:
                    _ple = ref_ple
                    _embd_table = ref_embd
                    _ple_lookup_np = llama_lm.LlamaContextLM._ple_lookup_np
                    _ple_compute_embd = llama_lm.LlamaContextLM._ple_compute_embd

                holder = _Holder()
                L = 16
                t0 = rng.integers(0, n_vocab, size=L, dtype=np.uint32)
                t1 = rng.integers(0, n_vocab, size=L, dtype=np.int64)
                t2 = rng.integers(0, n_vocab, size=L, dtype=np.int64)
                has_p = np.array([i >= 1 for i in range(L)], dtype=bool)
                has_gp = np.array([i >= 2 for i in range(L)], dtype=bool)

                ref_out = holder._ple_compute_embd(t0.astype(np.int64), t1, t2, has_p, has_gp)

                rust_out = np.empty((L, hidden_dim), dtype=np.float32)
                hp_u8 = has_p.astype(np.uint8)
                hgp_u8 = has_gp.astype(np.uint8)
                rc = cdll.zy_ple_compute_embd(
                    ev,
                    L,
                    t0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    t1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    t2.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    hp_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    hgp_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    rust_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                self.assertEqual(rc, 0)
                max_diff = float(np.max(np.abs(rust_out - ref_out)))
                self.assertLess(max_diff, 1e-5, f"Synthetic PLE max_abs_diff={max_diff}")
                ref_embd.close()
            finally:
                cdll.zy_ple_free(ev)


def _find_native_models_dir(data_dir: Path | None) -> Path | None:
    env = os.environ.get("ZHIYIN_NATIVE_MODELS")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    for cand in (
        ROOT / "build" / "native_models",
        data_dir.parent / "build" / "native_models" if data_dir else None,
    ):
        if cand is not None and cand.is_dir():
            return cand
    return None


def _first_existing(*paths: Path | None) -> Path | None:
    for p in paths:
        if p is not None and p.is_file():
            return p
    return None


_DATA_DIR = _find_data_dir()
_NATIVE_DIR = _find_native_models_dir(_DATA_DIR)
_TONE_TOK = _first_existing(
    _NATIVE_DIR / "tone-30m-tokenizer.json" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-tone-30m-mlx-8bit" / "tokenizer.json" if _DATA_DIR else None,
)
_MOTIF_TOK = _first_existing(
    _NATIVE_DIR / "motif-0.1b-tokenizer.json" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-motif-0.1b-mlx-8bit" / "tokenizer.json" if _DATA_DIR else None,
    _TONE_TOK,
)
# Both models have this tokenizer; the native bundle ships it as models/tokenizer.json.
_ANY_TOK = _first_existing(
    _TONE_TOK,
    _MOTIF_TOK,
    _DATA_DIR / "models" / "tokenizer.json" if _DATA_DIR else None,
)
_TONE_GGUF = _first_existing(
    _NATIVE_DIR / "tone-30m-q8_0.gguf" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-tone-30m-q8_0.gguf" if _DATA_DIR else None,
)
_TONE_NPZ = _first_existing(
    _NATIVE_DIR / "tone-30m-q8_0.ple_layer0.npz" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-tone-30m-q8_0.ple_layer0.npz" if _DATA_DIR else None,
)
_TONE_ZYPLE = _first_existing(
    _NATIVE_DIR / "tone-30m.zyple" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-tone-30m.zyple" if _DATA_DIR else None,
)
_MOTIF_GGUF = _first_existing(
    _NATIVE_DIR / "motif-0.1b-q8_0.gguf" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-motif-0.1b-q8_0.gguf" if _DATA_DIR else None,
)
_MOTIF_NPZ = _first_existing(
    _NATIVE_DIR / "motif-0.1b-q8_0.ple_layer0.npz" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-motif-0.1b-q8_0.ple_layer0.npz" if _DATA_DIR else None,
)
_MOTIF_ZYPLE = _first_existing(
    _NATIVE_DIR / "motif-0.1b.zyple" if _NATIVE_DIR else None,
    _DATA_DIR / "models" / "zhiyin-2.1-motif-0.1b.zyple" if _DATA_DIR else None,
)


def _has_real_models() -> bool:
    return bool(
        _TONE_TOK
        and _TONE_TOK.is_file()
        and _MOTIF_TOK
        and _MOTIF_TOK.is_file()
        and _TONE_GGUF
        and _TONE_GGUF.is_file()
        and _TONE_NPZ
        and _TONE_NPZ.is_file()
        and _MOTIF_GGUF
        and _MOTIF_GGUF.is_file()
        and _MOTIF_NPZ
        and _MOTIF_NPZ.is_file()
    )


@unittest.skipUnless(_ANY_TOK, "Zhiyin-2.1 tokenizer.json absent (set ZHIYIN_DATA)")
class TestNativeTokenizerParity(unittest.TestCase):
    """100% exact token-ID parity between Rust BpeTokenizer and Python tokenizers."""

    def test_2200_sentences_exact_parity(self):
        import tokenizers

        cdll = _load_cdylib()
        py_tok = tokenizers.Tokenizer.from_file(str(_ANY_TOK))
        rs_tok = cdll.zy_tok_open(str(_ANY_TOK).encode())
        self.assertTrue(rs_tok, f"zy_tok_open failed: {cdll.zy_lm_last_error()}")

        sentences = _build_tokenizer_corpus()
        buf_cap = 1024
        buf = (ctypes.c_uint32 * buf_cap)()
        mismatches = []
        try:
            for s in sentences:
                py_ids = py_tok.encode(s, add_special_tokens=False).ids
                n = cdll.zy_tok_encode(rs_tok, s.encode("utf-8"), buf, buf_cap)
                self.assertGreaterEqual(n, 0, f"zy_tok_encode error on {s!r}: {cdll.zy_lm_last_error()}")
                if n > buf_cap:
                    big = (ctypes.c_uint32 * n)()
                    n = cdll.zy_tok_encode(rs_tok, s.encode("utf-8"), big, n)
                    rs_ids = list(big[:n])
                else:
                    rs_ids = list(buf[:n])
                if rs_ids != py_ids:
                    mismatches.append((s, py_ids, rs_ids))
                    if len(mismatches) >= 5:
                        break
        finally:
            cdll.zy_tok_free(rs_tok)

        self.assertEqual(
            len(mismatches),
            0,
            f"Tokenizer mismatches (showing up to 5 of {len(sentences)}): {mismatches}",
        )
        print(f"[PASS] Tokenizer parity: {len(sentences)}/{len(sentences)} exact matches (100.00%)")


@unittest.skipUnless(
    _has_real_models(), "Zhiyin-2.1 models absent (set ZHIYIN_NATIVE_MODELS or ZHIYIN_DATA)"
)
@unittest.skipUnless(_HAS_LLAMA_CPP, "llama-cpp-python not installed (zhiyin/llama_lm.py needs it)")
class TestNativeLmParityRealModels(unittest.TestCase):
    """Real-model parity for Layer-0 PLE embeddings, tree-attention log-probs, and BPE_TOKEN_HEALING."""

    @classmethod
    def setUpClass(cls):
        cls.cdll = _load_cdylib()
        cls.llama_lib = _find_llama_lib()
        cls.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmpdir.name)
        cls.tone_zyple = (
            _TONE_ZYPLE if (_TONE_ZYPLE and _TONE_ZYPLE.is_file()) else (tmp / "tone.zyple")
        )
        cls.motif_zyple = (
            _MOTIF_ZYPLE if (_MOTIF_ZYPLE and _MOTIF_ZYPLE.is_file()) else (tmp / "motif.zyple")
        )
        if not cls.tone_zyple.is_file():
            export_ple_native(_TONE_NPZ, cls.tone_zyple)
        if not cls.motif_zyple.is_file():
            export_ple_native(_MOTIF_NPZ, cls.motif_zyple)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def _check_ple_embedding_parity(self, label: str, gguf_path: Path, npz_path: Path, zyple_path: Path):
        import llama_lm

        ref_embd = llama_lm._GGUFEmbeddingTable(str(gguf_path))
        ref_ple = llama_lm.LlamaContextLM._load_ple_layer0(str(npz_path))

        class _Holder:
            _ple = ref_ple
            _embd_table = ref_embd
            _ple_lookup_np = llama_lm.LlamaContextLM._ple_lookup_np
            _ple_compute_embd = llama_lm.LlamaContextLM._ple_compute_embd

        holder = _Holder()
        ev = self.cdll.zy_ple_open(str(zyple_path).encode(), str(gguf_path).encode())
        self.assertTrue(ev, f"zy_ple_open failed: {self.cdll.zy_lm_last_error()}")
        try:
            dim = self.cdll.zy_ple_hidden_dim(ev)
            self.assertEqual(dim, ref_embd.n_embd)
            rng = np.random.default_rng(77)
            L = 64
            t0 = rng.integers(0, ref_embd.n_vocab, size=L, dtype=np.uint32)
            t1 = rng.integers(0, ref_embd.n_vocab, size=L, dtype=np.int64)
            t2 = rng.integers(0, ref_embd.n_vocab, size=L, dtype=np.int64)
            has_p = np.array([i % 7 != 0 for i in range(L)], dtype=bool)
            has_gp = np.array([i % 7 >= 2 for i in range(L)], dtype=bool)

            ref_out = holder._ple_compute_embd(t0.astype(np.int64), t1, t2, has_p, has_gp)
            rust_out = np.empty((L, dim), dtype=np.float32)
            hp_u8 = has_p.astype(np.uint8)
            hgp_u8 = has_gp.astype(np.uint8)
            rc = self.cdll.zy_ple_compute_embd(
                ev,
                L,
                t0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                t1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                t2.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                hp_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                hgp_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                rust_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            self.assertEqual(rc, 0)
            max_diff = float(np.max(np.abs(rust_out - ref_out)))
            self.assertLess(max_diff, 1e-4, f"{label} PLE max_abs_diff={max_diff}")
            print(f"[PASS] PLE embedding parity ({label}): max_abs_diff={max_diff:.2e} (< 1e-4)")
        finally:
            self.cdll.zy_ple_free(ev)
            ref_embd.close()

    def test_ple_embedding_parity_tone_and_motif(self):
        self._check_ple_embedding_parity("Tone-30M", _TONE_GGUF, _TONE_NPZ, self.tone_zyple)
        self._check_ple_embedding_parity("Motif-0.1B", _MOTIF_GGUF, _MOTIF_NPZ, self.motif_zyple)

    def _check_tree_and_healing_parity(
        self, label: str, gguf_path: Path, zyple_path: Path, tok_path: Path
    ):
        import llama_lm

        # Compare default Metal backend (unmodified llama_lm.py gpu_layers=-1 vs Rust BackendMode::Metal)
        # so both sides execute the identical ggml backend kernels.
        py_lm = llama_lm.LlamaContextLM(str(gguf_path), n_ctx=512, n_threads=4, gpu_layers=-1)
        rs_lm = self.cdll.zy_lm_open(
            str(gguf_path).encode(),
            str(zyple_path).encode(),
            str(tok_path).encode(),
            self.llama_lib.encode() if self.llama_lib else None,
            1,  # BackendMode::Metal matching py_lm(gpu_layers=-1)
            512,
            4,
        )
        self.assertTrue(rs_lm, f"zy_lm_open failed: {self.cdll.zy_lm_last_error()}")
        try:
            vocab = self.cdll.zy_lm_vocab_size(rs_lm)
            self.assertEqual(vocab, py_lm.n_vocab)

            # Disable tail healing first for direct 1:1 parity against llama_lm.py (which has no tail healing).
            self.cdll.zy_lm_set_tail_healing(rs_lm, 0)

            contexts = [
                ("今天去吃", ["晚餐", "午餐", "火鍋", "拉麵", "唐揚雞", "牛肉麵"]),
                ("我覺得這個問題", ["沒有辦法", "可以解決", "非常複雜", "很簡單", "需要討論"]),
                ("剛剛在寫 Python ", ["程式", "腳本", "測試", "code", "script"]),
            ]

            max_top10_lp_diff = 0.0
            max_tree_score_diff = 0.0
            total_top10_checks = 0

            for ctx, cands in contexts:
                py_lm.reset(ctx)
                rc = self.cdll.zy_lm_reset_text(rs_lm, ctx.encode("utf-8"))
                self.assertEqual(rc, 0, f"reset failed: {self.cdll.zy_lm_last_error()}")

                # 1. Compare context next-token top-10 & log-prob diff.
                # Note: llama_lm.py stores _last_lp_np as float16, so cast Rust f32 -> f16
                # for exact tie-preserving top-10 order check, and also verify f32 top-10 set
                # and max abs diff < 0.01 against Python.
                rs_lp0 = np.empty(vocab, dtype=np.float32)
                n_got = self.cdll.zy_lm_last_lp(
                    rs_lm, rs_lp0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), vocab
                )
                self.assertEqual(n_got, vocab)
                py_lp0 = py_lm._last_lp_np.astype(np.float32)

                py_top10 = np.argsort(py_lp0)[-10:][::-1].tolist()
                rs_top10_f16 = np.argsort(rs_lp0.astype(np.float16).astype(np.float32))[-10:][::-1].tolist()
                rs_top10_f32 = np.argsort(rs_lp0)[-10:][::-1].tolist()
                self.assertEqual(rs_top10_f16, py_top10, f"{label} ctx={ctx!r} f16 top-10 mismatch")
                self.assertEqual(set(rs_top10_f32), set(py_top10), f"{label} ctx={ctx!r} f32 top-10 set mismatch")
                diff_top10 = float(np.max(np.abs(rs_lp0[py_top10] - py_lp0[py_top10])))
                max_top10_lp_diff = max(max_top10_lp_diff, diff_top10)
                total_top10_checks += 1

                # 2. Compare raw tree-attention node distributions (multi-depth trie).
                py_prefixes = []
                seen = set()
                for c in cands:
                    ids = py_lm.encode_cand(c)
                    for d in range(1, len(ids) + 1):
                        p = tuple(ids[:d])
                        if p not in seen:
                            seen.add(p)
                            py_prefixes.append(p)
                py_lm._eval_prefixes(py_prefixes)

                p_to_idx = {p: idx for idx, p in enumerate(py_prefixes)}
                toks = np.array([p[-1] for p in py_prefixes], dtype=np.uint32)
                pars = np.array(
                    [-1 if len(p) == 1 else p_to_idx[p[:-1]] for p in py_prefixes],
                    dtype=np.int32,
                )
                rs_tree_lps = np.empty((len(py_prefixes), vocab), dtype=np.float32)
                rc = self.cdll.zy_lm_eval_tree(
                    rs_lm,
                    len(py_prefixes),
                    toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    pars.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    0,  # EvalBase::Current
                    rs_tree_lps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                self.assertEqual(rc, 0, f"eval_tree failed: {self.cdll.zy_lm_last_error()}")

                for idx, p in enumerate(py_prefixes):
                    py_dist = py_lm._prefix_lp[p].astype(np.float32)
                    rs_dist = rs_tree_lps[idx]
                    p_t10 = np.argsort(py_dist)[-10:][::-1].tolist()
                    r_t10_f16 = np.argsort(rs_dist.astype(np.float16).astype(np.float32))[-10:][::-1].tolist()
                    r_t10_f32 = np.argsort(rs_dist)[-10:][::-1].tolist()
                    self.assertEqual(r_t10_f16, p_t10, f"{label} node {p} f16 top-10 mismatch")
                    self.assertEqual(set(r_t10_f32), set(p_t10), f"{label} node {p} f32 top-10 set mismatch")
                    d_t10 = float(np.max(np.abs(rs_dist[p_t10] - py_dist[p_t10])))
                    max_top10_lp_diff = max(max_top10_lp_diff, d_t10)
                    total_top10_checks += 1

                # 3. Compare full score_tree (with commit_weight=0.35).
                py_scores = py_lm.score_tree(cands, commit_weight=0.35)
                c_phrases = (ctypes.c_char_p * len(cands))(*[c.encode("utf-8") for c in cands])
                rs_scores = np.empty(len(cands), dtype=np.float64)
                rc = self.cdll.zy_lm_score_tree(
                    rs_lm,
                    len(cands),
                    c_phrases,
                    0.35,
                    rs_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                self.assertEqual(rc, 0)
                s_diff = float(np.max(np.abs(rs_scores - np.array(py_scores, dtype=np.float64))))
                max_tree_score_diff = max(max_tree_score_diff, s_diff)

            # 4. Verify incremental append (`feed_text`) parity.
            py_lm.reset("今天")
            py_lm.feed("天氣")
            self.assertEqual(self.cdll.zy_lm_reset_text(rs_lm, "今天".encode("utf-8")), 0)
            self.assertEqual(self.cdll.zy_lm_feed_text(rs_lm, "天氣".encode("utf-8")), 0)
            rs_lp_feed = np.empty(vocab, dtype=np.float32)
            self.assertEqual(
                self.cdll.zy_lm_last_lp(
                    rs_lm, rs_lp_feed.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), vocab
                ),
                vocab,
            )
            py_lp_feed = py_lm._last_lp_np.astype(np.float32)
            py_f10 = np.argsort(py_lp_feed)[-10:][::-1].tolist()
            rs_f10_f16 = np.argsort(rs_lp_feed.astype(np.float16).astype(np.float32))[-10:][::-1].tolist()
            rs_f10_f32 = np.argsort(rs_lp_feed)[-10:][::-1].tolist()
            self.assertEqual(rs_f10_f16, py_f10, f"{label} feed_text f16 top-10 mismatch")
            self.assertEqual(set(rs_f10_f32), set(py_f10), f"{label} feed_text f32 top-10 set mismatch")
            max_top10_lp_diff = max(
                max_top10_lp_diff, float(np.max(np.abs(rs_lp_feed[py_f10] - py_lp_feed[py_f10])))
            )
            total_top10_checks += 1

            self.assertLess(max_top10_lp_diff, 0.01, f"{label} top-10 log-prob diff >= 0.01")
            self.assertLess(max_tree_score_diff, 0.01, f"{label} tree score diff >= 0.01")

            # 5. Verify exact BPE_TOKEN_HEALING (`EvalBase::Prev` + Bayes normalization).
            self.cdll.zy_lm_set_tail_healing(rs_lm, 1)
            heal_cases = [
                ("眼", ["睛", "京", "經", "精"], "睛"),
                ("可以，同", ["時", "實", "十", "石"], "時"),
                ("先以這個方案為", ["重", "中", "仲", "眾"], "重"),
            ]
            for ctx, cands, expected_top in heal_cases:
                self.assertEqual(self.cdll.zy_lm_reset_text(rs_lm, ctx.encode("utf-8")), 0)
                self.assertEqual(
                    self.cdll.zy_lm_tail_heal_active(rs_lm),
                    1,
                    f"{label}: expected tail_heal_active=1 for ctx={ctx!r}",
                )
                c_phrases = (ctypes.c_char_p * len(cands))(*[c.encode("utf-8") for c in cands])
                rs_healed = np.empty(len(cands), dtype=np.float64)
                rc = self.cdll.zy_lm_score_tree(
                    rs_lm,
                    len(cands),
                    c_phrases,
                    0.0,
                    rs_healed.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                self.assertEqual(rc, 0)
                best = cands[int(np.argmax(rs_healed))]
                self.assertEqual(
                    best,
                    expected_top,
                    f"{label} BPE_TOKEN_HEALING ctx={ctx!r}: got {best} ({dict(zip(cands, rs_healed))})",
                )

            # Verify EvalBase::Prev raw tree output matches fresh reset(ctx[:-1]) + EvalBase::Current!
            # Context "可以，同": last token is "同", previous context is "可以，".
            self.assertEqual(self.cdll.zy_lm_reset_text(rs_lm, "可以，同".encode("utf-8")), 0)
            merged_tok = py_lm.encode("同時")
            self.assertEqual(len(merged_tok), 1, "Expected 同時 to merge into 1 token")
            prev_tok = np.array(merged_tok, dtype=np.uint32)
            prev_par = np.array([-1], dtype=np.int32)
            rs_prev_lp = np.empty((1, vocab), dtype=np.float32)
            self.assertEqual(
                self.cdll.zy_lm_eval_tree(
                    rs_lm,
                    1,
                    prev_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    prev_par.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    1,  # EvalBase::Prev
                    rs_prev_lp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ),
                0,
            )
            # Reference: reset("可以，") and eval_tree(["同時"]) at Current base!
            py_lm.reset("可以，")
            py_lm._eval_prefixes([tuple(merged_tok)])
            ref_prev_lp = py_lm._prefix_lp[tuple(merged_tok)].astype(np.float32)
            prev_t10_py = np.argsort(ref_prev_lp)[-10:][::-1].tolist()
            prev_t10_rs = np.argsort(rs_prev_lp[0])[-10:][::-1].tolist()
            self.assertEqual(prev_t10_rs, prev_t10_py, f"{label} EvalBase::Prev top-10 mismatch")
            prev_diff = float(np.max(np.abs(rs_prev_lp[0][prev_t10_py] - ref_prev_lp[prev_t10_py])))
            self.assertLess(prev_diff, 0.01, f"{label} EvalBase::Prev diff={prev_diff}")

            # 6. Verify trim(Aggressive) (`madvise(MADV_DONTNEED)`) preserves exact scoring afterwards.
            self.cdll.zy_lm_trim(rs_lm, 1)
            c_phrases = (ctypes.c_char_p * 2)(b"\xe6\x99\x82", b"\xe5\xad\xb8")
            rs_after_trim = np.empty(2, dtype=np.float64)
            self.assertEqual(
                self.cdll.zy_lm_score_tree(
                    rs_lm,
                    2,
                    c_phrases,
                    0.0,
                    rs_after_trim.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ),
                0,
            )
            self.assertTrue(all(math.isfinite(x) for x in rs_after_trim))

            print(
                f"[PASS] Tree-attention + BPE_TOKEN_HEALING parity ({label}): "
                f"{total_top10_checks}/{total_top10_checks} top-10 exact (100%), "
                f"max_top10_lp_diff={max_top10_lp_diff:.5f}, "
                f"max_tree_score_diff={max_tree_score_diff:.5f}, "
                f"prev_base_diff={prev_diff:.5f}"
            )
        finally:
            self.cdll.zy_lm_free(rs_lm)
            py_lm.close()

    def test_tree_attention_and_healing_tone_30m(self):
        self._check_tree_and_healing_parity("Tone-30M", _TONE_GGUF, self.tone_zyple, _TONE_TOK)

    def test_tree_attention_and_healing_motif_01b(self):
        self._check_tree_and_healing_parity("Motif-0.1B", _MOTIF_GGUF, self.motif_zyple, _MOTIF_TOK)


if __name__ == "__main__":
    unittest.main(verbosity=2)
