"""Unit & parity tests for Zhiyin-2 Layer-0 PLE injection in zhiyin/llama_lm.py."""

import os
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))


def _write_minimal_gguf(path, weight_f32, ttype=8, alignment=32):
    """Write a minimal valid GGUF v3 file containing only `token_embd.weight`."""
    n_vocab, n_embd = weight_f32.shape
    with open(path, "wb") as f:
        # Magic, version=3, n_tensors=1, n_kv=2
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 1, 2))
        # KV 1: general.architecture = "qwen3" (type 8 = STRING)
        k1 = b"general.architecture"
        v1 = b"qwen3"
        f.write(struct.pack("<Q", len(k1)) + k1 + struct.pack("<IQ", 8, len(v1)) + v1)
        # KV 2: general.alignment = alignment (type 4 = UINT32)
        k2 = b"general.alignment"
        f.write(struct.pack("<Q", len(k2)) + k2 + struct.pack("<II", 4, alignment))
        # Tensor info: token_embd.weight, dims=(n_embd, n_vocab), ttype, rel_off=0
        tname = b"token_embd.weight"
        f.write(struct.pack("<Q", len(tname)) + tname)
        f.write(struct.pack("<IQQ", 2, n_embd, n_vocab))
        f.write(struct.pack("<IQ", ttype, 0))
        # Align data section
        pad = (alignment - (f.tell() % alignment)) % alignment
        if pad:
            f.write(b"\x00" * pad)
        if ttype == 0:  # F32
            f.write(np.ascontiguousarray(weight_f32, dtype=np.float32).tobytes())
        elif ttype == 1:  # F16
            f.write(np.ascontiguousarray(weight_f32, dtype=np.float16).tobytes())
        elif ttype == 8:  # Q8_0 (32 elements per block: float16 scale + 32 int8)
            assert n_embd % 32 == 0
            n_blocks = n_embd // 32
            blk = weight_f32.reshape(n_vocab, n_blocks, 32)
            max_abs = np.max(np.abs(blk), axis=-1, keepdims=True)
            d = np.where(max_abs > 0, max_abs / 127.0, 0.0).astype(np.float16)
            d_f32 = d.astype(np.float32)
            q = np.where(d_f32 > 0, np.clip(np.rint(blk / np.where(d_f32 > 0, d_f32, 1.0)), -127, 127), 0).astype(np.int8)
            out = np.empty((n_vocab, n_blocks, 34), dtype=np.uint8)
            out[:, :, :2] = d.view(np.uint8)
            out[:, :, 2:] = q.view(np.uint8)
            f.write(out.tobytes())
        else:
            raise ValueError(f"Unsupported ttype {ttype}")


try:
    import llama_lm  # noqa: E402
    _HAS_LLAMA = True
except Exception:
    llama_lm = None
    _HAS_LLAMA = False


@unittest.skipUnless(_HAS_LLAMA, "llama-cpp-python not installed")
class TestGGUFEmbeddingTableAndSidecar(unittest.TestCase):
    """Self-contained CI tests for pure-NumPy GGUF embedding lookup and sidecar discovery."""

    def test_gguf_embedding_table_f32_f16_q8_0(self):
        rng = np.random.default_rng(42)
        w = rng.normal(0.0, 0.5, size=(16, 64)).astype(np.float32)
        w[0] = 0.0  # verify all-zero row produces finite zeros, never NaNs
        with tempfile.TemporaryDirectory() as tmp:
            for ttype, atol in ((0, 1e-6), (1, 1e-3), (8, 0.02)):
                p = os.path.join(tmp, f"embd_{ttype}.gguf")
                _write_minimal_gguf(p, w, ttype=ttype, alignment=64)
                tbl = llama_lm._GGUFEmbeddingTable(p)
                try:
                    self.assertEqual(tbl.n_vocab, 16)
                    self.assertEqual(tbl.n_embd, 64)
                    got = tbl.lookup([0, 3, 15, 7])
                    self.assertEqual(got.shape, (4, 64))
                    self.assertEqual(got.dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(got)))
                    np.testing.assert_allclose(got, w[[0, 3, 15, 7]], atol=atol)
                finally:
                    tbl.close()

    def test_find_ple_sidecar_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            gg = os.path.join(tmp, "model-q8_0.gguf")
            open(gg, "wb").close()
            self.assertIsNone(llama_lm._find_ple_sidecar(gg))
            # Directory fallback
            dir_side = os.path.join(tmp, "ple_layer0.npz")
            open(dir_side, "wb").close()
            self.assertEqual(llama_lm._find_ple_sidecar(gg), dir_side)
            # Stem-specific sidecar takes precedence over directory fallback
            stem_side = os.path.join(tmp, "model-q8_0.ple_layer0.npz")
            open(stem_side, "wb").close()
            self.assertEqual(llama_lm._find_ple_sidecar(gg), stem_side)


_MOTIF_MLX = os.path.join(ROOT, "data", "models", "zhiyin-2-motif-0.1b-3b-dual-mlx-8bit")
_MOTIF_GGUF = os.path.join(ROOT, "data", "models", "zhiyin-2-motif-0.1b-q8_0.gguf")


def _has_real_zhiyin2_pair():
    if not _HAS_LLAMA:
        return False
    try:
        import mlx.core  # noqa: F401
    except Exception:
        return False
    return os.path.isdir(_MOTIF_MLX) and os.path.isfile(_MOTIF_GGUF)


@unittest.skipUnless(_has_real_zhiyin2_pair(), "Zhiyin-2 MLX and Q8_0 GGUF pair not present")
class TestZhiyin2MlxVsLlamaParity(unittest.TestCase):
    """End-to-end numerical parity between MLX ContextLM and llama.cpp Layer-0 PLE."""

    def test_tokenizer_and_tree_score_parity_cpu(self):
        import lm as mlx_lm_mod

        m_mlx = mlx_lm_mod.ContextLM(_MOTIF_MLX, 64, 64, quantize_bits=8)
        m_gg = llama_lm.LlamaContextLM(_MOTIF_GGUF, gpu_layers=0)
        try:
            self.assertIsNotNone(m_gg._ple)
            self.assertEqual(m_gg.commit_token_id, m_mlx.commit_token_id)
            for txt in ("今天去吃唐揚雞", "剛剛在寫 Python 程式", "我覺得這個問題"):
                self.assertEqual(m_gg.encode(txt), m_mlx.encode(txt))
            cands = ["晚餐", "午餐", "火鍋", "拉麵", "唐揚雞"]
            m_mlx.reset("今天去吃")
            m_gg.reset("今天去吃")
            s_mlx = m_mlx.score_tree(cands, commit_weight=0.35)
            s_gg = m_gg.score_tree(cands, commit_weight=0.35)
            diffs = [abs(a - b) for a, b in zip(s_mlx, s_gg)]
            self.assertLess(float(np.mean(diffs)), 0.15, f"Mean drift too high: {diffs}")
            self.assertLess(float(np.max(diffs)), 0.35, f"Max drift too high: {diffs}")
            self.assertEqual(cands[int(np.argmax(s_mlx))], cands[int(np.argmax(s_gg))])
        finally:
            m_gg.close()


if __name__ == "__main__":
    unittest.main()
