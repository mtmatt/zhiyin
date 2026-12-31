"""The language models the engine ranks with, and how it reads text.

make_segmenter splits a run of Chinese characters into lexicon words by
unigram frequency, as an IME would; read_messages reads the user's messages
into sentences of such words. load_mlx_model loads a causal LM through
mlx_lm, and ContextLM holds the text before the cursor in its KV cache and
scores many candidates against it at once. engine/ uses all but the loader
itself; the evaluations (evals/), tools/modern_corpus.py,
tools/quantize_mlx.py and ime/import_text.py import them from here, so all
segment and score alike.
"""

import math
import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_stats as cs  # noqa: E402


def _healable_prev(ch):
    """True when a trailing space after `ch` should be healed (ASCII/Latin/
    digits/punctuation), not after another space or a CJK character."""
    return ch != " " and not ("\u3400" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff")


def make_segmenter(readings, occ, max_len=8):
    """Max-probability word segmentation over the lexicon (unigram), as an IME would."""
    total = sum(c for c in occ.values() if c > 0)
    oov_cost = math.log(0.5 / total)

    def segment(run):
        n = len(run)
        best = [0.0] + [-math.inf] * n
        back = [0] * (n + 1)
        for i in range(1, n + 1):
            for j in range(max(0, i - max_len), i):
                word = run[j:i]
                count = occ.get(word, 0)
                if count > 0 and word in readings:
                    s = math.log(count / total)
                elif i - j == 1:
                    s = oov_cost
                else:
                    continue
                if best[j] + s > best[i]:
                    best[i], back[i] = best[j] + s, j
        words, i = [], n
        while i > 0:
            words.append(run[back[i] : i])
            i = back[i]
        return words[::-1]

    return segment


def read_messages(path, segment):
    """Time-ordered JSONL messages -> (older half, newer half) of sentences."""
    import json
    import re

    runs = re.compile(r"[㐀-鿿豈-﫿]+|[^㐀-鿿豈-﫿]+")
    with open(path, encoding="utf-8") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["ts"])
    sents = []
    for row in rows:
        sent = []
        for run in runs.findall(row["text"]):
            if cs.is_cjk(run[0]):
                sent.extend((w, False) for w in segment(run))
            else:
                sent.append((run, False))
        sents.append(sent)
    half = len(sents) // 2
    return sents[:half], sents[half:]


class Tokenizer:
    """A model folder's tokenizer, read by the `tokenizers` package alone:
    the ids mlx_lm's tokenizer gives, without the transformers objects
    around it, which hold the vocabulary twice more (about 100 MB). Method
    names are transformers' own."""

    def __init__(self, folder):
        import json

        import tokenizers

        self._tok = tokenizers.Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        with open(os.path.join(folder, "tokenizer_config.json"), encoding="utf-8") as f:
            config = json.load(f)
        # The config lists tokens tokenizer.json may lack (Qwen3's <think>).
        for token_id, token in sorted(config.get("added_tokens_decoder", {}).items(), key=lambda t: int(t[0])):
            if self._tok.token_to_id(token["content"]) is None:
                self._tok.add_tokens([tokenizers.AddedToken(**token)])
                assert self._tok.token_to_id(token["content"]) == int(token_id), token
        eos = config.get("eos_token")
        if isinstance(eos, dict):  # saved with its flags
            eos = eos["content"]
        self.eos_token_id = None if eos is None else self._tok.token_to_id(eos)
        self.commit_token_id = self._tok.token_to_id("<|commit|>")

    def encode(self, text, add_special_tokens=True):
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids):
        return self._tok.decode(ids, skip_special_tokens=False)

    def convert_ids_to_tokens(self, token_id):
        return self._tok.id_to_token(token_id)

    def get_vocab(self):
        return self._tok.get_vocab()


def load_mlx_model(model_id, quantize_bits=None, group_size=64, return_config=False):
    """(model, Tokenizer[, config]) of `model_id` (a Hugging Face id or a
    local folder), the model through mlx_lm, with its Linear and Embedding layers
    quantized to `quantize_bits` (None: as saved) unless it was saved
    quantized. ContextLM loads this way, and tools/quantize_mlx.py too, so the
    model it saves quantized holds exactly the weights this makes."""
    import resource

    import mlx.core as mx
    import mlx.nn as nn

    # mlx_lm raises the open-file limit to (2048, 4096) on import, which
    # fails in a shell whose hard limit is lower; clamp it to that limit.
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    set_limit = resource.setrlimit

    def clamped(which, limits):
        if which == resource.RLIMIT_NOFILE and hard != resource.RLIM_INFINITY:
            limits = tuple(min(x, hard) for x in limits)
        return set_limit(which, limits)

    resource.setrlimit = clamped
    try:
        from mlx_lm.utils import load_model
    finally:
        resource.setrlimit = set_limit

    folder = model_id
    if not os.path.isdir(folder):
        from huggingface_hub import snapshot_download

        # Only the root's bf16 checkpoint: fnmatch's * also matches the
        # mlx-8bit/ and gguf/ copies Zhiyin's repository keeps beside it.
        folder = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"],
                                   ignore_patterns=["mlx-8bit/*", "gguf/*"])
    model, config = load_model(pathlib.Path(folder))
    tokenizer = Tokenizer(folder)
    if quantize_bits is not None:
        already_q = any(
            isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules()
        )
        if not already_q:
            nn.quantize(model, group_size=group_size, bits=quantize_bits)
            mx.eval(model.parameters())
    return (model, tokenizer, config) if return_config else (model, tokenizer)


class ContextLM:
    """Causal LM holding a KV cache of the context; scores many candidates at once."""

    _TREE_BUCKETS = (8, 16, 32, 64, 128)
    _MAX_PREFIX_CACHE = 512

    def __init__(self, model_id, chunk, cache_limit_mb, quantize_bits=None, group_size=64):
        import mlx.core as mx
        import numpy as np

        # MLX keeps freed GPU buffers for reuse; uncapped, that pool grows with
        # every new batch shape and pushes the machine into swap.
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
        self.model_id = model_id
        self.mx = mx
        self.np = np
        self.model, self.tokenizer = load_mlx_model(model_id, quantize_bits, group_size)
        self.commit_token_id = getattr(self.tokenizer, "commit_token_id", None)
        self.chunk = chunk
        self.cache = None
        self.last_logprobs = None
        self._last_lp_np = None
        self._ids = {}
        self._prefix_lp = {}  # tuple(tok_ids) -> np.ndarray(float16, [V])
        self._k_buf = None
        self._v_buf = None
        self._off = 0
        self._k_cap = 0
        self._kv_dtype = mx.bfloat16
        self._tree_fn = None
        self._inv_freq = None
        self._pending_space = False
        self._can_pend_space = False
        self._space_logz = 0.0
        self._space_tok_ids = self._find_space_tok_ids()
        self._ple = self._load_ple_layer0(model_id)
        self._ctx_tail = []  # last up to 2 context token IDs for Layer-0 PLE tree lookup
        self.tail_healing = False  # enabled by LmScores when tuning.BPE_TOKEN_HEALING is True
        self._prev_last_lp_np = None
        self._prev_ctx_tail = []
        self._prev_prefix_lp = {}
        self._last_tok_id = None
        self._last_tok_text = ""
        self._tail_logz = 0.0
        self._tail_unmerged_shift = 0.0
        self._tail_ready_for = None  # (last_tok_id, id(_prev_last_lp_np), _pending_space)
        self._cjk_prefix_map = None
        self._cjk_id_to_text = None
        self._heal_cache = {}
        self._init_tree_kernel()

    def _load_ple_layer0(self, model_id):
        """Load optional Zhiyin-2/3 Layer-0 PLE sidecar (`ple_mmap/` zero-copy mmap
        INT4/INT8 preferred, falling back to legacy `ple_layer0.npz`)."""
        import json

        np = self.np
        mx = self.mx
        mmap_dir = os.path.join(str(model_id), "ple_mmap")
        if os.path.isdir(mmap_dir) and os.path.isfile(os.path.join(mmap_dir, "ple_meta.json")):
            with open(os.path.join(mmap_dir, "ple_meta.json"), encoding="utf-8") as f:
                meta = json.load(f)
            buckets = int(meta["buckets"])
            h2 = int(meta["h2"])
            h3 = int(meta["h3"])
            head_dim = int(meta["head_dim"])
            ple_bits = int(meta.get("ple_bits", 8))
            n_heads = h2 + h3
            proj = np.load(os.path.join(mmap_dir, "ple_proj.npz"))
            tables_q, tables_s = [], []
            for k in range(n_heads):
                if ple_bits == 4:
                    q_mm = np.memmap(
                        os.path.join(mmap_dir, f"table_q4_{k}.bin"),
                        dtype=np.uint8, mode="r", shape=(buckets, head_dim // 2),
                    )
                else:
                    q_mm = np.memmap(
                        os.path.join(mmap_dir, f"table_q8_{k}.bin"),
                        dtype=np.int8, mode="r", shape=(buckets, head_dim),
                    )
                s_mm = np.memmap(
                    os.path.join(mmap_dir, f"table_s_{k}.bin"),
                    dtype=np.float16, mode="r", shape=(buckets,),
                )
                tables_q.append(q_mm)
                tables_s.append(s_mm)
            return {
                "buckets": buckets,
                "h2": h2,
                "h3": h3,
                "head_dim": head_dim,
                "ple_bits": ple_bits,
                "eps": float(meta.get("rms_norm_eps", 1e-6)),
                "w_q": mx.array(proj["w_q"]),
                "w_k": mx.array(proj["w_k"]),
                "w_v": mx.array(proj["w_v"]),
                "q_norm": mx.array(proj["q_norm"]),
                "k_norm": mx.array(proj["k_norm"]),
                "res_scale": float(proj["res_scale"]),
                "gate_dim": int(proj["w_q"].shape[0]),
                "tables_q": tables_q,
                "tables_s": tables_s,
            }

        ple_path = os.path.join(str(model_id), "ple_layer0.npz")
        if not os.path.isfile(ple_path):
            return None
        data = np.load(ple_path)
        h2 = int(data["h2"])
        h3 = int(data["h3"])
        n_heads = h2 + h3
        tables_q = [data[f"table_q_{k}"] for k in range(n_heads)]
        tables_s = [data[f"table_s_{k}"].astype(np.float32) for k in range(n_heads)]
        return {
            "buckets": int(data["buckets"]),
            "h2": h2,
            "h3": h3,
            "head_dim": int(data["head_dim"]),
            "ple_bits": 8,
            "eps": float(data["rms_norm_eps"]),
            "w_q": mx.array(data["w_q"]),  # [gate_dim, D]
            "w_k": mx.array(data["w_k"]),  # [gate_dim, ple_dim]
            "w_v": mx.array(data["w_v"]),  # [D, ple_dim]
            "q_norm": mx.array(data["q_norm"]),
            "k_norm": mx.array(data["k_norm"]),
            "res_scale": float(data["res_scale"]),
            "gate_dim": int(data["w_q"].shape[0]),
            "tables_q": tables_q,
            "tables_s": tables_s,
        }

    def _ple_gather_head(self, k, idx):
        np = self.np
        ple = self._ple
        s = ple["tables_s"][k][idx].astype(np.float32)[..., None]
        if ple.get("ple_bits", 8) == 4:
            packed = ple["tables_q"][k][idx]
            lo = (packed & 0x0F).astype(np.int8) - 8
            hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
            w = np.empty(idx.shape + (ple["head_dim"],), dtype=np.float32)
            w[..., 0::2] = lo
            w[..., 1::2] = hi
            return w * s
        return ple["tables_q"][k][idx].astype(np.float32) * s

    def _ple_lookup_np(self, t0, t1, t2, has_p, has_gp):
        """Exact bit-identical multi-head 2-gram + 3-gram INT4/INT8 PLE gather -> np.float32 [L, ple_dim]."""
        np = self.np
        ple = self._ple
        mod = np.int64(ple["buckets"] - 1)
        mask63 = np.int64(0x7FFFFFFFFFFFFFFF)
        p1 = np.int64(0x9E3779B185EBCA87 - (1 << 64))
        p2 = np.int64(0xC2B2AE3D27D4EB4F - (1 << 64))
        p3 = np.int64(0x165667B19E3779F9)
        seeds = (
            np.int64(0x243F6A8885A308D3),
            np.int64(0x13198A2E03707344),
            np.int64(0xA4093822299F31D0 - (1 << 64)),
            np.int64(0x082EFA98EC4E6C89),
            np.int64(0x452821E638D01377),
            np.int64(0xBE5466CF34E90C6C - (1 << 64)),
            np.int64(0xC0AC29B7C97C50DD - (1 << 64)),
            np.int64(0x3F84D5B5B5470917),
        )
        t0 = np.asarray(t0, dtype=np.int64)
        t1 = np.asarray(t1, dtype=np.int64)
        t2 = np.asarray(t2, dtype=np.int64)
        parts = []
        h2 = ple["h2"]
        with np.errstate(over="ignore"):
            for k in range(h2):
                h = (t1 * p1) ^ (t0 * p2) ^ seeds[k]
                h = h ^ (h >> np.int64(33))
                idx = np.where(has_p, ((h & mask63) % mod) + 1, 0)
                parts.append(self._ple_gather_head(k, idx))
            for k in range(ple["h3"]):
                h = (t2 * p1) ^ (t1 * p2) ^ (t0 * p3) ^ seeds[h2 + k]
                h = h ^ (h >> np.int64(33))
                idx = np.where(has_gp, ((h & mask63) % mod) + 1, 0)
                parts.append(self._ple_gather_head(h2 + k, idx))
        return np.concatenate(parts, axis=-1)

    def _ple_apply_mx(self, tok_ids_mx, e_np):
        """Compute gated Layer-0 PLE input embeddings `[B, L, D]` in MLX."""
        mx = self.mx
        ple = self._ple
        h = self.model.model.embed_tokens(tok_ids_mx)  # [B, L, D]
        orig_dtype = h.dtype
        e = mx.array(e_np[None, :, :] if e_np.ndim == 2 else e_np).astype(orig_dtype)  # [B, L, ple_dim]
        q_raw = h @ ple["w_q"].astype(orig_dtype).T
        k_raw = e @ ple["w_k"].astype(orig_dtype).T
        q_f = q_raw.astype(mx.float32)
        k_f = k_raw.astype(mx.float32)
        q_n = (q_f * mx.rsqrt(mx.mean(q_f * q_f, axis=-1, keepdims=True) + ple["eps"])) * ple["q_norm"]
        k_n = (k_f * mx.rsqrt(mx.mean(k_f * k_f, axis=-1, keepdims=True) + ple["eps"])) * ple["k_norm"]
        gate = mx.sigmoid(mx.sum(q_n * k_n, axis=-1, keepdims=True) * (ple["gate_dim"] ** -0.5)).astype(orig_dtype)
        v = e @ ple["w_v"].astype(orig_dtype).T
        return h + mx.array(ple["res_scale"], dtype=orig_dtype) * (gate * v)

    def _find_space_tok_ids(self):
        """Token IDs whose vocab piece starts with a single leading ASCII space."""
        sp = self.encode(" ")
        if len(sp) != 1:
            return self.np.empty(0, dtype=self.np.int32)
        sp_piece = self.tokenizer.convert_ids_to_tokens(sp[0])
        ids = sorted(
            tid for piece, tid in self.tokenizer.get_vocab().items()
            if piece.startswith(sp_piece) and not piece.startswith(sp_piece * 2)
        )
        return self.np.array(ids, dtype=self.np.int32)

    def _update_space_logz(self):
        """log P(next token starts with one space | context[:-1]), for Bayes normalization."""
        if not self._pending_space or self._last_lp_np is None or len(self._space_tok_ids) == 0:
            self._space_logz = 0.0
            return
        lp0 = self._last_lp_np
        ids = self._space_tok_ids
        if int(ids[-1]) >= len(lp0):
            ids = ids[ids < len(lp0)]
            if len(ids) == 0:
                self._space_logz = 0.0
                return
        vals = lp0[ids].astype(self.np.float64)
        m = float(vals.max())
        self._space_logz = m + math.log(float(self.np.exp(vals - m).sum()))

    def encode_cand(self, phrase):
        """Tokenize candidate `phrase`, prepending the pending trailing space if active."""
        return self.encode(" " + phrase) if self._pending_space else self.encode(phrase)

    def _ensure_cjk_prefix_map(self):
        """Lazily map every CJK vocab token that is a strict prefix of at least
        one longer CJK vocab token to the sorted array of all vocab token IDs
        starting with it (including itself). Built once (~30 ms)."""
        if self._cjk_prefix_map is not None:
            return
        vocab_size = len(self.tokenizer.get_vocab())
        id_to_text = {}
        by_prefix = {}
        for tid in range(vocab_size):
            s = self.tokenizer.decode([tid])
            if s and all(0x4E00 <= ord(c) <= 0x9FFF for c in s):
                id_to_text[tid] = s
                if len(s) >= 2:
                    for k in range(1, len(s)):
                        by_prefix.setdefault(s[:k], []).append(tid)
        text_to_id = {s: tid for tid, s in id_to_text.items()}
        np = self.np
        prefix_map = {}
        for p, tids in by_prefix.items():
            pid = text_to_id.get(p)
            if pid is not None:
                prefix_map[p] = np.array(sorted(set(tids + [pid])), dtype=np.int32)
        self._cjk_id_to_text = id_to_text
        self._cjk_prefix_map = prefix_map

    def tail_heal_active(self):
        """True when exact Bayes BPE cross-commit token healing is active for
        the current context tail."""
        if (
            not self.tail_healing
            or self._pending_space
            or self._last_tok_id is None
            or self._prev_last_lp_np is None
            or self._off < 2
            or self._tree_fn is None
            or self._k_buf is None
        ):
            return False
        state = (self._last_tok_id, id(self._prev_last_lp_np), self._pending_space)
        if self._tail_ready_for != state:
            self._ensure_cjk_prefix_map()
            self._tail_ready_for = state
            self._heal_cache.clear()
            self._prev_prefix_lp.clear()
            text = self._cjk_id_to_text.get(self._last_tok_id, "")
            ids = self._cjk_prefix_map.get(text) if text else None
            if ids is None:
                self._last_tok_text = ""
                self._tail_logz = 0.0
                self._tail_unmerged_shift = 0.0
            else:
                lp_prev = self._prev_last_lp_np
                if int(ids[-1]) >= len(lp_prev):
                    ids = ids[ids < len(lp_prev)]
                vals = lp_prev[ids].astype(self.np.float64)
                m = float(vals.max())
                logz = m + math.log(float(self.np.exp(vals - m).sum()))
                self._last_tok_text = text
                self._tail_logz = logz
                self._tail_unmerged_shift = float(lp_prev[self._last_tok_id]) - logz
        return bool(self._last_tok_text)

    def _healed_cand(self, phrase):
        """(is_merged, token_ids) for `phrase` when tail_heal_active() is True.
        If `self._last_tok_text + phrase` merges across the boundary into a
        different leading token, returns `(True, merged_ids)`; otherwise
        `(False, encode_cand(phrase))`."""
        entry = self._heal_cache.get(phrase)
        if entry is None:
            merged = self.encode(self._last_tok_text + phrase) if phrase else []
            if merged and merged[0] != self._last_tok_id:
                entry = (True, merged)
            else:
                entry = (False, self.encode_cand(phrase))
            self._heal_cache[phrase] = entry
        return entry

    def _init_tree_kernel(self):
        """Compile a single-pass batch=1 tree-attention kernel if the model
        uses standard Qwen/Llama-style layers with non-traditional RoPE."""
        mx = self.mx
        inner = getattr(self.model, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if not layers or not hasattr(inner, "embed_tokens") or not hasattr(inner, "norm"):
            return
        attn0 = getattr(layers[0], "self_attn", None)
        rope = getattr(attn0, "rope", None) if attn0 is not None else None
        if (
            rope is None
            or getattr(rope, "traditional", False)
            or getattr(rope, "scale", 1.0) != 1.0
            or not hasattr(rope, "dims")
            or not hasattr(rope, "base")
            or not all(hasattr(attn0, a) for a in ("q_proj", "k_proj", "v_proj", "o_proj", "n_heads", "n_kv_heads", "scale"))
        ):
            return

        n_layers = len(layers)
        half = rope.dims // 2
        inv_freq = 1.0 / (rope.base ** (mx.arange(0, rope.dims, 2, dtype=mx.float32) / rope.dims))
        mx.eval(inv_freq)
        self._inv_freq = inv_freq

        use_ple = self._ple is not None

        def tree_forward(inp, mask_arr, cos, sin, *kvs):
            h = inp if use_ple else inner.embed_tokens(inp)
            for idx, layer in enumerate(layers):
                k_ctx = kvs[idx]
                v_ctx = kvs[n_layers + idx]
                x = layer.input_layernorm(h)
                attn = layer.self_attn
                B, L, _ = x.shape
                q = attn.q_proj(x).reshape(B, L, attn.n_heads, -1)
                k = attn.k_proj(x).reshape(B, L, attn.n_kv_heads, -1)
                if hasattr(attn, "q_norm"):
                    q = attn.q_norm(q)
                    k = attn.k_norm(k)
                q = q.transpose(0, 2, 1, 3)
                k = k.transpose(0, 2, 1, 3)
                v = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                q = mx.concatenate(
                    [q[..., :half] * cos - q[..., half:] * sin,
                     q[..., half:] * cos + q[..., :half] * sin],
                    axis=-1,
                )
                k = mx.concatenate(
                    [k[..., :half] * cos - k[..., half:] * sin,
                     k[..., half:] * cos + k[..., :half] * sin],
                    axis=-1,
                )
                k_all = mx.concatenate([k_ctx, k], axis=2)
                v_all = mx.concatenate([v_ctx, v], axis=2)
                out = mx.fast.scaled_dot_product_attention(
                    q, k_all, v_all, scale=attn.scale, mask=mask_arr
                )
                h = h + attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            h = inner.norm(h)
            logits = self._head(h[0]).astype(mx.float32)
            return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        self._tree_fn = mx.compile(tree_forward)

    def encode(self, text):
        ids = self._ids.get(text)
        if ids is None:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(self._ids) >= 50_000:  # every context and partial text passes here
                self._ids.clear()
            self._ids[text] = ids
        return ids

    def _head(self, h):
        m = self.model
        if m.args.tie_word_embeddings:
            return m.model.embed_tokens.as_linear(h)
        return m.lm_head(h)

    def _log_softmax(self, logits):
        logits = logits.astype(self.mx.float32)
        return logits - self.mx.logsumexp(logits, axis=-1, keepdims=True)

    def clear_prefix_cache(self):
        self._prefix_lp.clear()
        self._prev_prefix_lp.clear()

    def _sync_ctx_buffers(self):
        """Expose fixed-capacity KV views (128, 256, ...) so mx.compile never
        recompiles as context grows token by token."""
        if not self.cache or self.cache[0].keys is None:
            self._k_buf = None
            self._v_buf = None
            self._off = 0
            self._k_cap = 0
            return
        off = self.cache[0].offset
        raw_cap = self.cache[0].keys.shape[2]
        cap = 128 if off <= 128 and raw_cap >= 128 else raw_cap
        self._off = off
        self._k_cap = cap
        self._kv_dtype = self.cache[0].keys.dtype
        if cap == raw_cap:
            self._k_buf = [c.keys for c in self.cache]
            self._v_buf = [c.values for c in self.cache]
        else:
            self._k_buf = [c.keys[..., :cap, :] for c in self.cache]
            self._v_buf = [c.values[..., :cap, :] for c in self.cache]

    def reset(self, text):
        from mlx_lm.models.cache import make_prompt_cache

        self.cache = make_prompt_cache(self.model)
        self._prefix_lp.clear()
        self._prev_prefix_lp.clear()
        self._heal_cache.clear()
        self._ctx_tail = []
        self._prev_last_lp_np = None
        self._prev_ctx_tail = []
        self._last_tok_id = None
        self._last_tok_text = ""
        self._tail_ready_for = None
        can_heal = len(self._space_tok_ids) > 0
        if can_heal and text and text.endswith(" ") and len(text) >= 2 and _healable_prev(text[-2]):
            self._pending_space = True
            self._can_pend_space = True
            body = text[:-1]
        else:
            self._pending_space = False
            self._can_pend_space = bool(text) and _healable_prev(text[-1])
            body = text or "\n"
        # Qwen3-Base has no BOS; prepending EOS acts as the position-0 attention
        # sink (fixing distorted empty/short-context probabilities) and matches
        # the LoRA training format (colab/lora_finetune.ipynb).
        eos = self.tokenizer.eos_token_id
        ids = ([eos] if eos is not None else []) + self.encode(body)
        self._feed_ids(ids)

    def feed(self, text):
        if not text:
            return
        can_heal = len(self._space_tok_ids) > 0
        if self._pending_space:
            text = " " + text
            self._pending_space = False
        elif can_heal and text == " " and self._can_pend_space:
            self._pending_space = True
            self._prefix_lp.clear()
            self._update_space_logz()
            return
        if can_heal and text.endswith(" ") and len(text) >= 2 and _healable_prev(text[-2]):
            body = text[:-1]
            self._pending_space = True
            self._can_pend_space = True
        else:
            body = text
            self._pending_space = False
            self._can_pend_space = _healable_prev(text[-1])
        ids = self.encode(body)
        if not ids:
            self._prefix_lp.clear()
            self._update_space_logz()
            return
        self._feed_ids(ids)

    def _feed_ids(self, ids):
        self._prefix_lp.clear()
        self._prev_prefix_lp.clear()
        self._heal_cache.clear()
        self._tail_ready_for = None
        prev_lp_before = self._last_lp_np
        prev_tail_before = list(self._ctx_tail)
        if self._ple is not None:
            np = self.np
            n = len(ids)
            full = self._ctx_tail + list(ids)
            off_tail = len(self._ctx_tail)
            t0 = np.array(ids, dtype=np.int64)
            t1 = np.array([full[off_tail + i - 1] if (off_tail + i - 1) >= 0 else 0 for i in range(n)], dtype=np.int64)
            t2 = np.array([full[off_tail + i - 2] if (off_tail + i - 2) >= 0 else 0 for i in range(n)], dtype=np.int64)
            has_p = np.array([(off_tail + i - 1) >= 0 for i in range(n)], dtype=bool)
            has_gp = np.array([(off_tail + i - 2) >= 0 for i in range(n)], dtype=bool)
            e_np = self._ple_lookup_np(t0, t1, t2, has_p, has_gp)
            emb = self._ple_apply_mx(self.mx.array([ids]), e_np)
            h = self.model.model(None, cache=self.cache, input_embeddings=emb)
            self._ctx_tail = (self._ctx_tail + list(ids))[-2:]
        else:
            h = self.model.model(self.mx.array([ids]), cache=self.cache)
        lp = self._log_softmax(self._head(h[0, -1]))
        lp_prev = self._log_softmax(self._head(h[0, -2])) if len(ids) >= 2 else None
        self._prev_ctx_tail = (prev_tail_before + list(ids[:-1]))[-2:] if len(ids) >= 2 else prev_tail_before
        self._sync_ctx_buffers()
        to_eval = [lp]
        if lp_prev is not None:
            to_eval.append(lp_prev)
        if self._k_buf is not None:
            to_eval.extend(self._k_buf)
            to_eval.extend(self._v_buf)
        self.mx.eval(*to_eval)
        self.last_logprobs = lp
        self._last_lp_np = self.np.array(lp, copy=False)
        self._prev_last_lp_np = self.np.array(lp_prev, copy=False) if lp_prev is not None else prev_lp_before
        self._last_tok_id = int(ids[-1])
        self._update_space_logz()

    def warmup_tree(self, buckets=(8, 16, 32, 64, 128)):
        """Pre-compile the common tree-attention shapes and CJK BPE prefix
        table at startup so live keystrokes and long sentences never pay
        Metal JIT compilation or 32K vocab decoding latency."""
        self._ensure_cjk_prefix_map()
        if self._tree_fn is None or self._k_buf is None:
            return
        for b in buckets:
            self._eval_prefixes([(i,) for i in range(1, b + 1)])
            self._prefix_lp.clear()

    def release_idle_cache(self):
        """Free Metal reusable allocator buffers (~64 MiB) during typing idle
        without unloading model weights or compiled kernels."""
        mx = getattr(self, "mx", None)
        if mx is not None and hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def _expanded_cache(self, batch):
        from mlx_lm.models.cache import KVCache

        mx = self.mx
        out = []
        for c in self.cache:
            keys, values, offset = c.state
            kc = KVCache()
            kc.state = (
                mx.repeat(keys[..., :offset, :], batch, axis=0),
                mx.repeat(values[..., :offset, :], batch, axis=0),
                offset,
            )
            out.append(kc)
        return out

    def _select_rows(self, cache, rows):
        """A batch cache holding, in order, the given rows of `cache`."""
        from mlx_lm.models.cache import KVCache

        mx = self.mx
        out = []
        for c in cache:
            keys, values, offset = c.state
            kc = KVCache()
            kc.state = (
                mx.take(keys[..., :offset, :], rows, axis=0),
                mx.take(values[..., :offset, :], rows, axis=0),
                offset,
            )
            out.append(kc)
        return out

    def _eval_prefixes(self, prefixes, *, use_prev=False):
        """Run one compiled batch=1 tree-attention pass for every prefix in
        `prefixes` not yet cached in `_prefix_lp` (or `_prev_prefix_lp` when
        `use_prev=True` for BPE cross-commit token healing).
        Returns the number of trie nodes evaluated on GPU."""
        pfx_cache = self._prev_prefix_lp if use_prev else self._prefix_lp
        # A prefix may outlive an ancestor in the cache; scoring reads both.
        missing = [p for p in prefixes if any(p[:d] not in pfx_cache for d in range(1, len(p) + 1))]
        if not missing:
            return 0
        nodes = []
        node_id = {}
        for p in missing:
            for d in range(1, len(p) + 1):
                anc = p[:d]
                if anc not in node_id:
                    node_id[anc] = len(nodes)
                    nodes.append(anc)
        M = len(nodes)
        M_pad = next((b for b in self._TREE_BUCKETS if b >= M), ((M + 31) // 32) * 32)
        off = (self._off - 1) if use_prev else self._off
        cap = self._k_cap
        np = self.np
        mx = self.mx

        tok_arr = np.zeros((1, M_pad), dtype=np.int32)
        pos_arr = np.full(M_pad, off, dtype=np.int32)
        mask_np = np.zeros((1, 1, M_pad, cap + M_pad), dtype=np.bool_)
        mask_np[0, 0, :, :off] = True
        for i, p in enumerate(nodes):
            tok_arr[0, i] = p[-1]
            pos_arr[i] = off + len(p) - 1
            for d in range(1, len(p) + 1):
                mask_np[0, 0, i, cap + node_id[p[:d]]] = True
        for i in range(M, M_pad):
            mask_np[0, 0, i, cap + i] = True

        toks = mx.array(tok_arr)
        mask_arr = mx.array(mask_np)
        pos = mx.array(pos_arr)
        freqs = pos[:, None].astype(mx.float32) * self._inv_freq[None, :]
        cos = mx.cos(freqs).astype(self._kv_dtype)[None, None, :, :]
        sin = mx.sin(freqs).astype(self._kv_dtype)[None, None, :, :]

        if self._ple is not None:
            t0 = tok_arr[0].astype(np.int64)
            t1 = np.zeros(M_pad, dtype=np.int64)
            t2 = np.zeros(M_pad, dtype=np.int64)
            has_p = np.zeros(M_pad, dtype=bool)
            has_gp = np.zeros(M_pad, dtype=bool)
            tail = self._prev_ctx_tail if use_prev else self._ctx_tail
            lt = len(tail)
            for i, p in enumerate(nodes):
                lp_len = len(p)
                if lp_len >= 2:
                    t1[i] = p[-2]
                    has_p[i] = True
                elif lt >= 1:
                    t1[i] = tail[-1]
                    has_p[i] = True
                if lp_len >= 3:
                    t2[i] = p[-3]
                    has_gp[i] = True
                elif lp_len == 2 and lt >= 1:
                    t2[i] = tail[-1]
                    has_gp[i] = True
                elif lp_len == 1 and lt >= 2:
                    t2[i] = tail[-2]
                    has_gp[i] = True
            e_np = self._ple_lookup_np(t0, t1, t2, has_p, has_gp)
            tree_inp = self._ple_apply_mx(toks, e_np)
        else:
            tree_inp = toks

        lp = self._tree_fn(tree_inp, mask_arr, cos, sin, *self._k_buf, *self._v_buf)
        lp16 = lp[:M].astype(mx.float16)
        mx.eval(lp16)
        lp_np = np.array(lp16, copy=False)

        # Keep cache bounded without ever evicting nodes needed by this call:
        # the new ones and every requested prefix with its ancestors, cached
        # or not.
        overflow = len(pfx_cache) + M - self._MAX_PREFIX_CACHE
        if overflow > 0:
            keep = set(nodes) | {p[:d] for p in prefixes for d in range(1, len(p) + 1)}
            for k in list(pfx_cache):
                if overflow <= 0:
                    break
                if k not in keep:
                    del pfx_cache[k]
                    overflow -= 1
        for i, p in enumerate(nodes):
            pfx_cache[p] = lp_np[i]
        return M

    def precompute_tokens(self, token_ids):
        """Speculatively evaluate single-token prefixes and cache their next-token
        log-probabilities for subsequent keystrokes."""
        if self._tree_fn is None or self._k_buf is None or not token_ids:
            return 0
        return self._eval_prefixes([(t,) for t in token_ids])

    def has_tree_kernel(self):
        """Whether score_tree and _eval_prefixes run the compiled tree pass
        (a context is fed and the kernel built)."""
        return self._tree_fn is not None and self._k_buf is not None

    def has_all_prefixes(self, phrase):
        """True if every multi-token prefix of `phrase` is already cached."""
        if self._tree_fn is None:
            return False
        s = self.encode_cand(phrase)
        return all(tuple(s[:d]) in self._prefix_lp for d in range(1, len(s)))

    def partial_score(self, phrase, commit_weight=0.0):
        """(log-prob sum over cached prefixes, is_exact) for `phrase` (0 GPU work).

        Every uncached token has log-probability <= 0, so the partial sum is an
        exact score when every prefix is cached and a valid upper bound otherwise."""
        lp0 = self._last_lp_np
        if lp0 is None or self._tree_fn is None:
            return None, False
        if self.tail_heal_active():
            merged, s = self._healed_cand(phrase)
            if merged:
                sc = float(self._prev_last_lp_np[s[0]]) - self._tail_logz
                pfx = self._prev_prefix_lp
            else:
                sc = float(lp0[s[0]]) - self._space_logz + self._tail_unmerged_shift
                pfx = self._prefix_lp
        else:
            s = self.encode_cand(phrase)
            sc = float(lp0[s[0]]) - self._space_logz
            pfx = self._prefix_lp
        exact = True
        for d in range(1, len(s)):
            dist = pfx.get(tuple(s[:d]))
            if dist is not None:
                sc += float(dist[s[d]])
            else:
                exact = False
        if commit_weight and self.commit_token_id is not None:
            dist = pfx.get(tuple(s))
            if dist is not None:
                sc += commit_weight * float(dist[self.commit_token_id])
            else:
                exact = False
        return sc, exact

    def score_cached(self, phrases, commit_weight=0.0, heal=False):
        """Exact log P(phrase | context) for phrases whose prefixes are already
        in `_prefix_lp` (or `_prev_prefix_lp` when `heal=True`; pure CPU lookup,
        zero GPU work)."""
        lp0 = self._last_lp_np
        pfx_cur = self._prefix_lp
        logz = self._space_logz
        cid = self.commit_token_id if commit_weight else None
        use_heal = heal and self.tail_heal_active()
        out = []
        for phrase in phrases:
            if use_heal:
                merged, s = self._healed_cand(phrase)
                if merged:
                    sc = float(self._prev_last_lp_np[s[0]]) - self._tail_logz
                    pfx = self._prev_prefix_lp
                else:
                    sc = float(lp0[s[0]]) - logz + self._tail_unmerged_shift
                    pfx = pfx_cur
            else:
                s = self.encode_cand(phrase)
                sc = float(lp0[s[0]]) - logz
                pfx = pfx_cur
            for d in range(1, len(s)):
                sc += float(pfx[tuple(s[:d])][s[d]])
            if cid is not None:
                sc += commit_weight * float(pfx[tuple(s)][cid])
            out.append(sc)
        return out

    def _score_tree_fallback(self, phrases):
        mx = self.mx
        seqs = [self.encode_cand(p) for p in phrases]
        scores = self.last_logprobs[mx.array([s[0] for s in seqs])].tolist()
        if self._space_logz:
            scores = [sc - self._space_logz for sc in scores]
        prefixes = sorted({tuple(s[:1]) for s in seqs if len(s) > 1})
        cache = self._expanded_cache(len(prefixes)) if prefixes else None
        depth = 1
        while prefixes:
            row = {p: i for i, p in enumerate(prefixes)}
            tok_mx = mx.array([[p[-1]] for p in prefixes])
            if self._ple is not None:
                np = self.np
                n_p = len(prefixes)
                t0 = np.array([p[-1] for p in prefixes], dtype=np.int64)[:, None]
                t1 = np.zeros((n_p, 1), dtype=np.int64)
                t2 = np.zeros((n_p, 1), dtype=np.int64)
                has_p = np.zeros((n_p, 1), dtype=bool)
                has_gp = np.zeros((n_p, 1), dtype=bool)
                tail = self._ctx_tail
                lt = len(tail)
                for idx_p, p in enumerate(prefixes):
                    lp_len = len(p)
                    if lp_len >= 2:
                        t1[idx_p, 0] = p[-2]
                        has_p[idx_p, 0] = True
                    elif lt >= 1:
                        t1[idx_p, 0] = tail[-1]
                        has_p[idx_p, 0] = True
                    if lp_len >= 3:
                        t2[idx_p, 0] = p[-3]
                        has_gp[idx_p, 0] = True
                    elif lp_len == 2 and lt >= 1:
                        t2[idx_p, 0] = tail[-1]
                        has_gp[idx_p, 0] = True
                    elif lp_len == 1 and lt >= 2:
                        t2[idx_p, 0] = tail[-2]
                        has_gp[idx_p, 0] = True
                e_np = self._ple_lookup_np(t0, t1, t2, has_p, has_gp)
                h = self.model.model(None, cache=cache, input_embeddings=self._ple_apply_mx(tok_mx, e_np))
            else:
                h = self.model.model(tok_mx, cache=cache)
            lp = self._log_softmax(self._head(h[:, 0, :]))  # one row per prefix
            need = [(i, row[tuple(s[:depth])], s[depth]) for i, s in enumerate(seqs) if len(s) > depth]
            got = lp[mx.array([r for _, r, _ in need]), mx.array([t for _, _, t in need])].tolist()
            for (i, _, _), value in zip(need, got):
                scores[i] += value
            longer = sorted({tuple(s[: depth + 1]) for s in seqs if len(s) > depth + 1})
            if longer:
                cache = self._select_rows(cache, mx.array([row[p[:-1]] for p in longer]))
            prefixes = longer
            depth += 1
        return scores

    def score_tree(self, phrases, commit_weight=0.0):
        """score(), computed over a trie of the phrases' tokens.

        Uses a single compiled batch=1 tree-attention pass over all uncached
        trie prefixes (zero KV-cache copying) and caches per-prefix next-token
        log-probabilities across keystrokes of the same context.
        """
        if not phrases:
            return []
        cw = commit_weight if (commit_weight and self.commit_token_id is not None) else 0.0
        if self._tree_fn is None or self._k_buf is None:
            return self._score_tree_fallback(phrases)
        extra = 1 if cw else 0
        if self.tail_heal_active():
            needed_cur, seen_cur = [], set()
            needed_prev, seen_prev = [], set()
            for phrase in phrases:
                merged, s = self._healed_cand(phrase)
                target_list, target_seen = (needed_prev, seen_prev) if merged else (needed_cur, seen_cur)
                for d in range(1, len(s) + extra):
                    p = tuple(s[:d])
                    if p not in target_seen:
                        target_seen.add(p)
                        target_list.append(p)
            if needed_cur:
                self._eval_prefixes(needed_cur)
            if needed_prev:
                self._eval_prefixes(needed_prev, use_prev=True)
            return self.score_cached(phrases, commit_weight=cw, heal=True)
        needed = []
        seen = set()
        for phrase in phrases:
            s = self.encode_cand(phrase)
            for d in range(1, len(s) + extra):
                p = tuple(s[:d])
                if p not in seen:
                    seen.add(p)
                    needed.append(p)
        if needed:
            self._eval_prefixes(needed)
        return self.score_cached(phrases, commit_weight=cw)

    def first_token(self, phrases):
        """(log P(first token | context), token count) for each phrase.

        Free once the context is fed: the first token's log-probability is
        exact for a one-token phrase and an upper bound of score() for longer
        ones, since each further token only lowers it.
        """
        if self.tail_heal_active():
            lp0 = self._last_lp_np
            lp_prev = self._prev_last_lp_np
            logz = self._space_logz
            t_logz = self._tail_logz
            t_shift = self._tail_unmerged_shift
            firsts, lens = [], []
            for p in phrases:
                merged, s = self._healed_cand(p)
                if merged:
                    firsts.append(float(lp_prev[s[0]]) - t_logz)
                else:
                    firsts.append(float(lp0[s[0]]) - logz + t_shift)
                lens.append(len(s))
            return firsts, lens
        seqs = [self.encode_cand(p) for p in phrases]
        if self._last_lp_np is not None:
            firsts = self._last_lp_np[[s[0] for s in seqs]].tolist()
        else:
            firsts = self.last_logprobs[self.mx.array([s[0] for s in seqs])].tolist()
        if self._space_logz:
            firsts = [lp - self._space_logz for lp in firsts]
        return firsts, [len(s) for s in seqs]

    def score(self, phrases):
        """log P(phrase | context) for each phrase (sum over its tokens)."""
        if self._tree_fn is not None and self._k_buf is not None:
            return self.score_tree(phrases)
        mx = self.mx
        seqs = [self.encode_cand(p) for p in phrases]
        scores = self.last_logprobs[mx.array([s[0] for s in seqs])].tolist()
        if self._space_logz:
            scores = [sc - self._space_logz for sc in scores]
        multi = [i for i, s in enumerate(seqs) if len(s) > 1]
        for start in range(0, len(multi), self.chunk):
            rows = multi[start : start + self.chunk]
            width = max(len(seqs[i]) for i in rows) - 1
            inputs, targets, mask = [], [], []
            for i in rows:
                s = seqs[i]
                pad = width - (len(s) - 1)
                inputs.append(s[:-1] + [0] * pad)  # right padding: causal, harmless
                targets.append(s[1:] + [0] * pad)
                mask.append([1.0] * (len(s) - 1) + [0.0] * pad)
            inp_mx = mx.array(inputs)
            if self._ple is not None:
                np = self.np
                n_r = len(inputs)
                t0 = np.asarray(inputs, dtype=np.int64)
                t1 = np.zeros_like(t0)
                t2 = np.zeros_like(t0)
                has_p = np.zeros((n_r, width), dtype=bool)
                has_gp = np.zeros((n_r, width), dtype=bool)
                tail = self._ctx_tail
                lt = len(tail)
                if width > 1:
                    t1[:, 1:] = t0[:, :-1]
                    has_p[:, 1:] = True
                if lt >= 1:
                    t1[:, 0] = tail[-1]
                    has_p[:, 0] = True
                if width > 2:
                    t2[:, 2:] = t0[:, :-2]
                    has_gp[:, 2:] = True
                if width > 1 and lt >= 1:
                    t2[:, 1] = tail[-1]
                    has_gp[:, 1] = True
                if lt >= 2:
                    t2[:, 0] = tail[-2]
                    has_gp[:, 0] = True
                e_np = self._ple_lookup_np(t0, t1, t2, has_p, has_gp)
                h = self.model.model(
                    None, cache=self._expanded_cache(n_r), input_embeddings=self._ple_apply_mx(inp_mx, e_np)
                )
            else:
                h = self.model.model(
                    inp_mx, cache=self._expanded_cache(len(rows))
                )
            lp = self._log_softmax(self._head(h))
            picked = mx.take_along_axis(lp, mx.array(targets)[..., None], axis=-1)
            extra = (picked[..., 0] * mx.array(mask)).sum(axis=1).tolist()
            for i, e in zip(rows, extra):
                scores[i] += e
        return scores

