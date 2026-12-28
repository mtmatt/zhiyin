"""The context LM on llama.cpp (llama-cpp-python), for machines without MLX.

LlamaContextLM offers what engine.Engine uses of lm.ContextLM: a
context kept in the KV cache (reset, feed), the next-token distribution after
it (_last_lp_np), and next-token distributions after the context plus any
token prefixes (_eval_prefixes, cached in _prefix_lp), from which candidates
are scored (first_token, score_tree, score_cached).

Prefixes are evaluated as a tree in one batch, as the MLX version does with
its tree attention: every trie node is one token in sequence `node + 1`,
tagged also with the sequence of each node below it, so it attends to the
context (sequence 0, copied into each node's sequence), its ancestors and
itself, and its logits are the distribution after that prefix.

Zhiyin-2 Layer-0 PLE support:
When a companion INT8 PLE sidecar (`<model_stem>.ple_layer0.npz` or
`<model_dir>/ple_layer0.npz`) sits beside the GGUF file, LlamaContextLM
memory-maps `token_embd.weight` directly from the GGUF file (zero extra disk
duplication, zero external `gguf` runtime dependency), applies the exact
same multi-head 2-gram + 3-gram hash lookup and context gate as `lm.py`,
and feeds the resulting float32 embeddings through `llama_batch.embd` into
standard unmodified `llama.cpp`.
"""

import atexit
import ctypes
import math
import os
import struct
import weakref

import numpy as np

import llama_cpp as ll

# Sequences per context (sequence 0 is the context; each prefix node takes
# one), and so the most nodes in one pass. llama.cpp reserves compute memory
# for that many outputs of the full vocabulary: 64 (with N_CTX) ~0.55 GB.
MAX_SEQ = 64

# KV cells: the engine's context (at most MAX_CONTEXT_CHARS = 400 characters,
# 4 tokens each at worst: byte tokens) plus one tree batch.
N_CTX = 2048

# GGUF metadata value type IDs (GGUF v2/v3 specification)
_GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q8_0 = 8
_GGML_TYPE_BF16 = 30

# Fixed 64-bit primes & seeds shared bit-identically with zhiyin/lm.py and zhiyin/zhiyin2_arch.py
_PLE_P1 = np.int64(0x9E3779B185EBCA87 - (1 << 64))
_PLE_P2 = np.int64(0xC2B2AE3D27D4EB4F - (1 << 64))
_PLE_P3 = np.int64(0x165667B19E3779F9)
_PLE_MASK63 = np.int64(0x7FFFFFFFFFFFFFFF)
_PLE_SEEDS = (
    np.int64(0x243F6A8885A308D3),
    np.int64(0x13198A2E03707344),
    np.int64(0xA4093822299F31D0 - (1 << 64)),
    np.int64(0x082EFA98EC4E6C89),
    np.int64(0x452821E638D01377),
    np.int64(0xBE5466CF34E90C6C - (1 << 64)),
    np.int64(0xC0AC29B7C97C50DD - (1 << 64)),
    np.int64(0x3F84D5B5B5470917),
)


# Every open LM, closed at interpreter exit: ggml-metal aborts the process
# (a crash report each time) if a model is still loaded when it exits.
_open = weakref.WeakSet()


@atexit.register
def _close_all():
    for lm in list(_open):
        lm.close()


def _healable_prev(ch):
    """True when a trailing space after `ch` should be healed (ASCII/Latin/
    digits/punctuation), not after another space or a CJK character."""
    return ch != " " and not ("\u3400" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff")


def _find_ple_sidecar(model_path):
    """Locate companion Layer-0 PLE sidecar for `model_path`, or None."""
    p = str(model_path)
    stem = p[:-5] if p.lower().endswith(".gguf") else p
    cand1 = stem + ".ple_layer0.npz"
    if os.path.isfile(cand1):
        return cand1
    cand2 = os.path.join(os.path.dirname(os.path.abspath(p)), "ple_layer0.npz")
    if os.path.isfile(cand2):
        return cand2
    return None


class _GGUFEmbeddingTable:
    """Zero-dependency mmap reader for `token_embd.weight` inside a GGUF v2/v3 file.

    Supports F32, F16, BF16, and Q8_0 rows, dequantizing only the requested token
    IDs per batch (L <= 64) in pure NumPy.
    """

    def __init__(self, gguf_path):
        with open(gguf_path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"{gguf_path}: not a GGUF file (magic={magic!r})")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"{gguf_path}: unsupported GGUF version {version}")

            alignment = 32
            for _ in range(n_kv):
                klen = struct.unpack("<Q", f.read(8))[0]
                key = f.read(klen)
                vtype = struct.unpack("<I", f.read(4))[0]
                if key == b"general.alignment" and vtype == 4:
                    alignment = struct.unpack("<I", f.read(4))[0]
                else:
                    self._skip_value(f, vtype)

            embd_info = None
            for _ in range(n_tensors):
                nlen = struct.unpack("<Q", f.read(8))[0]
                name = f.read(nlen)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
                ttype, rel_off = struct.unpack("<IQ", f.read(12))
                if name == b"token_embd.weight":
                    embd_info = (dims, ttype, rel_off)

            if embd_info is None:
                raise RuntimeError(f"{gguf_path}: missing token_embd.weight tensor")

            data_start = ((f.tell() + alignment - 1) // alignment) * alignment

        dims, ttype, rel_off = embd_info
        if len(dims) != 2:
            raise ValueError(f"Expected 2D token_embd.weight, got dims={dims}")
        # GGUF stores dims reversed: dims[0] = n_embd (columns), dims[1] = n_vocab (rows)
        self.n_embd = int(dims[0])
        self.n_vocab = int(dims[1])
        self.ttype = int(ttype)
        abs_off = data_start + int(rel_off)

        if self.ttype == _GGML_TYPE_Q8_0:
            if self.n_embd % 32 != 0:
                raise ValueError(f"Q8_0 requires n_embd % 32 == 0, got {self.n_embd}")
            self._n_blocks = self.n_embd // 32
            row_bytes = self._n_blocks * 34
            self._mm = np.memmap(gguf_path, dtype=np.uint8, mode="r", offset=abs_off, shape=(self.n_vocab, row_bytes))
        elif self.ttype == _GGML_TYPE_F16:
            self._mm = np.memmap(gguf_path, dtype=np.float16, mode="r", offset=abs_off, shape=(self.n_vocab, self.n_embd))
        elif self.ttype == _GGML_TYPE_BF16:
            self._mm = np.memmap(gguf_path, dtype=np.uint16, mode="r", offset=abs_off, shape=(self.n_vocab, self.n_embd))
        elif self.ttype == _GGML_TYPE_F32:
            self._mm = np.memmap(gguf_path, dtype=np.float32, mode="r", offset=abs_off, shape=(self.n_vocab, self.n_embd))
        else:
            raise ValueError(f"Unsupported token_embd.weight GGML type {self.ttype} for Layer-0 PLE")

    @classmethod
    def _skip_value(cls, f, vtype):
        if vtype in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[vtype], 1)
        elif vtype == 8:  # STRING
            slen = struct.unpack("<Q", f.read(8))[0]
            f.seek(slen, 1)
        elif vtype == 9:  # ARRAY
            atype, alen = struct.unpack("<IQ", f.read(12))
            if atype in _GGUF_SCALAR_SIZES:
                f.seek(_GGUF_SCALAR_SIZES[atype] * alen, 1)
            else:
                for _ in range(alen):
                    cls._skip_value(f, atype)
        else:
            raise ValueError(f"Unknown GGUF metadata type {vtype}")

    def lookup(self, token_ids):
        """Return dequantized float32 embeddings [L, n_embd] for `token_ids`."""
        idx = np.asarray(token_ids, dtype=np.int64)
        rows = self._mm[idx]
        if self.ttype == _GGML_TYPE_Q8_0:
            blocks = np.ascontiguousarray(rows).reshape(len(idx), self._n_blocks, 34)
            scales = blocks[:, :, :2].copy().view(np.float16).astype(np.float32)  # [L, B, 1]
            qs = blocks[:, :, 2:].view(np.int8).astype(np.float32)  # [L, B, 32]
            return (qs * scales).reshape(len(idx), self.n_embd)
        if self.ttype == _GGML_TYPE_F16:
            return rows.astype(np.float32)
        if self.ttype == _GGML_TYPE_BF16:
            return (rows.astype(np.uint32) << 16).view(np.float32)
        return np.array(rows, dtype=np.float32, copy=True)

    def close(self):
        self._mm = None


class LlamaContextLM:
    _MAX_PREFIX_CACHE = 512

    def __init__(self, model_path, n_ctx=N_CTX, n_batch=MAX_SEQ, n_threads=None, gpu_layers=-1):
        ll.llama_backend_init()
        mparams = ll.llama_model_default_params()
        mparams.n_gpu_layers = gpu_layers
        self.model = ll.llama_model_load_from_file(os.fsencode(model_path), mparams)
        if not self.model:
            raise RuntimeError(f"could not load {model_path}")
        cparams = ll.llama_context_default_params()
        cparams.n_ctx = n_ctx
        cparams.n_batch = n_batch
        cparams.n_ubatch = n_batch
        cparams.n_seq_max = MAX_SEQ
        if not hasattr(cparams, "kv_unified"):  # without it, n_ctx is split per sequence
            raise RuntimeError("llama-cpp-python too old: needs kv_unified (0.3.16 or later)")
        cparams.kv_unified = True  # sequences share cells: copying the context is free
        threads = n_threads or max(1, (os.cpu_count() or 2) // 2)
        cparams.n_threads = threads
        cparams.n_threads_batch = threads
        self.ctx = ll.llama_init_from_model(self.model, cparams)
        if not self.ctx:
            raise RuntimeError("could not create a llama.cpp context")
        self.mem = ll.llama_get_memory(self.ctx)
        self.vocab = ll.llama_model_get_vocab(self.model)
        self.n_vocab = ll.llama_vocab_n_tokens(self.vocab)
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.n_embd = int(ll.llama_model_n_embd(self.model))

        # Optional Zhiyin-2 Layer-0 INT8 PLE sidecar (injects via llama_batch.embd)
        self._ple = None
        self._embd_table = None
        self._ctx_tail = []
        ple_path = _find_ple_sidecar(model_path)
        if ple_path is not None:
            self._ple = self._load_ple_layer0(ple_path)
            self._embd_table = _GGUFEmbeddingTable(model_path)
            if self._embd_table.n_embd != self.n_embd:
                raise RuntimeError(
                    f"GGUF embedding dim mismatch: header={self._embd_table.n_embd}, llama={self.n_embd}"
                )
            self.batch = ll.llama_batch_init(n_batch, self.n_embd, MAX_SEQ)
            self._embd_buf = np.ctypeslib.as_array(self.batch.embd, shape=(n_batch, self.n_embd))
        else:
            self.batch = ll.llama_batch_init(n_batch, 0, MAX_SEQ)
            self._embd_buf = None

        self._ids = {}
        self._prefix_lp = {}  # tuple(token ids) -> np.ndarray(float16, [vocab])
        self._pos = 0  # tokens of context in sequence 0
        self._last_lp_np = None
        self.last_logprobs = None
        self._pending_space = False
        self._can_pend_space = False
        self._space_logz = 0.0
        self._space_tok_ids = self._find_space_tok_ids()
        self.commit_token_id = self._find_special_token(b"<|commit|>")
        _open.add(self)

    @staticmethod
    def _load_ple_layer0(ple_path):
        """Load Zhiyin-2 Layer-0 INT8 PLE sidecar (`ple_layer0.npz`) for NumPy CPU gating."""
        data = np.load(ple_path)
        h2 = int(data["h2"])
        h3 = int(data["h3"])
        n_heads = h2 + h3
        tables_q = [data[f"table_q_{k}"] for k in range(n_heads)]
        tables_s = [data[f"table_s_{k}"].astype(np.float32) for k in range(n_heads)]
        w_q = data["w_q"].astype(np.float32)
        w_k = data["w_k"].astype(np.float32)
        w_v = data["w_v"].astype(np.float32)
        return {
            "buckets": int(data["buckets"]),
            "h2": h2,
            "h3": h3,
            "head_dim": int(data["head_dim"]),
            "eps": float(data["rms_norm_eps"]),
            "w_q_t": np.ascontiguousarray(w_q.T),  # [D, gate_dim]
            "w_k_t": np.ascontiguousarray(w_k.T),  # [ple_dim, gate_dim]
            "w_v_t": np.ascontiguousarray(w_v.T),  # [ple_dim, D]
            "q_norm": data["q_norm"].astype(np.float32),
            "k_norm": data["k_norm"].astype(np.float32),
            "res_scale": float(data["res_scale"]),
            "gate_scale": float(w_q.shape[0]) ** -0.5,
            "tables_q": tables_q,
            "tables_s": tables_s,
        }

    def _ple_lookup_np(self, t0, t1, t2, has_p, has_gp):
        """Bit-identical multi-head 2-gram + 3-gram INT8 PLE gather -> np.float32 [L, ple_dim]."""
        ple = self._ple
        mod = np.int64(ple["buckets"] - 1)
        t0 = np.asarray(t0, dtype=np.int64)
        t1 = np.asarray(t1, dtype=np.int64)
        t2 = np.asarray(t2, dtype=np.int64)
        parts = []
        h2 = ple["h2"]
        with np.errstate(over="ignore"):
            for k in range(h2):
                h = (t1 * _PLE_P1) ^ (t0 * _PLE_P2) ^ _PLE_SEEDS[k]
                h = h ^ (h >> np.int64(33))
                idx = np.where(has_p, ((h & _PLE_MASK63) % mod) + 1, 0)
                q = ple["tables_q"][k][idx].astype(np.float32)
                s = ple["tables_s"][k][idx][:, None]
                parts.append(q * s)
            for k in range(ple["h3"]):
                h = (t2 * _PLE_P1) ^ (t1 * _PLE_P2) ^ (t0 * _PLE_P3) ^ _PLE_SEEDS[h2 + k]
                h = h ^ (h >> np.int64(33))
                idx = np.where(has_gp, ((h & _PLE_MASK63) % mod) + 1, 0)
                q = ple["tables_q"][h2 + k][idx].astype(np.float32)
                s = ple["tables_s"][h2 + k][idx][:, None]
                parts.append(q * s)
        return np.concatenate(parts, axis=-1)

    def _ple_compute_embd(self, t0, t1, t2, has_p, has_gp):
        """Compute gated Layer-0 PLE input embeddings [L, n_embd] in float32."""
        ple = self._ple
        h = self._embd_table.lookup(t0)  # [L, D] float32
        e = self._ple_lookup_np(t0, t1, t2, has_p, has_gp)  # [L, ple_dim] float32
        q = h @ ple["w_q_t"]
        k = e @ ple["w_k_t"]
        eps = ple["eps"]
        q_n = (q / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + eps)) * ple["q_norm"]
        k_n = (k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + eps)) * ple["k_norm"]
        dot = np.sum(q_n * k_n, axis=-1, keepdims=True) * ple["gate_scale"]
        gate = 1.0 / (1.0 + np.exp(-np.clip(dot, -40.0, 40.0)))
        v = e @ ple["w_v_t"]
        return (h + ple["res_scale"] * (gate * v)).astype(np.float32, copy=False)

    def _find_special_token(self, raw):
        """Token ID of an exact special token `raw` (bytes), or None."""
        try:
            buf = (ll.llama_token * 8)()
            n = ll.llama_tokenize(self.vocab, raw, len(raw), buf, 8, False, True)
            if n != 1:
                return None
            tid = int(buf[0])
            pbuf = ctypes.create_string_buffer(64)
            m = ll.llama_token_to_piece(self.vocab, tid, pbuf, 64, 0, True)
            return tid if (m == len(raw) and pbuf.raw[:m] == raw) else None
        except Exception:
            return None

    def _find_space_tok_ids(self):
        """Token IDs whose vocab piece starts with a single leading ASCII space."""
        try:
            buf = ctypes.create_string_buffer(256)
            ids = []
            for tid in range(self.n_vocab):
                n = ll.llama_token_to_piece(self.vocab, tid, buf, 256, 0, False)
                if n > 0:
                    raw = buf.raw[:min(n, 256)]
                    if raw.startswith(b" ") and not raw.startswith(b"  "):
                        ids.append(tid)
            return np.array(ids, dtype=np.int32)
        except Exception:
            return np.empty(0, dtype=np.int32)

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
        vals = lp0[ids].astype(np.float64)
        m = float(vals.max())
        self._space_logz = m + math.log(float(np.exp(vals - m).sum()))

    def encode_cand(self, phrase):
        """Tokenize candidate `phrase`, prepending the pending trailing space if active."""
        return self.encode(" " + phrase) if self._pending_space else self.encode(phrase)

    def close(self):
        """Free the model, context and batch (again: no-op). Call before the
        process exits: ggml-metal aborts at exit if they are still held."""
        if getattr(self, "_embd_table", None) is not None:
            self._embd_table.close()
            self._embd_table = None
        self._embd_buf = None
        if getattr(self, "batch", None) is not None:
            ll.llama_batch_free(self.batch)
            self.batch = None
        if getattr(self, "ctx", None):
            ll.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            ll.llama_model_free(self.model)
            self.model = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------ tokens

    def encode(self, text):
        ids = self._ids.get(text)
        if ids is None:
            raw = text.encode("utf-8")
            buf = (ll.llama_token * (len(raw) + 8))()
            n = ll.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, False)
            if n < 0:
                buf = (ll.llama_token * -n)()
                n = ll.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, False)
            ids = list(buf[:n])
            if len(self._ids) >= 50_000:  # every context and partial text passes here
                self._ids.clear()
            self._ids[text] = ids
        return ids

    def _logprobs(self, i):
        """log-softmax of the logits of batch row i (float32)."""
        ptr = ll.llama_get_logits_ith(self.ctx, i)
        logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).astype(np.float32)
        m = logits.max()
        return logits - (m + np.log(np.exp(logits - m).sum()))

    def _add(self, row, token, pos, seqs, logits):
        b = self.batch
        if self._embd_buf is None:
            b.token[row] = token
        b.pos[row] = pos
        b.n_seq_id[row] = len(seqs)
        for j, s in enumerate(seqs):
            b.seq_id[row][j] = s
        b.logits[row] = logits

    def _decode(self, n):
        self.batch.n_tokens = n
        rc = ll.llama_decode(self.ctx, self.batch)
        if rc != 0:
            raise RuntimeError(f"llama_decode failed ({rc})")

    # ------------------------------------------------------------ context

    def reset(self, text):
        ll.llama_memory_clear(self.mem, True)
        self._pos = 0
        self._ctx_tail = []
        self._prefix_lp.clear()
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
        # the training format.
        eos = ll.llama_vocab_eos(self.vocab)
        ids = ([eos] if eos >= 0 else []) + self.encode(body)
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
        if self._pos + len(ids) > self.n_ctx - MAX_SEQ:  # room for a tree batch
            raise RuntimeError("context too long for the llama.cpp window")
        ple = self._ple
        if ple is not None:
            full = self._ctx_tail + list(ids)
            off_tail = len(self._ctx_tail)
            n = len(ids)
            t0 = np.array(ids, dtype=np.int64)
            t1 = np.array([full[off_tail + i - 1] if (off_tail + i - 1) >= 0 else 0 for i in range(n)], dtype=np.int64)
            t2 = np.array([full[off_tail + i - 2] if (off_tail + i - 2) >= 0 else 0 for i in range(n)], dtype=np.int64)
            has_p = np.array([(off_tail + i - 1) >= 0 for i in range(n)], dtype=bool)
            has_gp = np.array([(off_tail + i - 2) >= 0 for i in range(n)], dtype=bool)
            all_embd = self._ple_compute_embd(t0, t1, t2, has_p, has_gp)
        else:
            all_embd = None

        for start in range(0, len(ids), self.n_batch):
            chunk = ids[start : start + self.n_batch]
            if all_embd is not None:
                self._embd_buf[: len(chunk)] = all_embd[start : start + len(chunk)]
            for i, tok in enumerate(chunk):
                last = start + i == len(ids) - 1
                self._add(i, tok, self._pos + i, (0,), last)
            self._decode(len(chunk))
            self._pos += len(chunk)

        if ple is not None:
            self._ctx_tail = (self._ctx_tail + list(ids))[-2:]
        lp = self._logprobs(len(chunk) - 1)
        self._last_lp_np = lp.astype(np.float16)
        self.last_logprobs = self._last_lp_np
        self._update_space_logz()

    def clear_prefix_cache(self):
        self._prefix_lp.clear()

    # ------------------------------------------------------------ prefixes

    def has_tree_kernel(self):
        return self._last_lp_np is not None

    def warmup_tree(self):
        """Run one full-size tree batch (MAX_SEQ - 1 one-token prefixes), so
        the first real one does not pay for setting up its compute graph."""
        if self._last_lp_np is None:
            return
        top = np.argsort(self._last_lp_np)[-(MAX_SEQ - 1):]
        self._eval_prefixes([(int(t),) for t in top])
        self._prefix_lp.clear()

    def _eval_prefixes(self, prefixes, protect=None):
        """Evaluate (in one tree batch, or a few) the next-token distribution
        after the context plus each prefix not cached yet, and its ancestors.
        `protect`: prefixes the caller still needs, kept from eviction across
        the batches a large request is split into. Returns the number of trie
        nodes evaluated."""
        if protect is None:
            protect = {p[:d] for p in prefixes for d in range(1, len(p) + 1)}
        # A prefix may outlive an ancestor in the cache; scoring reads both.
        missing = [p for p in prefixes if any(p[:d] not in self._prefix_lp for d in range(1, len(p) + 1))]
        if not missing:
            return 0
        nodes, node_id = [], {}
        for p in missing:
            for d in range(1, len(p) + 1):
                anc = p[:d]
                if anc not in node_id:
                    node_id[anc] = len(nodes)
                    nodes.append(anc)
        limit = min(MAX_SEQ - 1, self.n_batch)
        if len(nodes) > limit:  # split: each part brings its own ancestors
            if len(missing) == 1:
                return self._eval_chain(missing[0], protect)
            half = len(missing) // 2
            return self._eval_prefixes(missing[:half], protect) + self._eval_prefixes(missing[half:], protect)
        if self._pos + len(nodes) > self.n_ctx:  # each node takes a cell
            raise RuntimeError("context too long for the llama.cpp window")
        # Each node's sequence holds the context, the node and its ancestors:
        # an ancestor's token carries the sequences of all the nodes under it.
        seqs = [[i + 1] for i in range(len(nodes))]
        for i, p in enumerate(nodes):
            for d in range(1, len(p)):
                seqs[node_id[p[:d]]].append(i + 1)

        if self._ple is not None:
            tail = self._ctx_tail
            n_tail = len(tail)
            t0 = np.empty(len(nodes), dtype=np.int64)
            t1 = np.zeros(len(nodes), dtype=np.int64)
            t2 = np.zeros(len(nodes), dtype=np.int64)
            has_p = np.zeros(len(nodes), dtype=bool)
            has_gp = np.zeros(len(nodes), dtype=bool)
            for i, p in enumerate(nodes):
                t0[i] = p[-1]
                lp_len = len(p)
                if lp_len == 1:
                    if n_tail >= 1:
                        t1[i] = tail[-1]
                        has_p[i] = True
                    if n_tail >= 2:
                        t2[i] = tail[-2]
                        has_gp[i] = True
                elif lp_len == 2:
                    t1[i] = p[0]
                    has_p[i] = True
                    if n_tail >= 1:
                        t2[i] = tail[-1]
                        has_gp[i] = True
                else:
                    t1[i] = p[-2]
                    t2[i] = p[-3]
                    has_p[i] = True
                    has_gp[i] = True
            self._embd_buf[: len(nodes)] = self._ple_compute_embd(t0, t1, t2, has_p, has_gp)

        for i in range(len(nodes)):
            ll.llama_memory_seq_cp(self.mem, 0, i + 1, -1, -1)
        for i, p in enumerate(nodes):
            self._add(i, p[-1], self._pos + len(p) - 1, seqs[i], True)
        try:
            self._decode(len(nodes))
            lps = [self._logprobs(i).astype(np.float16) for i in range(len(nodes))]
        finally:
            for i in range(len(nodes)):
                ll.llama_memory_seq_rm(self.mem, i + 1, -1, -1)
        self._store(nodes, lps, protect)
        return len(nodes)

    def _eval_chain(self, prefix, protect):
        """Evaluate one prefix too long for a tree batch, and its ancestors,
        as a chain in sequence 1 decoded a batch at a time."""
        if self._pos + len(prefix) > self.n_ctx:
            raise RuntimeError("context too long for the llama.cpp window")
        if self._ple is not None:
            full = self._ctx_tail + list(prefix)
            off_tail = len(self._ctx_tail)
            n = len(prefix)
            t0 = np.array(prefix, dtype=np.int64)
            t1 = np.array([full[off_tail + i - 1] if (off_tail + i - 1) >= 0 else 0 for i in range(n)], dtype=np.int64)
            t2 = np.array([full[off_tail + i - 2] if (off_tail + i - 2) >= 0 else 0 for i in range(n)], dtype=np.int64)
            has_p = np.array([(off_tail + i - 1) >= 0 for i in range(n)], dtype=bool)
            has_gp = np.array([(off_tail + i - 2) >= 0 for i in range(n)], dtype=bool)
            all_embd = self._ple_compute_embd(t0, t1, t2, has_p, has_gp)
        else:
            all_embd = None

        ll.llama_memory_seq_cp(self.mem, 0, 1, -1, -1)
        out = []
        try:
            for start in range(0, len(prefix), self.n_batch):
                chunk = prefix[start : start + self.n_batch]
                if all_embd is not None:
                    self._embd_buf[: len(chunk)] = all_embd[start : start + len(chunk)]
                for i, tok in enumerate(chunk):
                    self._add(i, tok, self._pos + start + i, (1,), True)
                self._decode(len(chunk))
                for i in range(len(chunk)):
                    out.append((prefix[: start + i + 1], self._logprobs(i).astype(np.float16)))
        finally:
            ll.llama_memory_seq_rm(self.mem, 1, -1, -1)
        self._store([p for p, _ in out], [lp for _, lp in out], protect)
        return len(out)

    def _store(self, nodes, lps, protect):
        """Cache the distributions after `nodes`, keeping the cache bounded
        without evicting what this call needs."""
        overflow = len(self._prefix_lp) + len(nodes) - self._MAX_PREFIX_CACHE
        if overflow > 0:
            keep = set(nodes) | protect
            for k in list(self._prefix_lp):
                if overflow <= 0:
                    break
                if k not in keep:
                    del self._prefix_lp[k]
                    overflow -= 1
        for p, lp in zip(nodes, lps):
            self._prefix_lp[p] = lp

    def precompute_tokens(self, token_ids):
        if self._last_lp_np is None or not token_ids:
            return 0
        return self._eval_prefixes([(t,) for t in token_ids])

    def has_all_prefixes(self, phrase):
        s = self.encode_cand(phrase)
        return all(tuple(s[:d]) in self._prefix_lp for d in range(1, len(s)))

    def partial_score(self, phrase, commit_weight=0.0):
        """(log-prob sum over cached prefixes, is_exact) for `phrase` (0 GPU work)."""
        lp0 = self._last_lp_np
        if lp0 is None:
            return None, False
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

    def score_cached(self, phrases, commit_weight=0.0):
        lp0 = self._last_lp_np
        logz = self._space_logz
        cid = self.commit_token_id if commit_weight else None
        out = []
        for phrase in phrases:
            s = self.encode_cand(phrase)
            sc = float(lp0[s[0]]) - logz
            for d in range(1, len(s)):
                sc += float(self._prefix_lp[tuple(s[:d])][s[d]])
            if cid is not None:
                sc += commit_weight * float(self._prefix_lp[tuple(s)][cid])
            out.append(sc)
        return out

    def score_tree(self, phrases, commit_weight=0.0):
        if not phrases:
            return []
        cw = commit_weight if (commit_weight and self.commit_token_id is not None) else 0.0
        extra = 1 if cw else 0
        needed, seen = [], set()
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

    score = score_tree

    def first_token(self, phrases):
        seqs = [self.encode_cand(p) for p in phrases]
        firsts = self._last_lp_np[[s[0] for s in seqs]].tolist()
        if self._space_logz:
            firsts = [lp - self._space_logz for lp in firsts]
        return firsts, [len(s) for s in seqs]
