"""The language models the engine ranks with, and how it reads text.

make_segmenter splits a run of Chinese characters into lexicon words by
unigram frequency, as an IME would; read_messages reads the user's messages
into sentences of such words. load_mlx_model loads a causal LM through
mlx_lm, and ContextLM holds the text before the cursor in its KV cache and
scores many candidates against it at once. engine.py uses all but the loader
itself; the evaluations (evals/), tools/modern_corpus.py,
tools/quantize_mlx.py and ime/import_text.py import them from here, so all
segment and score alike.
"""

import math
import os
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


def load_mlx_model(model_id, quantize_bits=None, group_size=64, return_config=False):
    """(model, tokenizer[, config]) of `model_id` (a Hugging Face id or a
    local folder) through mlx_lm, with its Linear and Embedding layers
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
        from mlx_lm import load
    finally:
        resource.setrlimit = set_limit

    model, tokenizer, config = load(model_id, return_config=True)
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

    _TREE_BUCKETS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    _MAX_PREFIX_CACHE = 192

    def __init__(self, model_id, chunk, cache_limit_mb, quantize_bits=None, group_size=64):
        import mlx.core as mx
        import numpy as np

        # MLX keeps freed GPU buffers for reuse; uncapped, that pool grows with
        # every new batch shape and pushes the machine into swap.
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
        self.mx = mx
        self.np = np
        self.model, self.tokenizer = load_mlx_model(model_id, quantize_bits, group_size)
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
        self._init_tree_kernel()

    def _find_space_tok_ids(self):
        """Token IDs whose vocab piece starts with a single leading ASCII space."""
        sp = self.encode(" ")
        if len(sp) != 1:
            return self.np.empty(0, dtype=self.np.int32)
        inner = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        if not (hasattr(inner, "convert_ids_to_tokens") and hasattr(inner, "get_vocab")):
            return self.np.empty(0, dtype=self.np.int32)
        sp_piece = inner.convert_ids_to_tokens(sp[0])
        if not isinstance(sp_piece, str) or not sp_piece:
            return self.np.empty(0, dtype=self.np.int32)
        vocab = inner.get_vocab()
        ids = sorted(
            tid for piece, tid in vocab.items()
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

        def tree_forward(toks, mask_arr, cos, sin, *kvs):
            h = inner.embed_tokens(toks)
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
        eos = getattr(self.tokenizer, "eos_token_id", None)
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
        h = self.model.model(self.mx.array([ids]), cache=self.cache)
        lp = self._log_softmax(self._head(h[0, -1]))
        self._sync_ctx_buffers()
        if self._k_buf is not None:
            self.mx.eval(lp, *self._k_buf, *self._v_buf)
        else:
            self.mx.eval(lp)
        self.last_logprobs = lp
        self._last_lp_np = self.np.array(lp, copy=False)
        self._update_space_logz()

    def warmup_tree(self, buckets=(4, 8, 12, 16)):
        """Pre-compile the common tree-attention shapes at startup so the first
        keystrokes do not pay Metal JIT compilation latency."""
        if self._tree_fn is None or self._k_buf is None:
            return
        for b in buckets:
            self._eval_prefixes([(i,) for i in range(1, b + 1)])
            self._prefix_lp.clear()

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

    def _eval_prefixes(self, prefixes):
        """Run one compiled batch=1 tree-attention pass for every prefix in
        `prefixes` not yet cached in `_prefix_lp` (plus any required ancestors).
        Returns the number of trie nodes evaluated on GPU."""
        missing = [p for p in prefixes if p not in self._prefix_lp]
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
        off = self._off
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

        lp = self._tree_fn(toks, mask_arr, cos, sin, *self._k_buf, *self._v_buf)
        lp16 = lp[:M].astype(mx.float16)
        mx.eval(lp16)
        lp_np = np.array(lp16, copy=False)

        # Keep cache bounded without ever evicting nodes needed by this call:
        # the new ones and every requested prefix with its ancestors, cached
        # or not.
        overflow = len(self._prefix_lp) + M - self._MAX_PREFIX_CACHE
        if overflow > 0:
            keep = set(nodes) | {p[:d] for p in prefixes for d in range(1, len(p) + 1)}
            for k in list(self._prefix_lp):
                if overflow <= 0:
                    break
                if k not in keep:
                    del self._prefix_lp[k]
                    overflow -= 1
        for i, p in enumerate(nodes):
            self._prefix_lp[p] = lp_np[i]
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

    def score_cached(self, phrases):
        """Exact log P(phrase | context) for phrases whose prefixes are already
        in `_prefix_lp` (pure CPU lookup, zero GPU work)."""
        lp0 = self._last_lp_np
        pfx = self._prefix_lp
        logz = self._space_logz
        out = []
        for phrase in phrases:
            s = self.encode_cand(phrase)
            sc = float(lp0[s[0]]) - logz
            for d in range(1, len(s)):
                sc += float(pfx[tuple(s[:d])][s[d]])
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
            h = self.model.model(mx.array([[p[-1]] for p in prefixes]), cache=cache)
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

    def score_tree(self, phrases):
        """score(), computed over a trie of the phrases' tokens.

        Uses a single compiled batch=1 tree-attention pass over all uncached
        trie prefixes (zero KV-cache copying) and caches per-prefix next-token
        log-probabilities across keystrokes of the same context.
        """
        if not phrases:
            return []
        if self._tree_fn is None or self._k_buf is None:
            return self._score_tree_fallback(phrases)
        needed = []
        seen = set()
        for phrase in phrases:
            s = self.encode_cand(phrase)
            for d in range(1, len(s)):
                p = tuple(s[:d])
                if p not in seen:
                    seen.add(p)
                    needed.append(p)
        if needed:
            self._eval_prefixes(needed)
        return self.score_cached(phrases)

    def first_token(self, phrases):
        """(log P(first token | context), token count) for each phrase.

        Free once the context is fed: the first token's log-probability is
        exact for a one-token phrase and an upper bound of score() for longer
        ones, since each further token only lowers it.
        """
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
            h = self.model.model(
                mx.array(inputs), cache=self._expanded_cache(len(rows))
            )
            lp = self._log_softmax(self._head(h))
            picked = mx.take_along_axis(lp, mx.array(targets)[..., None], axis=-1)
            extra = (picked[..., 0] * mx.array(mask)).sum(axis=1).tolist()
            for i, e in zip(rows, extra):
                scores[i] += e
        return scores

