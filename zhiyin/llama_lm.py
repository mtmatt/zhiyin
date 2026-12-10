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
"""

import atexit
import os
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


# Every open LM, closed at interpreter exit: ggml-metal aborts the process
# (a crash report each time) if a model is still loaded when it exits.
_open = weakref.WeakSet()


@atexit.register
def _close_all():
    for lm in list(_open):
        lm.close()


class LlamaContextLM:
    _MAX_PREFIX_CACHE = 192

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
        self.batch = ll.llama_batch_init(n_batch, 0, MAX_SEQ)
        self._ids = {}
        self._prefix_lp = {}  # tuple(token ids) -> np.ndarray(float16, [vocab])
        self._pos = 0  # tokens of context in sequence 0
        self._last_lp_np = None
        self.last_logprobs = None
        _open.add(self)

    def close(self):
        """Free the model, context and batch (again: no-op). Call before the
        process exits: ggml-metal aborts at exit if they are still held."""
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
        self._prefix_lp.clear()
        # Qwen3-Base has no BOS; prepending EOS acts as the position-0 attention
        # sink (fixing distorted empty/short-context probabilities) and matches
        # the LoRA training format (colab/lora_finetune.ipynb).
        eos = ll.llama_vocab_eos(self.vocab)
        ids = ([eos] if eos >= 0 else []) + self.encode(text or "\n")
        self._feed_ids(ids)

    def feed(self, text):
        ids = self.encode(text)
        if not ids:
            return
        self._feed_ids(ids)

    def _feed_ids(self, ids):
        self._prefix_lp.clear()
        if self._pos + len(ids) > self.n_ctx - MAX_SEQ:  # room for a tree batch
            raise RuntimeError("context too long for the llama.cpp window")
        for start in range(0, len(ids), self.n_batch):
            chunk = ids[start : start + self.n_batch]
            for i, tok in enumerate(chunk):
                last = start + i == len(ids) - 1
                self._add(i, tok, self._pos + i, (0,), last)
            self._decode(len(chunk))
            self._pos += len(chunk)
        lp = self._logprobs(len(chunk) - 1)
        self._last_lp_np = lp.astype(np.float16)
        self.last_logprobs = self._last_lp_np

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
        missing = [p for p in prefixes if p not in self._prefix_lp]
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
        ll.llama_memory_seq_cp(self.mem, 0, 1, -1, -1)
        out = []
        try:
            for start in range(0, len(prefix), self.n_batch):
                chunk = prefix[start : start + self.n_batch]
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
        s = self.encode(phrase)
        return all(tuple(s[:d]) in self._prefix_lp for d in range(1, len(s)))

    def score_cached(self, phrases):
        lp0 = self._last_lp_np
        out = []
        for phrase in phrases:
            s = self.encode(phrase)
            sc = float(lp0[s[0]])
            for d in range(1, len(s)):
                sc += float(self._prefix_lp[tuple(s[:d])][s[d]])
            out.append(sc)
        return out

    def score_tree(self, phrases):
        if not phrases:
            return []
        needed, seen = [], set()
        for phrase in phrases:
            s = self.encode(phrase)
            for d in range(1, len(s)):
                p = tuple(s[:d])
                if p not in seen:
                    seen.add(p)
                    needed.append(p)
        if needed:
            self._eval_prefixes(needed)
        return self.score_cached(phrases)

    score = score_tree

    def first_token(self, phrases):
        seqs = [self.encode(p) for p in phrases]
        return self._last_lp_np[[s[0] for s in seqs]].tolist(), [len(s) for s in seqs]
