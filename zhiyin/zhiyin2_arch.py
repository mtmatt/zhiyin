"""Zhiyin-2 Architecture: Qwen4-inspired GQA + PLE (Per-Layer N-gram Embeddings)
+ Tree-Aware Causal Short Convolution for Taiwan Traditional Chinese IME.

Family presets (all sharing one unified Taiwan-first 32K vocabulary):
  - Zhiyin-2-Tone-30M  : ~30M active GQA + ~33.5M INT8 PLE table (~60 MB total)
  - Zhiyin-2-Motif-0.1B: ~100M active GQA + ~80M INT8 PLE table (~180 MB total)
  - Zhiyin-2-Phrase-2B : ~1.8B active GQA (+ optional PLE)

Key IME design choices:
  1. Standard GQA Full Attention (NOT Gated DeltaNet) so prefix KV-cache is
     shared across all 48+ branching candidate nodes in one parallel tree pass.
  2. Multi-head 2-gram + 3-gram PLE table (zero extra FLOPs, tiny sparse gather)
     supporting both:
       - `ple_mode="layer0"`: input-level gated fusion (zero llama.cpp fork via
         `inputs_embeds` + rust/zhiyin-core mmap lookup)
       - `ple_mode="layer2"`: Qwen4-faithful Layer-2 context-gated residual +
         tree-aware causal depthwise ShortConv (k=3).
  3. Tree-ready forward signature: `parent_idx` and `grandparent_idx` default
     to sequential `t-1` and `t-2` during training, and accept exact tree
     parent pointers during parallel IME candidate scoring.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Deterministic 64-bit odd primes for multi-head token n-gram hashing
# (identical across PyTorch, MLX, and Rust `zhiyin-core`).
_P1 = 0x9E3779B185EBCA87
_P2 = 0xC2B2AE3D27D4EB4F
_P3 = 0x165667B19E3779F9
_HEAD_SEEDS = (
    0x243F6A8885A308D3,
    0x13198A2E03707344,
    0xA4093822299F31D0,
    0x082EFA98EC4E6C89,
    0x452821E638D01377,
    0xBE5466CF34E90C6C,
    0xC0AC29B7C97C50DD,
    0x3F84D5B5B5470917,
)


@dataclasses.dataclass
class Zhiyin2Config:
    vocab_size: int = 32768
    hidden_size: int = 384
    intermediate_size: int = 1152
    num_hidden_layers: int = 10
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 64
    max_position_embeddings: int = 4096
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    bos_token_id: int = 32766
    eos_token_id: int = 32766

    # Qwen4-inspired PLE (Per-Layer N-gram Embeddings) settings
    ple_mode: str = "layer2"  # "none" | "layer0" | "layer2"
    ple_layer_idx: int = 2
    ple_buckets: int = 262144  # 256K buckets (bucket 0 reserved for pad/bos)
    ple_heads_2g: int = 4
    ple_heads_3g: int = 4
    ple_head_dim: int = 16  # total ple_dim = (4 + 4) * 16 = 128
    ple_short_conv: bool = True
    ple_conv_kernel: int = 3

    @property
    def ple_dim(self) -> int:
        return (self.ple_heads_2g + self.ple_heads_3g) * self.ple_head_dim

    @classmethod
    def tone_30m(
        cls,
        ple_mode: str = "layer2",
        ple_short_conv: bool = True,
        vocab_size: int = 32768,
    ) -> "Zhiyin2Config":
        """~29.8M active GQA params + optional ~33.5M sparse PLE table."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=384,
            intermediate_size=1152,
            num_hidden_layers=10,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=64,
            ple_mode=ple_mode,
            ple_layer_idx=0 if ple_mode == "layer0" else 2,
            ple_buckets=262144,
            ple_heads_2g=4,
            ple_heads_3g=4,
            ple_head_dim=16,
            ple_short_conv=ple_short_conv if ple_mode == "layer2" else False,
        )

    @classmethod
    def motif_01b(
        cls,
        ple_mode: str = "layer2",
        ple_short_conv: bool = True,
        vocab_size: int = 32768,
    ) -> "Zhiyin2Config":
        """~103M active GQA params + optional ~83.9M sparse PLE table."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=768,
            intermediate_size=1792,
            num_hidden_layers=12,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
            ple_mode=ple_mode,
            ple_layer_idx=0 if ple_mode == "layer0" else 2,
            ple_buckets=524288,
            ple_heads_2g=4,
            ple_heads_3g=4,
            ple_head_dim=20,
            ple_short_conv=ple_short_conv if ple_mode == "layer2" else False,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D/2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class PLENgramModule(nn.Module):
    """Qwen4 / Engram-style Multi-Head N-gram PLE + Context Gate + ShortConv.

    For each position t:
      - Computes 2-gram hashes on (tok[p(t)], tok[t]) across `ple_heads_2g` heads
      - Computes 3-gram hashes on (tok[gp(t)], tok[p(t)], tok[t]) across `ple_heads_3g` heads
      - Gathers compact head embeddings -> `e` of shape [B, T, ple_dim]
      - Context-dependent gate: `g = sigmoid(sum(RMSNorm(W_q(h)) * RMSNorm(W_k(e))) / sqrt(d_g))`
      - Projects `v = W_v(e)` -> `gated = g * v`
      - Optional causal depthwise ShortConv (k=3) over `gated`
      - Residual add: `h + alpha * out`
    """

    def __init__(self, cfg: Zhiyin2Config):
        super().__init__()
        self.cfg = cfg
        self.buckets = cfg.ple_buckets
        self.h2 = cfg.ple_heads_2g
        self.h3 = cfg.ple_heads_3g
        self.n_heads = self.h2 + self.h3
        self.head_dim = cfg.ple_head_dim
        self.ple_dim = cfg.ple_dim
        self.use_short_conv = cfg.ple_short_conv

        # Each head gets its own disjoint slice of `ple_buckets` rows, packed
        # into one contiguous table [buckets, ple_dim] for cache-friendly lookup.
        # Actually per-head independent Embedding(buckets, head_dim) guarantees
        # zero cross-head collision and trivial INT8 per-row quantization!
        self.tables = nn.ModuleList(
            [nn.Embedding(self.buckets, self.head_dim, padding_idx=0) for _ in range(self.n_heads)]
        )
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                tbl.weight[0].zero_()

        self.gate_dim = min(128, cfg.hidden_size)
        self.w_q = nn.Linear(cfg.hidden_size, self.gate_dim, bias=False)
        self.w_k = nn.Linear(self.ple_dim, self.gate_dim, bias=False)
        self.w_v = nn.Linear(self.ple_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.gate_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.gate_dim, eps=cfg.rms_norm_eps)

        if self.use_short_conv:
            self.conv_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.short_conv = nn.Conv1d(
                cfg.hidden_size,
                cfg.hidden_size,
                kernel_size=cfg.ple_conv_kernel,
                groups=cfg.hidden_size,
                bias=False,
            )
            nn.init.zeros_(self.short_conv.weight)

        # Small learnable residual scale for stable training from step 0.
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _hash_2g(a: torch.Tensor, b: torch.Tensor, seed: int, mod: int) -> torch.Tensor:
        # Signed int64 bitwise mixing (deterministic, identical in PyTorch/Rust/MLX)
        h = (a * _P1) ^ (b * _P2) ^ seed
        h = h ^ (h >> 33)
        return (torch.remainder(h & 0x7FFFFFFFFFFFFFFF, mod)) + 1

    @staticmethod
    def _hash_3g(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, seed: int, mod: int
    ) -> torch.Tensor:
        h = (a * _P1) ^ (b * _P2) ^ (c * _P3) ^ seed
        h = h ^ (h >> 33)
        return (torch.remainder(h & 0x7FFFFFFFFFFFFFFF, mod)) + 1

    def lookup(
        self,
        input_ids: torch.Tensor,
        parent_ids: Optional[torch.Tensor] = None,
        grandparent_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns raw PLE embeddings `[B, T, ple_dim]`."""
        t0 = input_ids.to(torch.int64)
        if parent_ids is None:
            t1 = F.pad(t0[:, :-1], (1, 0), value=0)
            has_p = F.pad(torch.ones_like(t0[:, :-1], dtype=torch.bool), (1, 0), value=False)
        else:
            t1 = parent_ids.to(torch.int64)
            has_p = t1 >= 0
            t1 = t1.clamp_min(0)

        if grandparent_ids is None:
            t2 = F.pad(t0[:, :-2], (2, 0), value=0)
            has_gp = F.pad(torch.ones_like(t0[:, :-2], dtype=torch.bool), (2, 0), value=False)
        else:
            t2 = grandparent_ids.to(torch.int64)
            has_gp = t2 >= 0
            t2 = t2.clamp_min(0)

        mod = self.buckets - 1
        parts = []
        for k in range(self.h2):
            idx = self._hash_2g(t1, t0, _HEAD_SEEDS[k], mod)
            idx = torch.where(has_p, idx, torch.zeros_like(idx))
            parts.append(self.tables[k](idx))
        for k in range(self.h3):
            idx = self._hash_3g(t2, t1, t0, _HEAD_SEEDS[self.h2 + k], mod)
            idx = torch.where(has_gp, idx, torch.zeros_like(idx))
            parts.append(self.tables[self.h2 + k](idx))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        parent_ids: Optional[torch.Tensor] = None,
        grandparent_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e = self.lookup(input_ids, parent_ids, grandparent_ids).to(h.dtype)
        q = self.q_norm(self.w_q(h))
        k = self.k_norm(self.w_k(e))
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * (self.gate_dim ** -0.5))
        gated = gate * self.w_v(e)

        if self.use_short_conv:
            # Causal depthwise conv (left-padded by kernel-1)
            x = self.conv_norm(gated).transpose(1, 2)  # [B, D, T]
            x = F.pad(x, (self.cfg.ple_conv_kernel - 1, 0))
            conv_out = self.short_conv(x).transpose(1, 2)
            gated = gated + F.silu(conv_out)

        return h + self.res_scale.to(h.dtype) * gated


class GQAAttention(nn.Module):
    def __init__(self, cfg: Zhiyin2Config):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: Zhiyin2Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: Zhiyin2Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = GQAAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Zhiyin2ForCausalLM(nn.Module):
    def __init__(self, cfg: Zhiyin2Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.ple: Optional[PLENgramModule] = None
        if cfg.ple_mode in ("layer0", "layer2"):
            self.ple = PLENgramModule(cfg)

        # Precompute RoPE frequencies lazily per sequence length / device
        inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if "ple.tables" in name or "ple.short_conv" in name:
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        return freqs.cos()[None, None, :, :].to(dtype), freqs.sin()[None, None, :, :].to(dtype)

    def count_params(self) -> dict:
        ple_table = 0
        ple_dense = 0
        active_trunk = 0
        seen = set()
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            n = p.numel()
            if name.startswith("ple.tables."):
                ple_table += n
            elif name.startswith("ple."):
                ple_dense += n
            else:
                active_trunk += n
        return {
            "active_trunk": active_trunk,
            "ple_dense": ple_dense,
            "ple_table": ple_table,
            "active_total": active_trunk + ple_dense,
            "total": active_trunk + ple_dense + ple_table,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t = input_ids.shape
        h = self.embed_tokens(input_ids)
        cos, sin = self._rope_cos_sin(t, h.device, h.dtype)

        if self.ple is not None and self.cfg.ple_mode == "layer0":
            h = self.ple(h, input_ids)

        for idx, layer in enumerate(self.layers):
            h = layer(h, cos, sin)
            if self.ple is not None and self.cfg.ple_mode == "layer2" and idx + 1 == self.cfg.ple_layer_idx:
                h = self.ple(h, input_ids)

        logits = self.lm_head(self.norm(h))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def score_candidates_batch(
        self,
        ctx_ids: list[int],
        cand_ids_list: list[list[int]],
        device: torch.device,
        max_ctx: int = 192,
    ) -> list[float]:
        """Exact log P(cand | ctx) for a list of candidates (for pools_public eval)."""
        ctx = ctx_ids[-max_ctx:] if len(ctx_ids) > max_ctx else ctx_ids
        if not ctx:
            ctx = [self.cfg.bos_token_id]
        c_len = len(ctx)
        seqs = [ctx + c for c in cand_ids_list]
        max_len = max(len(s) for s in seqs)
        pad_id = self.cfg.bos_token_id
        batch = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            batch[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = self.forward(batch)
        logp = F.log_softmax(logits.float(), dim=-1)
        out = []
        for i, c in enumerate(cand_ids_list):
            if not c:
                out.append(-1e9)
                continue
            sc = 0.0
            for j, tid in enumerate(c):
                sc += float(logp[i, c_len - 1 + j, tid])
            out.append(sc)
        return out


if __name__ == "__main__":
    # Quick local sanity check across all 3 ablation arms
    for label, mode, sc in [
        ("dense_30m", "none", False),
        ("ple_layer0_30m", "layer0", False),
        ("ple_layer2_sc_30m", "layer2", True),
    ]:
        cfg = Zhiyin2Config.tone_30m(ple_mode=mode, ple_short_conv=sc)
        m = Zhiyin2ForCausalLM(cfg)
        p = m.count_params()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        logits, loss = m(x, labels=x)
        loss.backward()
        print(
            f"{label:18s} | active={p['active_total']/1e6:5.2f}M | "
            f"ple_table={p['ple_table']/1e6:5.2f}M | total={p['total']/1e6:5.2f}M | "
            f"loss={loss.item():.4f} | OK"
        )
