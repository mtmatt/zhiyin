#!/usr/bin/env python3
"""Export a Zhiyin-2 Layer-0 PLE model to Q8_0 GGUF + compact INT8 PLE sidecar
for the cross-platform llama.cpp backend (Windows / Linux / macOS CPU & Metal).

Supports two input modes:
  1. --mlx-dir: Export directly from an exported Zhiyin-2 MLX 8-bit directory
     (dequantizes MLX 8-bit trunk weights -> Q8_0 GGUF; copies `ple_layer0.npz`
     to `<out_stem>.ple_layer0.npz`). Requires `mlx` + `gguf` (no PyTorch).
  2. --ckpt: Export directly from a PyTorch training checkpoint (`.pt`) +
     `--tokenizer` directory (quantizes BF16/FP32 weights directly to Q8_0 GGUF
     and writes INT8 `<out_stem>.ple_layer0.npz`). Requires `torch` + `gguf`.

Usage:
  .venv/bin/python tools/export_zhiyin2_gguf.py \
      --mlx-dir data/models/zhiyin-2-motif-0.1b-3b-dual-mlx-8bit \
      --out data/models/zhiyin-2-motif-0.1b-q8_0.gguf
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _quantize_ple_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization matching tools/export_zhiyin2_mlx.py."""
    max_abs = np.max(np.abs(w), axis=-1, keepdims=True)
    scale_f32 = np.where(max_abs > 0, max_abs / 127.0, 1.0)
    scale = np.maximum(scale_f32, 1e-4).astype(np.float16)
    q = np.where(max_abs > 0, np.clip(np.rint(w / scale.astype(np.float32)), -127, 127), 0).astype(np.int8)
    return q, scale.squeeze(-1)


def _load_from_mlx_dir(mlx_dir: Path):
    """Load config, dequantized float32 trunk tensors, tokenizer_dir, and PLE path."""
    import mlx.core as mx

    cfg = json.loads((mlx_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization", {})
    bits = int(qcfg.get("bits", 8))
    group_size = int(qcfg.get("group_size", 64))

    raw = mx.load(str(mlx_dir / "model.safetensors"))
    weights: dict[str, np.ndarray] = {}
    handled = set()
    for k in list(raw.keys()):
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        if f"{k[:-7]}.scales" in raw and k.endswith(".weight"):
            prefix = k[:-7]
            w_q = raw[k]
            scales = raw[f"{prefix}.scales"]
            biases = raw[f"{prefix}.biases"]
            w_f = mx.dequantize(w_q, scales, biases, group_size=group_size, bits=bits)
            weights[k] = np.array(w_f.astype(mx.float32), copy=True)
            handled.add(k)
        else:
            weights[k] = np.array(raw[k].astype(mx.float32), copy=True)
            handled.add(k)

    # Normalize keys to strip leading "model." so both loaders share one mapping
    norm_weights = {}
    for k, v in weights.items():
        nk = k[6:] if k.startswith("model.") else k
        if nk == "lm_head.weight" and cfg.get("tie_word_embeddings", True):
            continue
        norm_weights[nk] = v

    ple_src = mlx_dir / "ple_layer0.npz"
    if not ple_src.is_file():
        ple_mmap = mlx_dir / "ple_mmap"
        if (ple_mmap / "ple_meta.json").is_file():
            ple_src = ple_mmap
        else:
            ple_src = None
    return cfg, norm_weights, mlx_dir, ple_src, None


def _load_from_ckpt(ckpt_path: Path, tokenizer_dir: Path):
    """Load config, float32 trunk tensors, and raw PLE state_dict from a .pt checkpoint."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    sd = ckpt["state_dict"]

    norm_weights = {}
    for k, v in sd.items():
        if k.startswith("ple.") or k == "inv_freq":
            continue
        if k == "lm_head.weight" and cfg.get("tie_word_embeddings", True):
            continue
        norm_weights[k] = v.float().numpy()

    return cfg, norm_weights, tokenizer_dir, None, sd


def _load_tokenizer_for_gguf(tokenizer_dir: Path):
    """Extract ordered tokens, token types, merges, and special IDs from tokenizer.json."""
    tok = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok["model"]["vocab"]
    added = tok.get("added_tokens", [])

    id_to_tok: dict[int, str] = {int(i): s for s, i in vocab.items()}
    special_ids: set[int] = set()
    for a in added:
        tid = int(a["id"])
        id_to_tok[tid] = a["content"]
        if a.get("special", False):
            special_ids.add(tid)

    n_vocab = max(id_to_tok.keys()) + 1
    tokens = []
    token_types = []
    for i in range(n_vocab):
        if i in id_to_tok:
            tokens.append(id_to_tok[i])
            token_types.append(gguf.TokenType.CONTROL if i in special_ids else gguf.TokenType.NORMAL)
        else:
            tokens.append(f"<|unused_{i}|>")
            token_types.append(gguf.TokenType.UNUSED)

    raw_merges = tok["model"].get("merges", [])
    merges = [f"{m[0]} {m[1]}" if isinstance(m, (list, tuple)) else str(m) for m in raw_merges]
    return tokens, token_types, merges


def _write_gguf(
    cfg: dict,
    weights: dict[str, np.ndarray],
    tokenizer_dir: Path,
    out_path: Path,
    model_name: str | None = None,
    qtype: str = "q8_0",
):
    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    max_pos = int(cfg.get("max_position_embeddings", 4096))
    rope_theta = float(cfg.get("rope_theta", 100000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    eos_id = int(cfg.get("eos_token_id", 32766))
    bos_id = int(cfg.get("bos_token_id", eos_id))
    pad_id = int(cfg.get("pad_token_id", eos_id))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), arch="qwen3")

    is_q8 = qtype.lower() == "q8_0"
    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_name(model_name or out_path.stem)
    size_label = "30M" if hidden <= 384 else "103M"
    writer.add_size_label(size_label)

    # Architecture metadata (exact Qwen3 GGUF schema)
    writer.add_block_count(n_layers)
    writer.add_context_length(max_pos)
    writer.add_embedding_length(hidden)
    writer.add_feed_forward_length(inter)
    writer.add_head_count(n_heads)
    writer.add_head_count_kv(n_kv)
    writer.add_rope_freq_base(rope_theta)
    writer.add_layer_norm_rms_eps(rms_eps)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)

    # Tokenizer metadata
    tokens, token_types, merges = _load_tokenizer_for_gguf(tokenizer_dir)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_eos_token_id(eos_id)
    writer.add_pad_token_id(pad_id)
    writer.add_bos_token_id(bos_id)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_bool("tokenizer.ggml.clean_spaces", False)

    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_file_type(
        gguf.LlamaFileType.MOSTLY_Q8_0 if is_q8 else gguf.LlamaFileType.MOSTLY_F16
    )

    # Map trunk tensors -> exact Qwen3 GGUF names
    tensor_map = [
        ("norm.weight", "output_norm.weight", False),
        ("embed_tokens.weight", "token_embd.weight", True),
    ]
    for i in range(n_layers):
        p = f"layers.{i}"
        tensor_map.extend([
            (f"{p}.input_layernorm.weight", f"blk.{i}.attn_norm.weight", False),
            (f"{p}.self_attn.q_proj.weight", f"blk.{i}.attn_q.weight", True),
            (f"{p}.self_attn.k_proj.weight", f"blk.{i}.attn_k.weight", True),
            (f"{p}.self_attn.v_proj.weight", f"blk.{i}.attn_v.weight", True),
            (f"{p}.self_attn.o_proj.weight", f"blk.{i}.attn_output.weight", True),
            (f"{p}.self_attn.q_norm.weight", f"blk.{i}.attn_q_norm.weight", False),
            (f"{p}.self_attn.k_norm.weight", f"blk.{i}.attn_k_norm.weight", False),
            (f"{p}.post_attention_layernorm.weight", f"blk.{i}.ffn_norm.weight", False),
            (f"{p}.mlp.gate_proj.weight", f"blk.{i}.ffn_gate.weight", True),
            (f"{p}.mlp.up_proj.weight", f"blk.{i}.ffn_up.weight", True),
            (f"{p}.mlp.down_proj.weight", f"blk.{i}.ffn_down.weight", True),
        ])

    for src_k, dst_k, is_2d in tensor_map:
        arr = np.ascontiguousarray(weights[src_k], dtype=np.float32)
        if not is_2d:
            writer.add_tensor(dst_k, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
        elif is_q8:
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(dst_k, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(dst_k, arr.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_ple_sidecar(out_path: Path, ple_src: Path | None, cfg: dict, ckpt_sd: dict | None):
    sidecar = out_path.with_suffix(".ple_layer0.npz")
    if ple_src is not None and ple_src.is_file():
        shutil.copy2(ple_src, sidecar)
        return sidecar
    if ple_src is not None and ple_src.is_dir() and (ple_src / "ple_meta.json").is_file():
        meta = json.loads((ple_src / "ple_meta.json").read_text(encoding="utf-8"))
        proj = np.load(ple_src / "ple_proj.npz")
        buckets = int(meta["buckets"])
        h2, h3 = int(meta["h2"]), int(meta["h3"])
        head_dim = int(meta["head_dim"])
        ple_npz = {
            "buckets": np.array(buckets, dtype=np.int64),
            "h2": np.array(h2, dtype=np.int32),
            "h3": np.array(h3, dtype=np.int32),
            "head_dim": np.array(head_dim, dtype=np.int32),
            "rms_norm_eps": np.array(float(meta.get("rms_norm_eps", 1e-6)), dtype=np.float32),
            "w_q": proj["w_q"],
            "w_k": proj["w_k"],
            "w_v": proj["w_v"],
            "q_norm": proj["q_norm"],
            "k_norm": proj["k_norm"],
            "res_scale": proj["res_scale"],
        }
        for k in range(h2 + h3):
            q = np.fromfile(ple_src / f"table_q8_{k}.bin", dtype=np.int8).reshape(buckets, head_dim)
            s = np.fromfile(ple_src / f"table_s_{k}.bin", dtype=np.float16).reshape(buckets)
            ple_npz[f"table_q_{k}"] = q
            ple_npz[f"table_s_{k}"] = s
        np.savez(sidecar, **ple_npz)
        return sidecar
    if ckpt_sd is not None and cfg.get("ple_mode") == "layer0":
        ple_npz = {
            "buckets": np.array(cfg["ple_buckets"], dtype=np.int64),
            "h2": np.array(cfg["ple_heads_2g"], dtype=np.int32),
            "h3": np.array(cfg["ple_heads_3g"], dtype=np.int32),
            "head_dim": np.array(cfg["ple_head_dim"], dtype=np.int32),
            "rms_norm_eps": np.array(cfg.get("rms_norm_eps", 1e-6), dtype=np.float32),
            "w_q": ckpt_sd["ple.w_q.weight"].float().numpy().astype(np.float16),
            "w_k": ckpt_sd["ple.w_k.weight"].float().numpy().astype(np.float16),
            "w_v": ckpt_sd["ple.w_v.weight"].float().numpy().astype(np.float16),
            "q_norm": ckpt_sd["ple.q_norm.weight"].float().numpy().astype(np.float32),
            "k_norm": ckpt_sd["ple.k_norm.weight"].float().numpy().astype(np.float32),
            "res_scale": ckpt_sd["ple.res_scale"].float().numpy().astype(np.float32),
        }
        n_heads = cfg["ple_heads_2g"] + cfg["ple_heads_3g"]
        for k in range(n_heads):
            w = ckpt_sd[f"ple.tables.{k}.weight"].float().numpy()
            q, sc = _quantize_ple_int8(w)
            ple_npz[f"table_q_{k}"] = q
            ple_npz[f"table_s_{k}"] = sc
        np.savez(sidecar, **ple_npz)
        return sidecar
    return None


def export_gguf(
    out_path: Path,
    mlx_dir: Path | None = None,
    ckpt_path: Path | None = None,
    tokenizer_dir: Path | None = None,
    model_name: str | None = None,
    qtype: str = "q8_0",
):
    if mlx_dir is not None:
        cfg, weights, tok_dir, ple_src, ckpt_sd = _load_from_mlx_dir(mlx_dir)
    elif ckpt_path is not None:
        if tokenizer_dir is None:
            tokenizer_dir = ROOT / "data" / "models" / "zhiyin-2-tokenizer"
        cfg, weights, tok_dir, ple_src, ckpt_sd = _load_from_ckpt(ckpt_path, tokenizer_dir)
    else:
        raise ValueError("Provide either --mlx-dir or --ckpt")

    _write_gguf(cfg, weights, tok_dir, out_path, model_name=model_name, qtype=qtype)
    gguf_mb = out_path.stat().st_size / (1024 * 1024)
    sidecar = _write_ple_sidecar(out_path, ple_src, cfg, ckpt_sd)
    if sidecar is not None:
        ple_mb = sidecar.stat().st_size / (1024 * 1024)
        print(f"[Export GGUF] Wrote {out_path} ({gguf_mb:.1f} MB) + {sidecar.name} ({ple_mb:.1f} MB) | Total: {gguf_mb + ple_mb:.1f} MB")
    else:
        print(f"[Export GGUF] Wrote {out_path} ({gguf_mb:.1f} MB) (no PLE sidecar)")


def main():
    ap = argparse.ArgumentParser(description="Export Zhiyin-2 Layer-0 PLE model to Q8_0 GGUF + INT8 PLE sidecar.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mlx-dir", type=Path, help="Exported Zhiyin-2 MLX 8-bit model directory")
    src.add_argument("--ckpt", type=Path, help="PyTorch Zhiyin-2 .pt checkpoint")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "data" / "models" / "zhiyin-2-tokenizer")
    ap.add_argument("--out", type=Path, required=True, help="Output .gguf file path")
    ap.add_argument("--name", default=None, help="GGUF general.name metadata")
    ap.add_argument("--qtype", choices=("q8_0", "f16"), default="q8_0")
    args = ap.parse_args()
    export_gguf(
        out_path=args.out,
        mlx_dir=args.mlx_dir,
        ckpt_path=args.ckpt,
        tokenizer_dir=args.tokenizer,
        model_name=args.name,
        qtype=args.qtype,
    )


if __name__ == "__main__":
    main()
