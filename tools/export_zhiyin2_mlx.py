#!/usr/bin/env python3
"""Export a Zhiyin-2 Layer-0 PLE checkpoint (.pt) to standard MLX 8-bit Qwen3
format + compact INT8 `ple_layer0.npz` sidecar (~60 MB total for Tone-30M).

Zero mlx_lm fork required:
  - The 10/12-layer GQA trunk is saved as a 100% standard HuggingFace Qwen3
    safetensors folder and quantized with `mlx_lm.convert` (8-bit, group=64).
  - The Layer-0 PLE tables (`ple.tables.0..7`) are quantized per-row to INT8
    (`int8` weights + `float16` per-row scales = ~33 MB for 256K buckets) and
    saved alongside the small PLE gate/proj weights (`w_q, w_k, w_v, q_norm,
    k_norm, res_scale`) in `<out>/ple_layer0.npz`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def quantize_table_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization: w ≈ q.astype(f32) * scale[:, None]."""
    max_abs = np.max(np.abs(w), axis=-1, keepdims=True)
    scale_f32 = np.where(max_abs > 0, max_abs / 127.0, 1.0)
    scale = np.maximum(scale_f32, 1e-4).astype(np.float16)
    q = np.where(max_abs > 0, np.clip(np.rint(w / scale.astype(np.float32)), -127, 127), 0).astype(np.int8)
    return q, scale.squeeze(-1)


def export_mlx(ckpt_path: Path, tokenizer_dir: Path, out_dir: Path, bits: int = 8, group_size: int = 64):
    from safetensors.torch import save_file

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    sd = ckpt["state_dict"]
    assert cfg.get("ple_mode") in ("none", "layer0"), f"Only none/layer0 supported for zero-fork MLX export, got {cfg.get('ple_mode')}"

    with tempfile.TemporaryDirectory(prefix="zhiyin2_hf_") as tmp:
        hf_dir = Path(tmp) / "hf"
        hf_dir.mkdir(parents=True, exist_ok=True)

        # 1. Map Zhiyin2ForCausalLM trunk keys -> standard HuggingFace Qwen3ForCausalLM keys
        hf_sd = {}
        for k, v in sd.items():
            if k.startswith("ple.") or k == "inv_freq":
                continue
            if k == "lm_head.weight" and cfg.get("tie_word_embeddings", True):
                continue
            hf_sd[f"model.{k}"] = v.to(torch.bfloat16).contiguous()

        save_file(hf_sd, str(hf_dir / "model.safetensors"))

        hf_cfg = {
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": cfg["vocab_size"],
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "num_hidden_layers": cfg["num_hidden_layers"],
            "num_attention_heads": cfg["num_attention_heads"],
            "num_key_value_heads": cfg["num_key_value_heads"],
            "head_dim": cfg["head_dim"],
            "hidden_act": "silu",
            "max_position_embeddings": cfg.get("max_position_embeddings", 4096),
            "rms_norm_eps": cfg.get("rms_norm_eps", 1e-6),
            "rope_theta": cfg.get("rope_theta", 100000.0),
            "tie_word_embeddings": cfg.get("tie_word_embeddings", True),
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": cfg.get("bos_token_id", 32766),
            "eos_token_id": cfg.get("eos_token_id", 32766),
            "pad_token_id": cfg.get("eos_token_id", 32766),
            "use_cache": True,
            "torch_dtype": "bfloat16",
        }
        (hf_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")
        for fname in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy2(tokenizer_dir / fname, hf_dir / fname)

        # 2. Quantize trunk to MLX 8-bit using mlx_lm.convert (in .venv)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        py_mlx = ROOT / ".venv" / "bin" / "python"
        cmd = [
            str(py_mlx), "-m", "mlx_lm", "convert",
            "--hf-path", str(hf_dir),
            "--mlx-path", str(out_dir),
            "-q", "--q-bits", str(bits), "--q-group-size", str(group_size),
        ]
        print("[Export] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        # Ensure exact tokenizer files are preserved
        for fname in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy2(tokenizer_dir / fname, out_dir / fname)

    # 3. Export Layer-0 PLE sidecar as compact INT8 `ple_layer0.npz`
    if cfg.get("ple_mode") == "layer0":
        ple_npz = {
            "buckets": np.array(cfg["ple_buckets"], dtype=np.int64),
            "h2": np.array(cfg["ple_heads_2g"], dtype=np.int32),
            "h3": np.array(cfg["ple_heads_3g"], dtype=np.int32),
            "head_dim": np.array(cfg["ple_head_dim"], dtype=np.int32),
            "rms_norm_eps": np.array(cfg.get("rms_norm_eps", 1e-6), dtype=np.float32),
            "w_q": sd["ple.w_q.weight"].float().numpy().astype(np.float16),
            "w_k": sd["ple.w_k.weight"].float().numpy().astype(np.float16),
            "w_v": sd["ple.w_v.weight"].float().numpy().astype(np.float16),
            "q_norm": sd["ple.q_norm.weight"].float().numpy().astype(np.float32),
            "k_norm": sd["ple.k_norm.weight"].float().numpy().astype(np.float32),
            "res_scale": sd["ple.res_scale"].float().numpy().astype(np.float32),
        }
        n_heads = cfg["ple_heads_2g"] + cfg["ple_heads_3g"]
        for k in range(n_heads):
            w = sd[f"ple.tables.{k}.weight"].float().numpy()
            q, sc = quantize_table_int8(w)
            ple_npz[f"table_q_{k}"] = q
            ple_npz[f"table_s_{k}"] = sc
        ple_path = out_dir / "ple_layer0.npz"
        np.savez(ple_path, **ple_npz)
        ple_mb = ple_path.stat().st_size / (1024 * 1024)
        total_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"[Export] Saved INT8 PLE sidecar -> {ple_path} ({ple_mb:.1f} MB) | Total model dir: {total_mb:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "models" / "zhiyin-2-tokenizer"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()
    export_mlx(Path(args.ckpt), Path(args.tokenizer), Path(args.out), args.bits, args.group_size)


if __name__ == "__main__":
    main()
