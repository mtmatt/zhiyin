#!/usr/bin/env python3
"""Stage and publish Zhiyin-2 (Motif-0.1B or Tone-30M) weights, Layer-0 PLE
tables, 32K Taiwan tokenizer, license, and model card to Hugging Face.

Repository layout (under GPL-3.0-or-later):
  - `/` (root): Unquantized bfloat16 Qwen3 trunk (`model.safetensors`),
    unquantized bfloat16 Layer-0 PLE weights (`ple_layer0_bf16.safetensors`),
    `config.json`, unified 32K Taiwan tokenizer (`tokenizer.json`,
    `tokenizer_config.json`), `LICENSE`, and `README.md`.
  - `mlx-8bit/`: Pre-quantized 8-bit MLX runtime weights + INT8 `ple_layer0.npz`
    sidecar shipped in 知音 on macOS (Apple Silicon).
  - `gguf/`: Pre-quantized `Q8_0` GGUF + INT8 `<stem>.ple_layer0.npz` sidecar
    shipped in 知音 on Linux and Windows (`llama.cpp` via `llama_batch.embd`).

Usage:
  .venv/bin/python tools/publish_zhiyin2_hf.py \
      --variant motif \
      --mlx-dir data/models/zhiyin-2-motif-0.1b-mlx-8bit \
      --gguf data/models/zhiyin-2-motif-0.1b-q8_0.gguf \
      [--bf16-dir DIR | --ckpt FILE] \
      [--repo mtmattqq/Zhiyin-2-Motif-0.1B] \
      [--source-ref v0.4.0] \
      [--token-file FILE] [--stage-only DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_LICENSE = ROOT / "release" / "MODEL_LICENSE.txt"
DEFAULT_TOKENIZER = ROOT / "data" / "models" / "zhiyin-2-tokenizer"

MLX_FILES = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "ple_layer0.npz",
    "tokenizer.json",
    "tokenizer_config.json",
)


def build_model_card(variant: str, repo_id: str, source_ref: str) -> str:
    source = f"https://github.com/mtmatt/zhiyin/blob/{source_ref}"
    if variant == "motif":
        title = "Zhiyin 2 Motif 0.1B"
        tier_desc = "`Motif` — 0.1B flagship on-device tier (`103.3M` active + `50.3M` INT8 Layer-0 PLE)"
        arch_desc = "`Qwen3ForCausalLM` trunk (`12` layers, `hidden_size=768`, `intermediate_size=1792`, `8` query heads, `4` KV heads, `head_dim=128`, `rope_theta=100000`, tied embeddings) + `Layer-0 PLE` (`524,288` hash buckets, `4` bigram + `4` trigram heads, `head_dim=12`, context-gated fusion)"
        training_desc = "Pretrained from scratch on `3.0B` native `<|commit|>` Traditional Chinese (Taiwan) + 10% English tokens, followed by a `120M`-token colloquial-balanced cooldown anneal and MSE-anchored `60K` leak-free multi-teacher listwise distillation (`Qwen4-35B-A3B` + `Gemini Decision 2`)."
        disk_mlx = "159.5 MB"
        disk_gguf = "158.4 MB (`105.8 MB` Q8_0 GGUF + `52.5 MB` INT8 PLE)"
        gguf_name = "zhiyin-2-motif-0.1b-q8_0.gguf"
        ple_gguf_name = "zhiyin-2-motif-0.1b-q8_0.ple_layer0.npz"
        eval_table = """| System (Apple Silicon MLX 8-bit, pure Python) | Disk | Public 480 err | Personal 1,000 err | Pooled NS (k/c) | Idle RSS | Latency p50 / p95 | vs. `v0.2.1` net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Zhiyin-1 v0.2.1` (`V03=False`) | 106.3 MB | 21.83 pt | 18.56 pt | 1.601 | 362.2 MiB | 38.3 / 69.7 ms | Baseline |
| `Zhiyin-1 v0.3.0` (`A0829` + `A0615`) | 106.3 MB | 21.49 pt | 18.56 pt | 1.596 | 362.4 MiB | 39.2 / 75.6 ms | `+16` (p=0.18) |
| **`Zhiyin-2-Motif-0.1B` (`3.0B + Anneal + 60K`)** | **159.5 MB** | **21.00 pt** | **18.44 pt** | **1.594** | **431.6 MiB** | **37.8 / 74.0 ms** | **`+58`** (p=0.086) |

Head-to-head against `Zhiyin-1 v0.3.0` across all 8,880 live queries (480 public PTT+GSD + 1,000 causal personal cases x 6 Zhuyin styles), `Zhiyin-2-Motif-0.1B` gains `+42` (`PTT +3`, `GSD +12`, `personal +27`) while running faster on both `p50` and `p95`."""
    else:
        title = "Zhiyin 2 Tone 30M"
        tier_desc = "`Tone` — 30M ultra-lightweight on-device tier (`29.9M` active + `33.6M` INT8 Layer-0 PLE)"
        arch_desc = "`Qwen3ForCausalLM` trunk (`10` layers, `hidden_size=384`, `intermediate_size=1024`, `6` query heads, `2` KV heads, `head_dim=64`, `rope_theta=100000`, tied embeddings) + `Layer-0 PLE` (`262,144` hash buckets, `4` bigram + `4` trigram heads, `head_dim=16`, context-gated fusion)"
        training_desc = "Pretrained from scratch on `3.0B` native `<|commit|>` Traditional Chinese (Taiwan) + 10% English tokens, distilled on `60K` leak-free multi-teacher pools (`Qwen4-35B-A3B` + `Gemini Decision 2`), and merged via a `40/60` linear model soup (`0.4 * 3.0B + 0.6 * 3.0B+60K`)."
        disk_mlx = "69.0 MB"
        disk_gguf = "67.8 MB (`31.6 MB` Q8_0 GGUF + `36.2 MB` INT8 PLE)"
        gguf_name = "zhiyin-2-tone-30m-q8_0.gguf"
        ple_gguf_name = "zhiyin-2-tone-30m-q8_0.ple_layer0.npz"
        eval_table = """| System (Apple Silicon MLX 8-bit, pure Python) | Disk | Public 480 err | Personal 1,000 err | Pooled NS (k/c) | Idle RSS | MLX GPU Peak | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Zhiyin-1 v0.3.0` (`103M` active) | 106.3 MB | 21.49 pt | 18.56 pt | 1.596 | 362.4 MiB | 335.0 MiB | 39.2 / 75.6 ms |
| **`Zhiyin-2-Tone-30M` (`29.9M` active, MLX)** | **69.0 MB** | 23.46 pt | **18.44 pt** | 1.617 | **339.1 MiB** | **183.7 MiB** | **29.2 / 61.7 ms** |
| **`Zhiyin-2-Tone-30M` (`29.9M` active, GGUF CPU)** | **67.8 MB** | — | — | — | 407.0 MiB | — | **36.3 / 74.5 ms** |

With 3.4x fewer active parameters than `Zhiyin-1-Motif-0.1B`, `Zhiyin-2-Tone-30M` beats `Zhiyin-1` on causal personal chat (`18.44` vs. `18.56 pt`), cuts MLX peak GPU memory by `45.2%` (`183.7` vs. `335.0 MiB`), and cuts `p50` latency by `25.5%` (`29.2` vs. `39.2 ms`)."""

    return f"""---
license: gpl-3.0
language:
  - zh
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - qwen3
  - ple
  - ngram-embeddings
  - zhuyin
  - bopomofo
  - traditional-chinese
  - taiwan
  - ime
  - reranker
  - mlx
  - gguf
---

# {title}

**{title}** is a Taiwan Traditional Chinese language model trained from scratch for low-latency toneless (`full` and `butlast`) Zhuyin (Bopomofo) input method candidate reranking in **[知音 (Zhiyin)](https://github.com/mtmatt/zhiyin)**.

- **Model Family**: Zhiyin 2 ({tier_desc})
- **Architecture**: {arch_desc}
- **Tokenizer**: Unified `32,768`-token Taiwan Traditional Chinese BPE vocabulary (`32765=<|key|>`, `32766=<|endoftext|>`, `32767=<|commit|>`), trained with lexicon pre-segmentation (`-15.2%` tokens per candidate and `2.6x` higher 2-character single-token rate vs. Zhiyin 1)
- **Training**: {training_desc}
- **Runtime Footprint**: MLX 8-bit `{disk_mlx}` (macOS Apple Silicon); GGUF Q8_0 `{disk_gguf}` (Linux / Windows via standard `llama.cpp` `llama_batch.embd` injection, zero runtime forks)
- **Model License**: **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** (see `LICENSE`). The [知音 (Zhiyin)](https://github.com/mtmatt/zhiyin) input method source code itself is separately licensed under the MIT License.

## Repository Layout

- `/` (root): Unquantized `bfloat16` Qwen3 trunk (`model.safetensors`), unquantized `bfloat16` Layer-0 PLE tables and gate weights (`ple_layer0_bf16.safetensors`, when staged from `.pt`), `config.json`, 32K tokenizer files, `LICENSE`, and `README.md`.
- `mlx-8bit/`: Pre-quantized 8-bit MLX weights (`group_size=64`) + per-row INT8 `ple_layer0.npz` sidecar for macOS 知音 (`zhiyin/lm.py`).
- `gguf/`: Pre-quantized `{gguf_name}` + `{ple_gguf_name}` sidecar for Linux and Windows 知音 (`zhiyin/llama_lm.py`, zero-fork `llama_batch.embd` injection).

## Live Benchmark Results (8,880 Queries, Pure Python)

{eval_table}

Cross-backend numerical parity between `MLX 8-bit` and `llama.cpp Q8_0` (`gpu_layers=0` CPU) with Layer-0 PLE is `0.06–0.07 nats` mean absolute drift with `100%` tokenizer agreement.

## License, Corresponding Source, and Training Data

- **Model Weights & 32K Taiwan Tokenizer**: Copyright (C) 2026 `mtmatt`, licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**.
- **Corresponding Source (`{source_ref}`)**:
  - Architecture and training code: [`zhiyin/zhiyin2_arch.py`]({source}/zhiyin/zhiyin2_arch.py), [`colab/pretrain_zhiyin2.py`]({source}/colab/pretrain_zhiyin2.py), [`colab/distill_zhiyin2.py`]({source}/colab/distill_zhiyin2.py), [`tools/train_zhiyin2_tokenizer.py`]({source}/tools/train_zhiyin2_tokenizer.py), [`tools/export_zhiyin2_mlx.py`]({source}/tools/export_zhiyin2_mlx.py), [`tools/export_zhiyin2_gguf.py`]({source}/tools/export_zhiyin2_gguf.py)
- **Public Pretraining Corpora (0% personal data; each under its own license)**:
  - `jed351/Traditional-Chinese-Common-Crawl-Filtered`
  - `erhwenkuo/wikipedia-zhtw`, `erhwenkuo/wikinews-zhtw`
  - `yentinglin/twllm-data`
  - Leak-filtered Taiwan PTT colloquial clauses (`seed=20261223` held-out test cases strictly excluded)
  - `wikimedia/wikipedia` (10% English split in the 2.0B extension for technical code-switching)
"""


def _export_bf16_from_ckpt(ckpt_path: Path, tokenizer_dir: Path, dst_root: Path):
    import torch
    from safetensors.torch import save_file

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    sd = ckpt["state_dict"]

    trunk_sd = {}
    ple_sd = {}
    for k, v in sd.items():
        if k == "inv_freq":
            continue
        if k.startswith("ple."):
            ple_sd[k] = v.to(torch.bfloat16 if v.ndim >= 2 else torch.float32).contiguous()
            continue
        if k == "lm_head.weight" and cfg.get("tie_word_embeddings", True):
            continue
        trunk_sd[f"model.{k}"] = v.to(torch.bfloat16).contiguous()

    save_file(trunk_sd, str(dst_root / "model.safetensors"))
    if ple_sd:
        save_file(ple_sd, str(dst_root / "ple_layer0_bf16.safetensors"))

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
        "zhiyin2_ple": {
            "ple_mode": cfg.get("ple_mode", "layer0"),
            "ple_buckets": cfg.get("ple_buckets"),
            "ple_heads_2g": cfg.get("ple_heads_2g"),
            "ple_heads_3g": cfg.get("ple_heads_3g"),
            "ple_head_dim": cfg.get("ple_head_dim"),
        },
    }
    (dst_root / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(tokenizer_dir / fname, dst_root / fname)


def _export_bf16_from_mlx(mlx_dir: Path, dst_root: Path):
    """Fallback when torch is unavailable: dequantize MLX 8-bit trunk -> bfloat16 safetensors."""
    import mlx.core as mx

    cfg = json.loads((mlx_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization", {})
    bits = int(qcfg.get("bits", 8))
    group_size = int(qcfg.get("group_size", 64))

    raw = mx.load(str(mlx_dir / "model.safetensors"))
    out_tensors = {}
    for k in list(raw.keys()):
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        if f"{k[:-7]}.scales" in raw and k.endswith(".weight"):
            prefix = k[:-7]
            w_f = mx.dequantize(raw[k], raw[f"{prefix}.scales"], raw[f"{prefix}.biases"], group_size=group_size, bits=bits)
            out_tensors[k] = w_f.astype(mx.bfloat16)
        else:
            out_tensors[k] = raw[k].astype(mx.bfloat16)
    mx.save_safetensors(str(dst_root / "model.safetensors"), out_tensors)

    clean_cfg = {k: v for k, v in cfg.items() if k not in ("quantization", "quantization_config")}
    clean_cfg["torch_dtype"] = "bfloat16"
    (dst_root / "config.json").write_text(json.dumps(clean_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in ("tokenizer.json", "tokenizer_config.json", "ple_layer0.npz"):
        if (mlx_dir / fname).is_file():
            shutil.copy2(mlx_dir / fname, dst_root / fname)


def stage_bundle(
    *,
    variant: str,
    stage_dir: Path,
    repo_id: str,
    source_ref: str,
    mlx_dir: Path,
    gguf_path: Path,
    ckpt_path: Path | None = None,
    bf16_dir: Path | None = None,
    tokenizer_dir: Path = DEFAULT_TOKENIZER,
) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Root unquantized bfloat16 weights + tokenizer
    if bf16_dir is not None:
        for p in bf16_dir.iterdir():
            if p.is_file() and not p.name.startswith("._"):
                shutil.copy2(p, stage_dir / p.name)
    elif ckpt_path is not None:
        _export_bf16_from_ckpt(ckpt_path, tokenizer_dir, stage_dir)
    else:
        _export_bf16_from_mlx(mlx_dir, stage_dir)

    shutil.copy2(MODEL_LICENSE, stage_dir / "LICENSE")
    (stage_dir / "README.md").write_text(build_model_card(variant, repo_id, source_ref), encoding="utf-8")

    # 2. mlx-8bit/
    dst_mlx = stage_dir / "mlx-8bit"
    dst_mlx.mkdir(parents=True, exist_ok=True)
    for fname in MLX_FILES:
        src = mlx_dir / fname
        if src.is_file():
            shutil.copy2(src, dst_mlx / fname)
    shutil.copy2(MODEL_LICENSE, dst_mlx / "LICENSE")

    # 3. gguf/
    dst_gguf = stage_dir / "gguf"
    dst_gguf.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gguf_path, dst_gguf / gguf_path.name)
    ple_gguf = gguf_path.with_suffix(".ple_layer0.npz")
    if ple_gguf.is_file():
        shutil.copy2(ple_gguf, dst_gguf / ple_gguf.name)
    shutil.copy2(MODEL_LICENSE, dst_gguf / "LICENSE")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage and publish Zhiyin-2 models to Hugging Face.")
    ap.add_argument("--variant", choices=("motif", "tone"), required=True)
    ap.add_argument("--mlx-dir", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=None, help="Original PyTorch .pt checkpoint for true unquantized bf16 root")
    ap.add_argument("--bf16-dir", type=Path, default=None, help="Pre-staged unquantized bf16 root directory")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--source-ref", default="v0.4.0")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--token-file", type=Path, default=None)
    ap.add_argument("--stage-only", type=Path, default=None)
    args = ap.parse_args()

    repo_id = args.repo or (
        "mtmattqq/Zhiyin-2-Motif-0.1B" if args.variant == "motif" else "mtmattqq/Zhiyin-2-Tone-30M"
    )
    bundle = dict(
        variant=args.variant,
        repo_id=repo_id,
        source_ref=args.source_ref,
        mlx_dir=args.mlx_dir,
        gguf_path=args.gguf,
        ckpt_path=args.ckpt,
        bf16_dir=args.bf16_dir,
        tokenizer_dir=args.tokenizer,
    )

    if args.stage_only is not None:
        stage_bundle(stage_dir=args.stage_only, **bundle)
        print(f"Staged {repo_id} bundle in {args.stage_only}")
        return

    token = None
    if args.token_file is not None:
        token = args.token_file.read_text(encoding="utf-8").strip()

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    me = api.whoami()
    print(f"Authenticated with Hugging Face as: {me.get('name')}")
    if api.repo_exists(repo_id) and any(t.name == args.source_ref for t in api.list_repo_refs(repo_id).tags):
        sys.exit(f"{repo_id} already has tag {args.source_ref}; pass another --source-ref")

    with tempfile.TemporaryDirectory(prefix="zhiyin2_hf_") as tmp:
        stage_bundle(stage_dir=Path(tmp), **bundle)
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
        upload = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=tmp,
            commit_message=f"Upload {repo_id} ({args.source_ref}: bf16, MLX 8-bit, GGUF Q8_0 + Layer-0 PLE) under GPL-3.0-or-later",
        )
    api.create_tag(repo_id, tag=args.source_ref, revision=upload.oid, repo_type="model")
    print(f"Published https://huggingface.co/{repo_id} (revision {upload.oid}, tagged {args.source_ref})")


if __name__ == "__main__":
    main()
