#!/usr/bin/env python3
"""Save the LM for MLX already quantized, so the input method loads it as is.

The daemon otherwise loads Qwen/Qwen3-0.6B-Base from the Hugging Face cache
(downloading it once) and quantizes it to engine.QUANTIZE_BITS bits on every
start. This does that once, through the same function
(lm.load_mlx_model: mlx_lm.load, then nn.quantize with group size
64 and the default predicate, every Linear and Embedding layer), and saves
the result to engine.MLX_MODEL with mlx_lm's save_model and save_config
("quantization": {"group_size": 64, "bits": 4} in config.json, so
mlx_lm.load rebuilds the same QuantizedLinear and QuantizedEmbedding
layers), plus the tokenizer files, generation_config.json and the model's
LICENSE copied unchanged from the snapshot. engine.load_lm then loads that
folder, offline; the release ships it (release/build_app.sh).

It runs on the CPU by default (--device gpu to use Metal), so it can run
beside the input method without taking the GPU. --verify loads the model
both ways on the chosen device, quantized at load time and from the saved
folder, and checks that every parameter and layer type is identical and the
tokenizer encodes alike. Quantizing on the CPU and on the GPU may round a
few weights differently: `--verify --device gpu` compares the saved folder
with what the daemon makes on the GPU today.

The first run downloads the model (about 1.2 GB) if the Hugging Face cache
lacks it; nothing else uses the network.

Usage: .venv/bin/python tools/quantize_mlx.py [--model ID_OR_DIR] [--out DIR] [--device cpu|gpu] [--verify] [--force]
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zhiyin"))
import engine as eg  # noqa: E402
from lm import load_mlx_model  # noqa: E402

GROUP_SIZE = 64  # ContextLM's default, which engine.load_lm keeps
# Copied unchanged from the snapshot: the tokenizer as mlx_lm loads it, the
# end-of-text ids, and the model's license (Apache-2.0, shipped with it).
COPIED = (
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json", "generation_config.json", "LICENSE",
)
SAMPLE = "我們今天去台北吃飯，順便看 Rust 的 kernel module。"


def snapshot(model_id):
    """The local snapshot folder of `model_id`: the cached one without asking
    the network, else downloaded."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    patterns = ["*.json", "*.safetensors", "*.txt", "LICENSE*"]
    try:
        return snapshot_download(model_id, allow_patterns=patterns, local_files_only=True)
    except LocalEntryNotFoundError:
        return snapshot_download(model_id, allow_patterns=patterns)


def convert(src, out, bits):
    """Quantize `src` (a snapshot folder) as the daemon does and save it to `out`."""
    from mlx_lm.utils import save_config, save_model

    model, _, config = load_mlx_model(src, bits, GROUP_SIZE, return_config=True)
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    save_model(tmp, model)
    config = dict(config)
    config["quantization"] = {"group_size": GROUP_SIZE, "bits": bits}  # mode: affine (the default)
    save_config(config, config_path=os.path.join(tmp, "config.json"))
    for name in COPIED:
        path = os.path.join(src, name)
        if os.path.exists(path):
            shutil.copyfile(path, os.path.join(tmp, name))
    if not os.path.exists(os.path.join(tmp, "LICENSE")):
        print("warning: the snapshot has no LICENSE; the release needs the model's license", file=sys.stderr)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)  # whole or not at all: load_lm takes any folder there
    print(f"wrote {out}")


def verify(src, out, bits):
    """Whether the folder `out` loads into exactly the model quantizing `src`
    at load time makes; prints each difference found."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    ok = True
    runtime, tok_a = load_mlx_model(src, bits, GROUP_SIZE)
    saved, tok_b = load_mlx_model(out, bits, GROUP_SIZE)  # already quantized: left as is

    def kinds(model):
        return {name: type(m).__name__ for name, m in model.named_modules()
                if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding, nn.Linear, nn.Embedding))}

    if kinds(runtime) != kinds(saved):
        ok = False
        a, b = kinds(runtime), kinds(saved)
        for name in sorted(set(a) | set(b)):
            if a.get(name) != b.get(name):
                print(f"layer {name}: {a.get(name)} at load time, {b.get(name)} saved")
    pa, pb = dict(tree_flatten(runtime.parameters())), dict(tree_flatten(saved.parameters()))
    if set(pa) != set(pb):
        ok = False
        print(f"parameters only at load time: {sorted(set(pa) - set(pb))[:10]}")
        print(f"parameters only saved: {sorted(set(pb) - set(pa))[:10]}")
    for name in sorted(set(pa) & set(pb)):
        a, b = pa[name], pb[name]
        if a.dtype != b.dtype or a.shape != b.shape or not mx.array_equal(a, b).item():
            ok = False
            print(f"{name}: differs ({a.dtype} {a.shape} vs {b.dtype} {b.shape})")
    if tok_a.encode(SAMPLE) != tok_b.encode(SAMPLE):
        ok = False
        print("the tokenizers encode the sample differently")
    print(f"{len(pa)} parameters compared: {'identical' if ok else 'DIFFERENT'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=eg.LM_ID)
    ap.add_argument("--out", default=eg.MLX_MODEL, help=f"default: {eg.MLX_MODEL}")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--verify", action="store_true", help="only compare --out with quantizing at load time")
    ap.add_argument("--force", action="store_true", help="replace --out if it exists")
    args = ap.parse_args()
    import mlx.core as mx

    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    bits = eg.QUANTIZE_BITS
    if os.path.isdir(args.model):
        src = os.path.abspath(args.model)
        print(f"using local model directory: {src}")
    else:
        src = snapshot(args.model)
    out = os.path.abspath(args.out)
    if args.verify:
        sys.exit(0 if verify(src, out, bits) else 1)
    if os.path.exists(out) and not args.force:
        sys.exit(f"{out} exists; --force replaces it, --verify checks it")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    convert(src, out, bits)
    if not verify(src, out, bits):
        sys.exit("the saved model differs from the one quantized at load time")


if __name__ == "__main__":
    main()
