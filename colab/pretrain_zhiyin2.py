#!/usr/bin/env python3
"""Memory-safe, single-epoch & overnight pretraining runner for Zhiyin-2.

Reads uint16 memmap shards (`train_tokens.bin`, `val_tokens.bin`) built by
`tools/build_zhiyin2_corpus.py`, trains `Zhiyin2ForCausalLM` (Tone-30M or
Motif-0.1B; Dense / Layer-0 PLE / Layer-2 Gated PLE + ShortConv), evaluates
periodically on both held-out multi-domain Val PPL and real `pools_public.jsonl`
(2,880 PTT+GSD IME ranking queries), and writes resumable checkpoints + reports.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import tokenizers
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "zhiyin"))
from zhiyin2_arch import Zhiyin2Config, Zhiyin2ForCausalLM  # noqa: E402

USAGE_WEIGHTS = {
    "butlast": 0.429,
    "full": 0.333,
    "first": 0.046,
    "mixedT": 0.029,
    "lastfull": 0.011,
}
STYLES = ("first", "lastfull", "mixedT", "butlast", "full", "tones")


def eval_pools_public(
    model: Zhiyin2ForCausalLM,
    tok: tokenizers.Tokenizer,
    pools_path: str,
    device: torch.device,
) -> dict:
    model.eval()
    rows = []
    with open(pools_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    stats = {st: {"n": 0, "lm": 0, "lm_cost": 0} for st in STYLES}
    by_set = {"ptt": {"n": 0, "err_sum": 0.0}, "gsd": {"n": 0, "err_sum": 0.0}}
    set_style = {
        sn: {st: {"n": 0, "lm": 0} for st in STYLES}
        for sn in ("ptt", "gsd")
    }

    for r in rows:
        st = r["style"]
        sn = r.get("set", "ptt")
        if st not in stats:
            continue
        ctx = r.get("context", "") or ""
        cands = r.get("pool") or r.get("candidates") or []
        words = [c[0] if isinstance(c, list) else c["word"] for c in cands]
        raw_costs = [c[1] if isinstance(c, list) else c.get("cost", 0) for c in cands]
        costs = [999 if v is None else v for v in raw_costs]
        target = r["target"]
        stats[st]["n"] += 1
        if sn in set_style:
            set_style[sn][st]["n"] += 1
        if not words or target not in words:
            continue

        ctx_ids = tok.encode(ctx, add_special_tokens=False).ids
        cand_ids = [tok.encode(w, add_special_tokens=False).ids for w in words]
        scores = model.score_candidates_batch(ctx_ids, cand_ids, device=device)

        best_lm = words[max(range(len(words)), key=lambda i: scores[i])]
        best_cost = words[min(range(len(words)), key=lambda i: (costs[i], -scores[i]))]
        if best_lm == target:
            stats[st]["lm"] += 1
            if sn in set_style:
                set_style[sn][st]["lm"] += 1
        if best_cost == target:
            stats[st]["lm_cost"] += 1

    err_lm = 0.0
    err_cost = 0.0
    by_style = {}
    for st in STYLES:
        n = max(1, stats[st]["n"])
        acc_lm = 100.0 * stats[st]["lm"] / n
        acc_cost = 100.0 * stats[st]["lm_cost"] / n
        by_style[st] = {"n": stats[st]["n"], "lm_top1": round(acc_lm, 2), "lm_cost_top1": round(acc_cost, 2)}
        if st in USAGE_WEIGHTS:
            err_lm += USAGE_WEIGHTS[st] * (100.0 - acc_lm)
            err_cost += USAGE_WEIGHTS[st] * (100.0 - acc_cost)

    per_set_err = {}
    for sn in ("ptt", "gsd"):
        se = 0.0
        for st, w in USAGE_WEIGHTS.items():
            n = max(1, set_style[sn][st]["n"])
            acc = 100.0 * set_style[sn][st]["lm"] / n
            se += w * (100.0 - acc)
        per_set_err[sn] = round(se, 2)

    return {
        "n_rows": len(rows),
        "err_lm_pt": round(err_lm, 2),
        "err_lm_cost_pt": round(err_cost, 2),
        "ptt_err_pt": per_set_err["ptt"],
        "gsd_err_pt": per_set_err["gsd"],
        "by_style": by_style,
    }


@torch.no_grad()
def eval_val_ppl(model: Zhiyin2ForCausalLM, val_arr: np.memmap, seq_len: int, device: torch.device) -> tuple[float, float]:
    model.eval()
    n_seqs = len(val_arr) // seq_len
    total_loss = 0.0
    bs = 16
    n_batches = 0
    for i in range(0, n_seqs, bs):
        e = min(n_seqs, i + bs)
        chunk = np.array(val_arr[i * seq_len : e * seq_len], dtype=np.int64).reshape(e - i, seq_len)
        x = torch.from_numpy(chunk).to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x, labels=x)
        total_loss += float(loss.item())
        n_batches += 1
    avg_loss = total_loss / max(1, n_batches)
    return avg_loss, math.exp(min(20.0, avg_loss))


def build_cfg(
    preset: str,
    ple_mode: str,
    short_conv: bool,
    vocab_size: int,
    ple_buckets: int | None,
    ple_head_dim: int | None = None,
) -> Zhiyin2Config:
    if preset == "tone_30m":
        cfg = Zhiyin2Config.tone_30m(ple_mode=ple_mode, ple_short_conv=short_conv, vocab_size=vocab_size)
    elif preset == "motif_01b":
        cfg = Zhiyin2Config.motif_01b(ple_mode=ple_mode, ple_short_conv=short_conv, vocab_size=vocab_size)
    else:
        raise ValueError(f"Unknown preset: {preset}")
    if ple_buckets is not None and ple_buckets > 0:
        cfg.ple_buckets = ple_buckets
    if ple_head_dim is not None and ple_head_dim > 0:
        cfg.ple_head_dim = ple_head_dim
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--preset", default="tone_30m", choices=["tone_30m", "motif_01b"])
    ap.add_argument("--ple-mode", default="layer2", choices=["none", "layer0", "layer2"])
    ap.add_argument("--short-conv", action="store_true", default=False)
    ap.add_argument("--ple-buckets", type=int, default=0)
    ap.add_argument("--ple-head-dim", type=int, default=0)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--ple-lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every-tokens", type=int, default=100_000_000)
    ap.add_argument("--start-token-offset", type=int, default=0)
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    tok = tokenizers.Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    vocab_size = tok.get_vocab_size()
    train_arr = np.memmap(Path(args.corpus_dir) / "train_tokens.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(Path(args.corpus_dir) / "val_tokens.bin", dtype=np.uint16, mode="r")
    n_train_seqs = len(train_arr) // args.seq_len
    print(
        f"[{args.name}] device={device} | corpus={len(train_arr)/1e6:.2f}M train / {len(val_arr)/1e3:.1f}K val "
        f"| target={args.tokens/1e6:.1f}M tokens ({args.tokens/max(1,len(train_arr)):.2f} epochs)"
    )

    cfg = build_cfg(args.preset, args.ple_mode, args.short_conv, vocab_size, args.ple_buckets or None, args.ple_head_dim or None)
    commit_id = tok.token_to_id("<|commit|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    model = Zhiyin2ForCausalLM(cfg).to(device)
    pinfo = model.count_params()
    print(
        f"[{args.name}] active={pinfo['active_total']/1e6:.2f}M | "
        f"ple_table={pinfo['ple_table']/1e6:.2f}M | total={pinfo['total']/1e6:.2f}M"
    )

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[{args.name}] Resumed weights from {args.resume}")

    raw_model = model
    train_model = model
    if args.compile and device.type == "cuda":
        try:
            train_model = torch.compile(raw_model)
            print(f"[{args.name}] Enabled torch.compile(model) + TF32")
        except Exception as e:
            print(f"[{args.name}] torch.compile init failed ({e}); falling back to eager")
            train_model = raw_model

    ple_params, decay_params, nodecay_params = [], [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("ple.tables."):
            ple_params.append(p)
        elif p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "lr": args.lr, "weight_decay": 0.1},
        {"params": nodecay_params, "lr": args.lr, "weight_decay": 0.0},
    ]
    if ple_params:
        groups.append({"params": ple_params, "lr": args.ple_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, args.tokens // tokens_per_step)
    warmup_steps = max(50, int(0.03 * total_steps))
    eval_every_steps = max(1, args.eval_every_tokens // tokens_per_step)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    t0 = time.time()
    seq_cursor = (args.start_token_offset // args.seq_len) % max(1, n_train_seqs)
    if seq_cursor > 0:
        print(f"[{args.name}] Starting corpus cursor at seq {seq_cursor:,} ({seq_cursor * args.seq_len / 1e6:.1f}M tok offset)")
    running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    log_every = max(1, total_steps // 20)

    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for idx_g, g in enumerate(opt.param_groups):
            base_lr = args.ple_lr if (ple_params and idx_g == len(opt.param_groups) - 1) else args.lr
            g["lr"] = base_lr * scale

        raw_model.train()
        opt.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum):
            if seq_cursor + args.batch_size > n_train_seqs:
                seq_cursor = 0
            s_tok = seq_cursor * args.seq_len
            e_tok = (seq_cursor + args.batch_size) * args.seq_len
            seq_cursor += args.batch_size
            chunk = np.array(train_arr[s_tok:e_tok], dtype=np.int64).reshape(args.batch_size, args.seq_len)
            x = torch.from_numpy(chunk).to(device=device, non_blocking=True)
            # Never compute cross-document loss right after <|commit|> or <|endoftext|>
            labels = x.clone()
            if commit_id is not None:
                # Shift-safe: when input x[:, t] is commit_id, target labels[:, t+1] is ignored (-100)
                after_commit = x[:, :-1] == commit_id
                labels[:, 1:] = torch.where(after_commit, torch.full_like(labels[:, 1:], -100), labels[:, 1:])
            if eos_id is not None:
                # Also ignore predicting eos_id right after eos_id if any
                after_eos = (x[:, :-1] == eos_id) & (x[:, 1:] == eos_id)
                labels[:, 1:] = torch.where(after_eos, torch.full_like(labels[:, 1:], -100), labels[:, 1:])
            try:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, loss = train_model(x, labels=labels)
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
            except Exception as e:
                if train_model is not raw_model and step == 1 and micro == 0:
                    print(f"[{args.name}] torch.compile runtime failed ({type(e).__name__}: {e}); falling back to eager")
                    train_model = raw_model
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        _, loss = train_model(x, labels=labels)
                        loss_scaled = loss / args.grad_accum
                    loss_scaled.backward()
                else:
                    raise
            running_loss_t.add_(loss.detach().float() / args.grad_accum)

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

        if step % log_every == 0 or step == total_steps:
            dt = time.time() - t0
            seen_toks = step * tokens_per_step
            tok_s = seen_toks / max(1e-6, dt)
            avg_l = float(running_loss_t.item()) / (log_every if step % log_every == 0 else (step % log_every))
            running_loss_t.zero_()
            print(
                f"[{args.name}] step {step:5d}/{total_steps} ({seen_toks/1e6:6.1f}M tok) | "
                f"loss={avg_l:.4f} | {tok_s/1e3:5.1f}k tok/s | {dt/60:.1f}m"
            )

        if step % eval_every_steps == 0 or step == total_steps:
            val_loss, val_ppl = eval_val_ppl(raw_model, val_arr, args.seq_len, device)
            pool_res = eval_pools_public(raw_model, tok, args.pools, device)
            rec = {
                "step": step,
                "tokens_m": round(step * tokens_per_step / 1e6, 2),
                "elapsed_sec": round(time.time() - t0, 1),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "pools_public": pool_res,
            }
            history.append(rec)
            print(
                f"[{args.name} EVAL @ {rec['tokens_m']}M tok] val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | "
                f"pools_err={pool_res['err_lm_pt']:.2f} pt (ptt={pool_res['ptt_err_pt']:.2f}, gsd={pool_res['gsd_err_pt']:.2f})"
            )
            torch.save(
                {"cfg": dataclasses.asdict(cfg), "state_dict": raw_model.state_dict(), "eval": rec},
                out_dir / f"{args.name}.pt",
            )
            (out_dir / f"{args.name}_report.json").write_text(
                json.dumps({"name": args.name, "params": pinfo, "history": history, "final": rec}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    print(f"[{args.name}] COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_dir / (args.name + '.pt')}")


if __name__ == "__main__":
    main()
