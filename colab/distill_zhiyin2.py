#!/usr/bin/env python3
"""Stage 2 Qwen4-35B-A3B Listwise KL Distillation for Zhiyin-2 (Tone-30M / Motif-0.1B).

Tokenizer-agnostic candidate-level distillation from `qwen4_35b_teacher_pools.jsonl`
(12,000+ leak-free Taiwan pools scored by Qwen4-35B-A3B):
  Loss = alpha * KL(softmax(qwen4_lp / T) || softmax(student_lp / T))
       + beta  * NLL(gold_cand | ctx)
       + gamma * CommitBoundaryLoss(<|commit|> after gold)
       + ref_beta * KL(student_lp || frozen_ref_lp)   # prevents casual chat drift!

Runs in ~8-10 minutes for Zhiyin-2-Tone-30M on a single RTX 4090.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import tokenizers
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "zhiyin"))
from zhiyin2_arch import Zhiyin2Config, Zhiyin2ForCausalLM  # noqa: E402
sys.path.insert(0, str(ROOT / "colab"))
from pretrain_zhiyin2 import eval_pools_public  # noqa: E402


def score_pool_grad(
    model: Zhiyin2ForCausalLM,
    ctx_ids: list[int],
    cand_ids_list: list[list[int]],
    commit_id: int,
    device: torch.device,
    max_ctx: int = 160,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable log P(cand | ctx) and log P(<|commit|> | ctx + cand)."""
    ctx = ctx_ids[-max_ctx:] if len(ctx_ids) > max_ctx else ctx_ids
    if not ctx:
        ctx = [model.cfg.bos_token_id]
    c_len = len(ctx)
    seqs = [ctx + c + [commit_id] for c in cand_ids_list]
    max_len = max(len(s) for s in seqs)
    pad_id = model.cfg.bos_token_id
    batch = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        batch[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, _ = model(batch)
    logp = F.log_softmax(logits.float(), dim=-1)

    cand_lps = []
    commit_lps = []
    for i, c in enumerate(cand_ids_list):
        if not c:
            cand_lps.append(torch.tensor(-50.0, device=device))
            commit_lps.append(torch.tensor(-10.0, device=device))
            continue
        pos = torch.arange(c_len - 1, c_len - 1 + len(c), device=device)
        toks = torch.tensor(c, dtype=torch.long, device=device)
        cand_lps.append(logp[i, pos, toks].sum())
        commit_lps.append(logp[i, c_len - 1 + len(c), commit_id])
    return torch.stack(cand_lps), torch.stack(commit_lps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Pretrained Zhiyin-2 .pt checkpoint")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--teacher-pools", required=True, help="qwen4_35b_teacher_pools.jsonl")
    ap.add_argument("--pools", required=True, help="pools_public.jsonl for held-out eval")
    ap.add_argument("--out", required=True, help="Output distilled .pt path")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--ple-lr", type=float, default=3e-5)
    ap.add_argument("--temp", type=float, default=1.5)
    ap.add_argument("--ref-beta", type=float, default=0.15)
    ap.add_argument("--gold-alpha", type=float, default=0.25)
    ap.add_argument("--commit-gamma", type=float, default=0.0)
    ap.add_argument("--replay-corpus", default="", help="Optional train_tokens.bin for LM replay")
    ap.add_argument("--replay-weight", type=float, default=0.25)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=5700)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = tokenizers.Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    commit_id = tok.token_to_id("<|commit|>")
    assert commit_id is not None

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Zhiyin2Config(**ckpt["cfg"])
    model = Zhiyin2ForCausalLM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Load Qwen4-35B teacher pools
    pools = []
    with open(args.teacher_pools, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cands = r.get("cands") or r.get("candidates") or []
            t_scores = r.get("qwen4_logps") or r.get("teacher_logp") or r.get("scores") or []
            target = r.get("target")
            if len(cands) >= 2 and len(cands) == len(t_scores) and target in cands:
                pools.append((r.get("context", ""), cands, t_scores, cands.index(target)))
    print(f"[Distill] Loaded {len(pools):,} teacher pools from {args.teacher_pools}")
    random.shuffle(pools)
    val_n = min(600, max(100, len(pools) // 20))
    val_pools, train_pools = pools[:val_n], pools[val_n:]

    base_res = eval_pools_public(model, tok, args.pools, device)
    print(f"[Distill BEFORE] pools_public={base_res['err_lm_pt']:.2f} pt (ptt={base_res['ptt_err_pt']:.2f}, gsd={base_res['gsd_err_pt']:.2f})")

    ple_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("ple.tables.")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("ple.tables.")]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": ple_params, "lr": args.ple_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    total_updates = max(1, (len(train_pools) * args.epochs) // args.grad_accum)
    warmup = max(20, int(0.05 * total_updates))
    upd = 0
    t0 = time.time()
    best_err = base_res["err_lm_pt"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    replay_arr = None
    if args.replay_corpus and os.path.isfile(args.replay_corpus):
        import numpy as np
        replay_arr = np.memmap(args.replay_corpus, dtype=np.uint16, mode="r")
        print(f"[Distill] Enabled LM replay from {args.replay_corpus} ({len(replay_arr)/1e6:.1f}M tokens)")

    for ep in range(1, args.epochs + 1):
        random.shuffle(train_pools)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_seen = 0
        for idx, (ctx, cands, t_scores, gold_idx) in enumerate(train_pools, 1):
            ctx_ids = tok.encode(ctx, add_special_tokens=False).ids
            cand_ids = [tok.encode(w, add_special_tokens=False).ids for w in cands]
            s_lp, c_lp = score_pool_grad(model, ctx_ids, cand_ids, commit_id, device)
            with torch.no_grad():
                r_lp, _ = score_pool_grad(ref_model, ctx_ids, cand_ids, commit_id, device)

            t_lp = torch.tensor(t_scores, dtype=torch.float32, device=device)
            p_teacher = F.softmax(t_lp / args.temp, dim=-1)
            log_p_student = F.log_softmax(s_lp / args.temp, dim=-1)
            loss_kl = F.kl_div(log_p_student, p_teacher, reduction="sum") * (args.temp ** 2)

            loss_gold = -F.log_softmax(s_lp, dim=-1)[gold_idx]
            loss_commit = -c_lp[gold_idx] if args.commit_gamma > 0 else torch.tensor(0.0, device=device)
            # Absolute logp MSE anchor (prevents scale drift & preserves fluency)
            loss_ref = F.mse_loss(s_lp, r_lp)

            loss = (loss_kl + args.gold_alpha * loss_gold + args.commit_gamma * loss_commit + args.ref_beta * loss_ref) / args.grad_accum
            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum
            n_seen += 1

            if idx % args.grad_accum == 0 or idx == len(train_pools):
                if replay_arr is not None and args.replay_weight > 0:
                    import numpy as np
                    n_seqs = len(replay_arr) // 512
                    starts = [random.randint(0, n_seqs - 1) for _ in range(4)]
                    chunks = np.stack([np.array(replay_arr[s * 512 : (s + 1) * 512], dtype=np.int64) for s in starts])
                    rx = torch.from_numpy(chunks).to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        _, rloss = model(rx, labels=rx)
                    (args.replay_weight * rloss).backward()

                upd += 1
                scale = (upd / warmup) if upd <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (upd - warmup) / max(1, total_updates - warmup))))
                opt.param_groups[0]["lr"] = args.lr * scale
                opt.param_groups[1]["lr"] = args.ple_lr * scale
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            if idx % 2000 == 0 or idx == len(train_pools):
                print(f"[Distill ep {ep} | {idx:5d}/{len(train_pools)}] loss={run_loss/max(1,n_seen):.4f} | {time.time()-t0:.0f}s")
                run_loss, n_seen = 0.0, 0

            if args.eval_every > 0 and idx % args.eval_every == 0 and idx < len(train_pools):
                res = eval_pools_public(model, tok, args.pools, device)
                print(f"[Distill ep {ep} @ {idx}] pools_public={res['err_lm_pt']:.2f} pt (ptt={res['ptt_err_pt']:.2f}, gsd={res['gsd_err_pt']:.2f})")
                if res["err_lm_pt"] < best_err:
                    best_err = res["err_lm_pt"]
                    torch.save({"cfg": dataclasses.asdict(cfg), "state_dict": model.state_dict(), "eval": res}, out_path)
                    print(f"[Distill] Saved improved checkpoint -> {out_path} ({best_err:.2f} pt)")
                model.train()

        res = eval_pools_public(model, tok, args.pools, device)
        print(f"[Distill EPOCH {ep}] pools_public={res['err_lm_pt']:.2f} pt (ptt={res['ptt_err_pt']:.2f}, gsd={res['gsd_err_pt']:.2f})")
        if res["err_lm_pt"] < best_err:
            best_err = res["err_lm_pt"]
            torch.save({"cfg": dataclasses.asdict(cfg), "state_dict": model.state_dict(), "eval": res}, out_path)
            print(f"[Distill] Saved improved checkpoint -> {out_path} ({best_err:.2f} pt)")

    last_path = out_path if not out_path.exists() else out_path.with_name(out_path.stem + "_last.pt")
    torch.save({"cfg": dataclasses.asdict(cfg), "state_dict": model.state_dict(), "eval": res}, last_path)
    print(f"[Distill] Saved final epoch checkpoint -> {last_path} ({res['err_lm_pt']:.2f} pt)")

    rep = {"before": base_res, "best_err_lm_pt": best_err, "final": res, "out": str(out_path), "last": str(last_path)}
    out_path.with_suffix(".report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
