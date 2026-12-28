#!/usr/bin/env python3
"""Local zero-leakage MLX feature collector & monotone LightGBM (NDCG@4) trainer
for Zhiyin v0.3.0 (A0829 + A0615 + piece-level personal features).

Two subcommands so `.venv` needs ZERO new dependencies:
  1. `.venv/bin/python tools/train_v03_local_mlx.py collect --out /tmp/v03_mlx_train.npz`
  2. `uv run --with lightgbm --with numpy python tools/train_v03_local_mlx.py train --in /tmp/v03_mlx_train.npz --out data/models/v03/a0829_monotone_lgbm.txt`

Privacy guarantee: personal messages are read strictly from `older` (never
`newer` / eval) and ONLY numeric float32 feature matrices are written to the
temporary .npz file; zero personal text is ever logged or saved.
"""

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "zhiyin"), os.path.join(ROOT, "evals")]

ALL_STYLES = ("first", "lastfull", "mixedT", "butlast", "full", "tones")
NO_FILE = os.devnull + ".none"


def collect_cmd(args):
    import engine as eg
    import engine.backend as backend
    import engine.core as core
    import engine.paths as paths
    import engine.ranking as rk
    import engine.tuning as tuning
    import typing_eval as te
    from lm import read_messages

    if args.mlx_model:
        mpath = os.path.abspath(args.mlx_model)
        paths.MLX_MODEL = mpath
        backend.MLX_MODEL = mpath
        print(f"[Collect] Using MLX model: {mpath}", flush=True)

    core.MESSAGES = NO_FILE
    tuning.V03_RANKING = False  # collect baseline v0.2.1 exact+commit finalists
    lexicon = te.Lexicon()

    # Build eval blocklist (seed=20261223) so public training NEVER overlaps eval
    eval_ptt = te.sample(te.ptt_candidates(lexicon), 240, 20261223, lexicon)
    eval_gsd = te.sample(te.gsd_candidates(lexicon), 240, 20261223, lexicon)
    eval_keys = {(c.context[-24:], c.target) for c in eval_ptt + eval_gsd}

    all_X, all_y, all_g = [], [], []
    t0 = time.time()

    def collect_cases(engine, cases, tag):
        added = 0
        for idx, case in enumerate(cases):
            for st in ALL_STYLES:
                keys = te.STYLES[st](case.reading)
                te.start_typing(engine, case.context, case.prev)
                costs = engine.candidates(keys)
                if not costs:
                    continue
                # Also inject verified A0615 copy spans (matching live v0.3)
                from engine.zhuyin import segmentations
                splits = segmentations(keys)
                typed = "".join(keys)
                matched = engine.v03.copy_matches(engine, splits)
                verified_copy = {}
                for span, sc in matched.items():
                    if engine.fusion is not None and not engine.fusion.typing.can_spell(span, typed):
                        continue
                    verified_copy[span] = sc
                    if 0 < costs.get(span, 999):
                        costs[span] = 0
                        if span not in engine.lexicon.readings:
                            engine.pieces[span] = engine.lexicon.cut(span)

                r_obj = rk.Ranking(engine, keys, costs)
                ranked = r_obj.order()
                if len(ranked) < 2 or r_obj.scores is None:
                    continue
                head = ranked[: tuning.V03_RERANK_TOP]
                best_cost = r_obj.costs.get(head[0], 0)
                exact = r_obj.scores.exact
                commit = r_obj.scores._commit
                have_commit = bool(commit)
                tier_head = [
                    w for w in head
                    if r_obj.costs.get(w, 0) == best_cost
                    and w in exact
                    and (not have_commit or w in commit)
                ]
                if len(tier_head) < 2 or case.target not in tier_head:
                    continue
                X = engine.v03.build_features(r_obj, tier_head, keys, copy_scores=verified_copy)
                # Graded relevance: 3=gold, 1=v0.2.1 page-1 (top 4) non-gold, 0=rank 4..7
                y = np.array(
                    [3 if w == case.target else (1 if r_i < 4 else 0) for r_i, w in enumerate(tier_head)],
                    dtype=np.int32,
                )
                all_X.append(X)
                all_y.append(y)
                all_g.append(len(tier_head))
                added += 1
            if (idx + 1) % 50 == 0:
                print(f"[{tag}] {idx + 1}/{len(cases)} cases | groups={added} ({time.time() - t0:.0f}s)", flush=True)
        print(f"[{tag}] DONE: {len(cases)} cases -> {added} groups ({time.time() - t0:.0f}s)", flush=True)

    # 1. Public PTT (seed=1, strictly disjoint from eval seed=20261223)
    ptt_raw = te.sample(te.ptt_candidates(lexicon), args.public_cases + 40, 1, lexicon)
    ptt_train = [c for c in ptt_raw if (c.context[-24:], c.target) not in eval_keys][: args.public_cases]
    eng_pub = eg.Engine(eg.PersonalModel(NO_FILE))
    if eng_pub.lm is not None and eng_pub.lm.has_tree_kernel():
        eng_pub.lm.warmup_tree()
    collect_cases(eng_pub, ptt_train, "ptt_train")

    # 2. Public GSD (seed=1, strictly disjoint from eval seed=20261223)
    gsd_raw = te.sample(te.gsd_candidates(lexicon), args.public_cases + 40, 1, lexicon)
    gsd_train = [c for c in gsd_raw if (c.context[-24:], c.target) not in eval_keys][: args.public_cases]
    collect_cases(eng_pub, gsd_train, "gsd_train")

    # 3. Causal pre-cutoff Personal split (ONLY from `older`, NEVER `newer`!)
    if os.path.exists(paths.MESSAGES) and args.personal_cases > 0:
        older, _newer = read_messages(paths.MESSAGES, lexicon.segment)
        cut = int(len(older) * 0.65)
        older_fit, older_train = older[:cut], older[cut:]
        pers = eg.PersonalModel(NO_FILE)
        te.learn_older(pers, older_fit, lexicon.readings)
        pers_pool = te.personal_candidates(older_train, lexicon.readings)
        pers_train = te.sample(pers_pool, min(args.personal_cases, len(pers_pool)), 1, lexicon)
        # Also sample single-word personal cases from older_train to protect single-word Top-4
        sw_pool = []
        for sent in older_train:
            words = [form for form, _ in sent]
            ctx = ""
            prev = None
            for w in words:
                if len(w) >= 2 and w in lexicon.readings and len(sw_pool) < args.single_word_cases * 4:
                    sw_pool.append(te.Case(context=ctx[-80:], target=w, reading=lexicon.readings[w][0], prev=prev, guessed=False, after=""))
                ctx += w
                prev = w if w in lexicon.readings else None
        rng = np.random.default_rng(1)
        if sw_pool:
            idxs = rng.choice(len(sw_pool), size=min(args.single_word_cases, len(sw_pool)), replace=False)
            sw_train = [sw_pool[int(i)] for i in idxs]
        else:
            sw_train = []
        eng_pers = eg.Engine(pers)
        if eng_pers.lm is not None and eng_pers.lm.has_tree_kernel():
            eng_pers.lm.warmup_tree()
        collect_cases(eng_pers, pers_train, "personal_precuf_multi")
        if sw_train:
            collect_cases(eng_pers, sw_train, "personal_precuf_single")

    X_cat = np.vstack(all_X).astype(np.float32)
    y_cat = np.concatenate(all_y).astype(np.int32)
    g_cat = np.asarray(all_g, dtype=np.int32)
    np.savez_compressed(args.out, X=X_cat, y=y_cat, groups=g_cat)
    print(f"Saved {len(g_cat)} groups ({len(y_cat)} rows, {X_cat.shape[1]} feats) -> {args.out} in {time.time() - t0:.1f}s")


def train_cmd(args):
    import lightgbm as lgb
    from engine.v03_ranker import PureNumpyLGBM, V03_MONOTONE_MASK, V03_PERSONAL_COLS

    d = np.load(args.inp)
    X, y, groups = d["X"], d["y"], d["groups"]
    print(f"Loaded {len(groups)} groups ({len(y)} rows, {X.shape[1]} feats) from {args.inp}")

    # Deterministic 85/15 group split for early stopping
    rng = np.random.default_rng(42)
    n_g = len(groups)
    perm = rng.permutation(n_g)
    cut = int(n_g * 0.85)
    tr_g_idx = set(perm[:cut].tolist())

    offsets = np.cumsum(np.r_[0, groups])
    tr_X, tr_y, tr_g = [], [], []
    va_X, va_y, va_g = [], [], []
    for gi in range(n_g):
        s, e = int(offsets[gi]), int(offsets[gi + 1])
        if gi in tr_g_idx:
            tr_X.append(X[s:e])
            tr_y.append(y[s:e])
            tr_g.append(int(groups[gi]))
        else:
            va_X.append(X[s:e])
            va_y.append(y[s:e])
            va_g.append(int(groups[gi]))

    X_tr, y_tr = np.vstack(tr_X), np.concatenate(tr_y)
    X_va, y_va = np.vstack(va_X), np.concatenate(va_y)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[1, 4],
        lambdarank_truncation_level=4,
        monotone_constraints=V03_MONOTONE_MASK,
        n_estimators=160,
        learning_rate=0.035,
        num_leaves=15,
        min_child_samples=40,
        reg_alpha=1.0,
        reg_lambda=8.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        random_state=42,
        verbosity=-1,
    )
    model.fit(
        X_tr, y_tr,
        group=tr_g,
        eval_set=[(X_va, y_va)],
        eval_group=[va_g],
        callbacks=[lgb.early_stopping(25, verbose=True)],
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.booster_.save_model(args.out)
    print(f"Saved monotone LightGBM ({model.booster_.num_trees()} trees) -> {args.out}")

    # Verify exact parity with PureNumpyLGBM and 0 deletion-monotonicity violations
    np_lgbm = PureNumpyLGBM(args.out)
    ref = model.booster_.predict(X_va[:200]).astype(np.float32)
    got = np_lgbm.predict(X_va[:200])
    diff = float(np.max(np.abs(ref - got)))
    print(f"PureNumpyLGBM exact parity max_abs_diff = {diff:.2e}")
    assert diff < 1e-4, f"Parity mismatch: {diff}"

    # Check deletion monotonicity on validation matrix
    base = np_lgbm.predict(X_va[:500])
    violations = 0
    for col in V03_PERSONAL_COLS:
        Xd = X_va[:500].copy()
        Xd[:, col] -= 2.5
        violations += int(((np_lgbm.predict(Xd) - base) > 1e-4).sum())
    print(f"Deletion monotonicity violations on 500 val rows: {violations}")
    assert violations == 0

    # Report validation Top-1 and Top-4 vs baseline rank 0..3
    va_preds = np_lgbm.predict(X_va)
    base_t1 = new_t1 = base_t4 = new_t4 = 0
    pos = 0
    for gsz in va_g:
        yg = y_va[pos : pos + gsz]
        pg = va_preds[pos : pos + gsz]
        gold = int(np.argmax(yg))
        base_t1 += int(gold == 0)
        base_t4 += int(gold < 4)
        order = np.argsort(-pg, kind="stable")
        rk = int(np.where(order == gold)[0][0])
        new_t1 += int(rk == 0)
        new_t4 += int(rk < 4)
        pos += gsz
    print(
        f"Val ({len(va_g)} groups): Top-1 {100*base_t1/len(va_g):.2f}% -> {100*new_t1/len(va_g):.2f}% ({new_t1-base_t1:+d}) | "
        f"Top-4 {100*base_t4/len(va_g):.2f}% -> {100*new_t4/len(va_g):.2f}% ({new_t4-base_t4:+d})"
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--mlx-model", default="", help="Optional path to MLX model folder")
    c.add_argument("--out", default="/tmp/v03_mlx_train.npz")
    c.add_argument("--public-cases", type=int, default=200)
    c.add_argument("--personal-cases", type=int, default=350)
    c.add_argument("--single-word-cases", type=int, default=150)

    t = sub.add_parser("train")
    t.add_argument("--in", dest="inp", default="/tmp/v03_mlx_train.npz")
    t.add_argument("--out", default=os.path.join(ROOT, "data", "models", "v03", "a0829_monotone_lgbm.txt"))
    args = ap.parse_args()
    if args.cmd == "collect":
        collect_cmd(args)
    else:
        train_cmd(args)


if __name__ == "__main__":
    main()
