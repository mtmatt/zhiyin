#!/usr/bin/env python3
"""Run typing_eval workers for a grid of settings, several at once, and sum
up their outputs: what colab/right_context_eval.ipynb runs on Colab.

Each run is one `evals/typing_eval.py --worker` process with its own --override,
writing OUT_DIR/<name>.json (its log in OUT_DIR/logs/<name>.log). A run
whose output already exists is skipped, so after Colab drops the runtime
the same call picks up where it stopped; but only when the output records
the same settings and code (stamp): one from an older bundle, or from
other layer-1 constants, cases or seed, is run again. Runs share the GPU: each holds its
own llama.cpp model and context (default_parallel says how many fit).

summary() sets each run beside the baseline (the run named BASELINE, layer
2 off) as typing_eval --compare does, more compactly: per set and style
the top-1 and top-4 rates, cases fixed and broken against the baseline with
the sign test's p, and the keystroke latency (p50, p95, in ms). best()
picks the run that fixed the most cases net of those it broke, over every
set and style.

Usage (from the repository's root):
  python colab/run_grid.py --out-dir results/seed1 --seed 1 --cases 150 \
      [--tops 0,4,8,16] [--weights 0.5,1,2] [--sets ptt,gsd] [--parallel N]
  python colab/run_grid.py --summary results/seed1
"""

import argparse
import glob
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the checkout (or the bundle)
sys.path.insert(0, os.path.join(HERE, "evals"))
import typing_eval as te  # noqa: E402

BASELINE = "top0"
STYLES = ("full", "first", "butlast")
# GPU memory one worker takes on llama.cpp with the Q4_K_M model: weights
# (0.4 GB), KV cache for llama_lm.N_CTX, the compute buffer for MAX_SEQ
# outputs (0.55 GB) and the CUDA context; rounded up.
GB_PER_RUN = 2.5
# The folders whose Python files decide a run's results (code_digest).
CODE_DIRS = ("zhiyin", "evals", "tools")


def run_name(top, weight):
    return BASELINE if top == 0 else f"top{top}_w{weight:g}"


def grid(tops, weights, const=None):
    """{name: override} for RIGHT_LM_TOP x RIGHT_LM_WEIGHT; RIGHT_LM_TOP 0
    (layer 2 off) once, as BASELINE, whatever the weight. `const`: further
    engine.py constants for every run (layer 1's, say)."""
    runs = {}
    for top in tops:
        for weight in ([weights[0]] if top == 0 else weights):
            runs[run_name(top, weight)] = {"const": {**(const or {}), "RIGHT_LM_TOP": top,
                                                     "RIGHT_LM_WEIGHT": weight}}
    return runs


def code_digest():
    """SHA-256 of what decides a run's results besides its settings: the
    Python files of zhiyin/, evals/ and tools/ and, in a bundle,
    BUNDLE.json's record of the data files."""
    h = hashlib.sha256()
    paths = [path for folder in CODE_DIRS for path in glob.glob(os.path.join(HERE, folder, "*.py"))]
    for path in sorted(paths):
        h.update(os.path.relpath(path, HERE).encode() + b"\0")
        with open(path, "rb") as f:
            h.update(f.read())
    manifest = os.path.join(HERE, "BUNDLE.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            h.update(json.dumps(json.load(f).get("data"), sort_keys=True).encode())
    return h.hexdigest()


def stamp(override, sets, styles, cases, seed, worker_args):
    """What a run's output must record (as its run's "grid") to count as
    done: everything run() hands the worker, and code_digest."""
    return {"override": override, "sets": list(sets), "styles": list(styles), "cases": cases, "seed": seed,
            "worker": worker_args, "code": code_digest()}


def recorded_stamp(path):
    """The stamp an output records, or None (none recorded, or unreadable)."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)["run"].get("grid")
    except (OSError, ValueError, KeyError):
        return None


def gpu_free_gb():
    """Free memory of the first GPU in GB, or None without nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.split()[0]) / 1024
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def default_parallel(n_runs):
    """Runs at once: the engine's own work (lattices, n-gram, candidates) is
    Python on one CPU core per run, so one per core, leaving two for the
    notebook and llama.cpp's threads; and as many as the GPU's free memory
    holds at GB_PER_RUN."""
    by_cpu = max(1, (os.cpu_count() or 2) - 2)
    free = gpu_free_gb()
    by_gpu = by_cpu if free is None else max(1, int(free // GB_PER_RUN))
    return max(1, min(n_runs, by_cpu, by_gpu))


def worker_command(name, override, out_dir, sets, styles, cases, seed, config="new", backend="llama", gguf=None,
                   edit=True):
    cmd = [sys.executable, os.path.join(HERE, "evals", "typing_eval.py"), "--worker", config,
           "--out", os.path.join(out_dir, f"{name}.json.partial"),
           "--sets", ",".join(sets), "--styles", ",".join(styles),
           "--cases", str(cases), "--seed", str(seed),
           "--override", json.dumps(override, ensure_ascii=False)]
    if backend:
        cmd += ["--backend", backend]
    if gguf:
        cmd += ["--gguf", gguf]
    if edit:
        cmd.append("--edit")
    return cmd


def progress_of(out_dir, name):
    try:
        with open(os.path.join(out_dir, ".progress", name, "typing_eval.json"), encoding="utf-8") as f:
            state = json.load(f)
        return f"{state['done']}/{state['total']}"
    except (OSError, ValueError, KeyError):
        return "starting"


def run(runs, out_dir, sets, styles=STYLES, cases=150, seed=1, parallel=None, poll=30, **worker_args):
    """Run every {name: override} in `runs` not yet in `out_dir` with the
    same stamp, `parallel` at a time (default_parallel), printing their
    progress every `poll` seconds. Returns the names of runs that failed
    (see their logs)."""
    out_dir = os.path.abspath(out_dir)  # the workers run in HERE
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    stamps = {name: stamp(runs[name], sets, styles, cases, seed, worker_args) for name in runs}
    recorded = {name: recorded_stamp(os.path.join(out_dir, f"{name}.json")) for name in runs
                if os.path.exists(os.path.join(out_dir, f"{name}.json"))}
    todo = [name for name in runs if recorded.get(name) != stamps[name]]
    done = [name for name in runs if name not in todo]
    stale = [name for name in todo if name in recorded]
    if done:
        print(f"already done, skipped: {', '.join(done)}")
    if stale:
        print(f"done with other code or settings, run again: {', '.join(stale)}")
    if not todo:
        return []
    parallel = parallel or default_parallel(len(todo))
    print(f"{len(todo)} runs, {parallel} at a time: {', '.join(todo)}", flush=True)
    running = {}  # name -> (process, log file, start time)
    failed = []
    started = time.monotonic()
    last_report = 0.0
    while todo or running:
        while todo and len(running) < parallel:
            name = todo.pop(0)
            env = dict(os.environ, PROGRESS_DIR=os.path.join(out_dir, ".progress", name),
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            log = open(os.path.join(out_dir, "logs", f"{name}.log"), "w", encoding="utf-8")
            cmd = worker_command(name, runs[name], out_dir, sets, styles, cases, seed, **worker_args)
            running[name] = (subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT),
                             log, time.monotonic())
        for name, (proc, log, start) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[name]
            partial = os.path.join(out_dir, f"{name}.json.partial")
            if proc.returncode == 0 and os.path.exists(partial):
                with open(partial, encoding="utf-8") as f:
                    results = json.load(f)
                results["run"]["grid"] = stamps[name]
                with open(partial, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False)
                os.replace(partial, os.path.join(out_dir, f"{name}.json"))
                print(f"  done   {name} ({(time.monotonic() - start) / 60:.1f} min)", flush=True)
            else:
                failed.append(name)
                print(f"  FAILED {name} (exit {proc.returncode}); last lines of its log:", flush=True)
                with open(os.path.join(out_dir, "logs", f"{name}.log"), encoding="utf-8", errors="replace") as f:
                    lines = [line for line in f if not line.startswith(("llama_", "load", "print_info"))]
                print("".join("    " + line for line in lines[-8:]), flush=True)
        now = time.monotonic()
        if running and now - last_report >= poll:
            states = ", ".join(f"{name} {progress_of(out_dir, name)}" for name in running)
            print(f"[{(now - started) / 60:5.1f} min] {states}; {len(todo)} waiting", flush=True)
            last_report = now
        time.sleep(1)
    print(f"finished in {(time.monotonic() - started) / 60:.1f} min" + (f"; failed: {', '.join(failed)}"
                                                                         if failed else ""), flush=True)
    return failed


def load(out_dir):
    """{name: output} of every finished run in `out_dir`, baseline first."""
    runs = {}
    for file in sorted(os.listdir(out_dir)):
        if file.endswith(".json"):
            with open(os.path.join(out_dir, file), encoding="utf-8") as f:
                runs[file[:-5]] = json.load(f)
    if BASELINE in runs:
        runs = {BASELINE: runs.pop(BASELINE), **runs}
    return runs


def net_changes(runs, baseline=BASELINE):
    """{name: (fixed, broken)} against `baseline`, over every set and style
    both hold."""
    out = {}
    base = runs[baseline]
    for name, results in runs.items():
        fixed = broken = 0
        for set_name in te.SETS:
            if set_name not in results or set_name not in base:
                continue
            for style, typed in results[set_name]["styles"].items():
                first = base[set_name]["styles"].get(style)
                if first is None:
                    continue
                fixed += sum(r == 0 and b != 0 for r, b in zip(typed["rank"], first["rank"]))
                broken += sum(b == 0 and r != 0 for r, b in zip(typed["rank"], first["rank"]))
        out[name] = (fixed, broken)
    return out


def summary(out_dir, baseline=BASELINE):
    runs = load(out_dir)
    if baseline not in runs:
        sys.exit(f"{out_dir}: no {baseline}.json to compare with")
    lms = {te.run_lm_label(results) for results in runs.values()}
    if len(lms) > 1:
        sys.exit(f"{out_dir}: runs with different LMs ({'; '.join(sorted(lms))})")
    # Runs from other code, cases or seed (a directory holding outputs of
    # an older bundle, say) would compare more than the setting.
    shared = {json.dumps({k: (results["run"].get("grid") or {}).get(k) for k in ("code", "cases", "seed", "sets")},
                         sort_keys=True) for results in runs.values()}
    if len(shared) > 1:
        sys.exit(f"{out_dir}: runs with different code, cases, seed or sets (run_grid.run reruns stale ones)")
    print(f"{out_dir}: {len(runs)} runs, LM {lms.pop()}, seed {runs[baseline]['run']['seed']}")
    width = max(map(len, runs))
    for set_name in te.SETS:
        if set_name not in runs[baseline]:
            continue
        digests = {results[set_name]["digest"] for results in runs.values() if set_name in results}
        if len(digests) > 1:
            sys.exit(f"{set_name}: the runs typed different cases")
        base = runs[baseline][set_name]
        n = len(next(iter(base["styles"].values()))["rank"])
        print(f"\n== {set_name}: {n} cases")
        print(f"{'style':8} {'run':{width}} {'top-1':>6} {'top-4':>6} {'fixed':>6} {'broken':>6} {'p':>6} "
              f"{'ms p50':>7} {'p95':>5}")
        for style in base["styles"]:
            for name, results in runs.items():
                if set_name not in results or style not in results[set_name]["styles"]:
                    continue
                typed = results[set_name]["styles"][style]
                ranks, ms = typed["rank"], typed["ms"]
                line = (f"{style:8} {name:{width}} {sum(r == 0 for r in ranks) / n:6.1%} "
                        f"{sum(r is not None and r < te.PAGE for r in ranks) / n:6.1%} ")
                if name == baseline:
                    line += f"{'':>6} {'':>6} {'':>6} "
                else:
                    first = base["styles"][style]["rank"]
                    fixed = sum(r == 0 and b != 0 for r, b in zip(ranks, first))
                    broken = sum(b == 0 and r != 0 for r, b in zip(ranks, first))
                    line += f"{fixed:6} {broken:6} {te.sign_test(fixed, broken):6.2g} "
                print(line + f"{statistics.median(ms):7.0f} {te.p95(ms):5.0f}")
    print(f"\n== every set and style against {baseline}")
    for name, (fixed, broken) in net_changes(runs, baseline).items():
        if name != baseline:
            print(f"   {name:{width}} fixed {fixed:4}, broken {broken:4}, net {fixed - broken:+4}, "
                  f"p {te.sign_test(fixed, broken):.2g}")


def best(out_dir, baseline=BASELINE):
    """(name, override) of the run with the most cases fixed net of those
    broken against `baseline`; the baseline itself when none gains."""
    runs = load(out_dir)
    changes = net_changes(runs, baseline)
    name = max(changes, key=lambda n: (changes[n][0] - changes[n][1], n == baseline))
    return name, runs[name]["run"]["overrides"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", metavar="DIR", help="sum up the runs in DIR instead of running")
    ap.add_argument("--out-dir")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=150)
    ap.add_argument("--tops", default="0,4,8,16")
    ap.add_argument("--weights", default="0.5,1,2")
    ap.add_argument("--sets", default="ptt,gsd")
    ap.add_argument("--styles", default=",".join(STYLES))
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--gguf")
    args = ap.parse_args()
    if args.summary:
        summary(args.summary)
        return
    if not args.out_dir:
        ap.error("--out-dir (or --summary)")
    runs = grid([int(t) for t in args.tops.split(",")], [float(w) for w in args.weights.split(",")])
    failed = run(runs, args.out_dir, args.sets.split(","), args.styles.split(","), args.cases, args.seed,
                 args.parallel, gguf=args.gguf)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
