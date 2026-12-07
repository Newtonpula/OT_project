"""Trajectory benchmark for least action on WFR with a learned KL potential (grid over the potential weight c).

    python lam/run.py OUTPUT_DIR [--workers 2] [--steps 8] [--length 30]

Same split, tests and metric as wlf/run.py (Eq. 4 over 3000-10000 A; hidden = as predicted, exact = rescaled to
the true total). For every test (a, i, b) the hidden spectrum is the node at alpha of the least-action path between
f_a and f_b. The reference template of a model is built from the *development* models of its type, excluding the
model itself (leave-one-out on dev; all dev models for a held-out model). Held-out models never enter a template
or a selection. Writes OUTPUT_DIR/<model>.csv with one row per (test, method); methods are
lam_<reference>_c<c> plus lam_c0 (= WFR geodesic on the alpha grid); with --mode split,
lam_split_c<c>_F<cF> (anchored reference, KL weight c on the spectrum and cF on the total flux).
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wlf"))
sys.path.insert(0, str(ROOT / "lam"))
from common import DATASET, HELDOUT, load, scores, split  # noqa: E402
from reference import Template, reference  # noqa: E402
from snprep.load import ModelDataset  # noqa: E402
from solver import grid, least_action  # noqa: E402

DELTAS, OFFSETS = (5.0, 10.0, 20.0, 30.0), (0, 1, 2)
C_GRID = (3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 10.0)
REFS = ("scaled", "anchored")
# split mode: anchored reference, separate weights on the spectrum (c) and on the total flux (cF)
SPLIT_C = (0.0, 0.01, 0.03, 0.1, 0.3)
SPLIT_F = (0.1, 1.0, 10.0, 100.0)


def run_model(job):
    model, out_dir, steps, length, mode = job
    data = {m: load(m) for m in ModelDataset(DATASET).names()}
    d = data[model]
    kind, t, f = d["type"], d["t"], d["mass"]
    width = float(d["wave"][1] - d["wave"][0])
    others = [data[m] for m in data if data[m]["type"] == kind and m not in HELDOUT and m != model]
    template = Template(others)
    cache, rows = {}, []
    tic = time.time()
    for delta in DELTAS:
        for offset in OFFSETS:
            _, tests = split(t, kind, delta, offset)
            for a, i, b, alpha in tests:
                key = (a, i, b)
                if key not in cache:
                    times, k = grid(alpha, steps)
                    gap = t[b] - t[a]
                    est = {}
                    if mode == "split":
                        q = reference(template, "anchored", t[a], t[b], f[a], f[b], times)
                        for c in SPLIT_C:
                            for cF in SPLIT_F:
                                path, _ = least_action(f[a], f[b], times, width, length, gap=gap, q=q, c=c,
                                                       qF=q.sum(1), cF=cF)
                                est[f"lam_split_c{c:g}_F{cF:g}"] = path[k]
                    else:
                        est["lam_c0"] = least_action(f[a], f[b], times, width, length)[0][k]
                    for ref in REFS if mode == "grid" else ():
                        q = reference(template, ref, t[a], t[b], f[a], f[b], times)
                        est[f"lam_{ref}_inf"] = q[k]
                        for c in C_GRID:
                            path, _ = least_action(f[a], f[b], times, width, length, gap=gap, q=q, c=c)
                            est[f"lam_{ref}_c{c:g}"] = path[k]
                    cache[key] = {m: scores(f[i], e) for m, e in est.items()}
                for method, (hidden, exact) in cache[key].items():
                    rows.append(dict(model=model, type=kind, heldout=model in HELDOUT, delta=delta, offset=offset,
                                     ph1=t[a], ph2=t[i], ph3=t[b], gap=t[b] - t[a], alpha=alpha, method=method,
                                     hidden=hidden, exact=exact))
    pd.DataFrame(rows).to_csv(Path(out_dir) / f"{model}.csv", index=False)
    return model, len(cache), time.time() - tic


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--length", type=float, default=30.0)
    p.add_argument("--models", nargs="*")
    p.add_argument("--mode", choices=("grid", "split"), default="grid")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models or ModelDataset(DATASET).names()
    (out / "settings.txt").write_text(
        f"dataset={DATASET}\nheldout={HELDOUT} (split seed 42)\ndeltas={DELTAS} offsets={OFFSETS}\n"
        f"mode={args.mode} steps={args.steps} (node at alpha) length={args.length} A width=5 A\n"
        f"grid: c={C_GRID} refs={REFS}; split (anchored, c on spectrum, cF on total): c={SPLIT_C} cF={SPLIT_F}\n"
        "template: leave-one-out mean log flux over dev models of the same type\n"
        "metric: Eq. 4 over 3000-10000 A; hidden = as predicted, exact = rescaled to true total\n")
    jobs = [(m, out, args.steps, args.length, args.mode) for m in models]
    with Pool(args.workers) as pool:
        for model, n, sec in pool.imap_unordered(run_model, jobs):
            print(f"{model}: {n} distinct tests in {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
