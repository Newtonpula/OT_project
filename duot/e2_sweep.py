"""E2: does transport help? Magnitude WFR (duot/mwfr.py) with the brightness imposed at alpha, ell sweep, vs the
no-transport solution (ell = 0) and the paper's OT. Random sample of triplets (seed 0) from the chosen models.

    python duot/e2_sweep.py OUT_NAME [--split dev|heldout] [--n 160] [--ells 100 300 1000] [--ground doppler]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, baselines, eps, models, summarize, tests  # noqa: E402

ARGS = None


def run(job):
    import torch
    torch.set_num_threads(1)
    from e1_growth import log_constrained
    from mwfr import solve
    m, (a, i, b, alpha) = job
    f, wave = m["mass"], m["wave"]
    F = f[i].sum()
    est = {k: v for k, v in baselines(wave, f[a], f[b], alpha, F).items() if k in ("geometric", "paper_ot")}
    lc = log_constrained(f[a], f[b], alpha, F)
    if lc is None:
        return []
    est["mwfr_ell0"] = lc
    info = {}
    for ell in ARGS.ells:
        est[f"mwfr_ell{ell:g}"], info[ell] = solve(f[a], f[b], alpha, F, wave, ell, ground=ARGS.ground, mid=lc,
                                                   max_iter=ARGS.max_iter)
    base = dict(model=m["name"], type=m["type"], heldout=m["heldout"], gap=m["t"][b] - m["t"][a], alpha=alpha)
    rows = [dict(base, method=k, eps=eps(f[i], v)) for k, v in est.items()]
    for ell, d in info.items():
        rows.append(dict(base, method=f"info_ell{ell:g}", eps=np.nan, **d))
    return rows


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--ells", type=float, nargs="+", default=[100, 300, 1000])
    p.add_argument("--ground", default="doppler")
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    ARGS = p.parse_args()
    D = [m for m in models().values() if m["heldout"] == (ARGS.split == "heldout")]
    jobs = [(m, t) for m in D for t in tests(m)]
    rng = np.random.default_rng(0)
    if ARGS.n and ARGS.n < len(jobs):
        jobs = [jobs[j] for j in sorted(rng.choice(len(jobs), ARGS.n, replace=False))]
    with Pool(ARGS.workers) as pool:
        rows = [r for rs in pool.imap(run, jobs, chunksize=4) for r in rs]
    df = pd.DataFrame(rows)
    out = OUT / "e2"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{ARGS.name}.csv", index=False)
    s = df[df.eps.notna()]
    print(f"{ARGS.name}: {len(jobs)} triplets, ground {ARGS.ground}")
    print((100 * summarize(s)).round(2).to_string())
    inf = df[df.method.str.startswith("info")].groupby("method")[["n_iter", "max_velocity"]].median()
    print(inf.to_string())


if __name__ == "__main__":
    main()
