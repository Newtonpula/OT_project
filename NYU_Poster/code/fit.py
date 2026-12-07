"""Choose delta on the 16 dev models (decisions D3, D7). delta is the only fitted parameter: for every triplet,
rho_s, w_s and g_s are the solution of its own least-action problem, and g_phys comes from its black-body fit.

Search (around the physical prior delta0 = sigma_omega / sigma_g, results/prior.json from prior.py):
  coarse  delta0 * 10^{-2, -1.5, ..., 1}; each triplet is solved in increasing delta, each solve warm-started
          from the previous one
  fine    best coarse delta * 10^{-0.25, 0, +0.25} (cold at the best coarse delta, then warm)
The delta with the lowest type-balanced dev Eq. 4 error wins.
Version 2 has no minimizer once transport is cheap (cells empty; c delta >~ 500 km/s on dev, agent.md), so its search
is restricted to the well-posed range: coarse delta0 * 10^{-3, -2.5, ..., -1}, fine as above, and only deltas at
which every dev solve converged are eligible. The fit uses K = 8 time steps (refinement check: the
mean error moves by ~0.02 pp from K = 8 to 32); the reported scores (evaluate.py) use K = 16. Held-out models are
never loaded.

    python fit.py [--version v1|v2] [--workers N] [--limit N] [--K 8]
writes results/params<_v2>.json, results/fit_grid<_v2>.csv and the per-test errors in data.SCRATCH/fit_dev<_v2>.csv
(version 2: solver.solve_v2 and results/prior_v2.json).
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import blackbody as bb
import data
from solver import solve, solve_v2, time_grid

MODELS = None                                                    # set before forking the workers
VERSION = "v1"
K_EVAL = 16


def suffix(version):
    return "" if version == "v1" else "_" + version


def predict(m, row, delta, K=K_EVAL, start=None, version=None):
    """Prediction of the hidden spectrum of one test (bin masses) and the solver info."""
    version = version or VERSION
    M_a, M_b, F_t = m["mass"][row.i], m["mass"][row.k], m["mass"][row.j].sum()
    ref = bb.reference(M_a, M_b, row.alpha, F_t, m["edges"], time_grid(row.alpha, K)[0])
    if version == "v2":
        return solve_v2(M_a, M_b, row.alpha, F_t, m["edges"], delta, ref["R"], K=K, start=start)
    kw = dict(start=start, mu_start=-3.0) if start is not None else dict(R=ref["R"])
    return solve(M_a, M_b, row.alpha, F_t, m["edges"], delta, ref["g_phys"], K=K, **kw)


def _chain(job):
    """Solve one test for a list of deltas (warm-started in order); one result row per delta."""
    row, deltas, K = job
    m = MODELS[row.model]
    out, start = [], None
    for delta in deltas:
        t0 = time.time()
        rho, info = predict(m, row, delta, K, start)
        if not info["converged"] and start is not None:              # fall back to a cold start
            rho, info = predict(m, row, delta, K)
        start = info
        out.append(dict(model=row.model, type=row.type, i=row.i, j=row.j, k=row.k, alpha=row.alpha, gap=row.gap,
                        delta=delta, eps=data.eps(m["mass"][row.j], rho), converged=info["converged"],
                        iterations=info["iterations"], seconds=time.time() - t0,
                        min_mass=float(info["path"][1:-1].min() / info["path"].mean())))
    return out


def sweep(tests, deltas, K, workers):
    jobs = sorted([(row, deltas, K) for row in data.records(tests)], key=lambda j: -j[0].gap)
    with Pool(workers) as pool:
        return pd.DataFrame([r for rows in pool.map(_chain, jobs, chunksize=1) for r in rows])


def summarize(res):
    grid = data.table(res, by="delta")
    stats = res.groupby("delta").agg(not_converged=("converged", lambda c: int((~c).sum())),
                                     iterations=("iterations", "mean"), seconds=("seconds", "mean"),
                                     min_mass=("min_mass", "min"))
    grid = grid.join(stats).sort_index()
    grid.insert(0, "delta_kms", data.C_KMS * grid.index)
    return grid


def eligible(grid):
    """Deltas at which every solve converged (version 2; all deltas for version 1, as fitted before)."""
    if VERSION == "v1":
        return grid
    ok = grid[grid.not_converged == 0]
    return ok if len(ok) else grid


def main():
    global MODELS, VERSION
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v1", choices=["v1", "v2"])
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    p.add_argument("--limit", type=int, help="random subset of dev tests (quick check)")
    p.add_argument("--K", type=int, default=8)
    args = p.parse_args()
    VERSION = args.version
    MODELS = data.load("dev")
    assert not any(m["heldout"] for m in MODELS.values())
    tests = data.tests(MODELS)
    if args.limit:
        tests = tests.sample(args.limit, random_state=0)
    delta0 = json.load(open(data.RESULTS / f"prior{suffix(VERSION)}.json"))["all"]["delta0"]

    exps = (-2, -1.5, -1, -0.5, 0, 0.5, 1) if VERSION == "v1" else (-3, -2.5, -2, -1.5, -1)
    coarse = sweep(tests, [delta0 * 10 ** e for e in exps], args.K, args.workers)
    best = float(eligible(summarize(coarse))["all"].idxmin())
    fine = sweep(tests, [best, best * 10 ** -0.25, best * 10 ** 0.25], args.K, args.workers)
    fine = fine[fine.delta != best]                                 # best was already scored in the coarse pass
    res = pd.concat([coarse, fine], ignore_index=True)
    grid = summarize(res)
    delta = float(eligible(grid)["all"].idxmin())
    params = dict(delta=delta, delta_kms=data.C_KMS * delta, delta0=delta0, delta0_kms=data.C_KMS * delta0,
                  version=VERSION, K_fit=args.K, K=K_EVAL, n_dev_tests=len(tests),
                  dev_error_K_fit=grid.loc[delta, ["II", "Ia", "all"]].round(3).to_dict(),
                  at_grid_edge=bool(delta in (grid.index.min(), grid.index.max())),
                  not_converged_at_delta=int(grid.loc[delta, "not_converged"]),
                  metric="Eq. 4 (%), 3000-10000 A, type-balanced, brightness given")
    tag = suffix(VERSION) + (f"_limit{args.limit}" if args.limit else "")
    data.SCRATCH.mkdir(parents=True, exist_ok=True)
    res.to_csv(data.SCRATCH / f"fit_dev{tag}.csv", index=False)
    grid.round(4).to_csv(data.RESULTS / f"fit_grid{tag}.csv")
    json.dump(params, open(data.RESULTS / f"params{tag}.json", "w"), indent=1)
    print(grid.round(3).to_string())
    print(json.dumps(params, indent=1))


if __name__ == "__main__":
    main()
