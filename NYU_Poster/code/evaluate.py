"""Score the method and the baselines on the held-out (or dev) tests; every method is given f_a, f_b and F_t.

  Linear, rescaled           baselines.py
  "OT" (2024), rescaled      baselines.py (Ramirez et al. 2024: 10 Sinkhorn iterations at reg 5e-7)
  Geometric mean, rescaled   baselines.py
  Ours                       black-body g_phys, brightness-constrained least action (K = 16), delta from
                             results/params.json (fit.py)
  Version 2 (--version v2) adds
  Geometric mean relative to the black body, rescaled   R_alpha (f_a / R_0)^(1 - alpha) (f_b / R_1)^alpha, rescaled
  No-transport limit (v2)    the closed-form delta -> 0 limit of version 2 (solver.no_transport)
  and "Ours" is version 2 at the delta of results/params_v2.json.
Score: Eq. 4 (%), 3000-10000 A, mean over the tests of a model, then the models of a type, then both types equally.

    python evaluate.py [--version v1|v2] [--split heldout|dev] [--workers N] [--limit N]
writes results/table_<split><_v2>.csv and .tex, and the per-test errors (and predictions) under data.SCRATCH/.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import baselines
import blackbody as bb
import data
import fit

NAMES = {"linear": "Linear, rescaled", "ot": "``OT'' (2024), rescaled", "geometric": "Geometric mean, rescaled",
         "geometric_bb": "Geometric mean rel. to black body, rescaled", "ours_v1": "Ours v1",
         "notransport_v2": "No-transport limit (v2)", "ours": "Ours"}
ORDER = ["linear", "ot", "geometric", "ours"]
ORDER_V2 = ["linear", "ot", "geometric", "geometric_bb", "ours_v1", "notransport_v2", "ours"]


def geometric_bb(M_a, M_b, alpha, F_t, edges):
    """Pixel-wise geometric mean of the spectra divided by the black-body reference, times the reference at alpha,
    rescaled to F_t."""
    R = bb.reference(M_a, M_b, alpha, F_t, edges, np.array([0.0, alpha, 1.0]))["R"]
    out = R[1] * np.exp((1 - alpha) * np.log(M_a / R[0]) + alpha * np.log(M_b / R[2]))
    return out * F_t / out.sum()


def _evaluate(job):
    row, params = job
    m = fit.MODELS[row.model]
    truth = m["mass"][row.j]
    preds = baselines.predict(m["mass"][row.i], m["mass"][row.k], row.alpha, truth.sum(), m["wave"])
    preds["ours"], info = fit.predict(m, row, params["delta"], params["K"])
    if fit.VERSION == "v2":
        preds["geometric_bb"] = geometric_bb(m["mass"][row.i], m["mass"][row.k], row.alpha, truth.sum(), m["edges"])
        preds["notransport_v2"] = info["notransport"][params["K"] // 2]
    conv = {"ours": info["converged"]}
    rows = [dict(model=row.model, type=row.type, i=row.i, j=row.j, k=row.k, alpha=row.alpha, gap=row.gap,
                 method=k, eps=data.eps(truth, v), converged=conv.get(k, True)) for k, v in preds.items()]
    return rows, {k: v.astype(np.float32) for k, v in preds.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="heldout", choices=["heldout", "dev"])
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    p.add_argument("--limit", type=int, help="random subset of tests (quick check)")
    p.add_argument("--version", default="v1", choices=["v1", "v2"])
    p.add_argument("--params", help="default results/params<_v2>.json")
    args = p.parse_args()
    fit.VERSION = args.version
    params = json.load(open(args.params or data.RESULTS / f"params{fit.suffix(args.version)}.json"))
    fit.MODELS = data.load(args.split)
    tests = data.tests(fit.MODELS)
    if args.limit:
        tests = tests.sample(args.limit, random_state=0)
    recs = data.records(tests)
    with Pool(args.workers) as pool:
        out = pool.map(_evaluate, [(r, params) for r in recs], chunksize=1)
    res = pd.DataFrame([r for rows, _ in out for r in rows])

    tab = data.table(res).reindex([k for k in (ORDER if args.version == "v1" else ORDER_V2) if k in set(res.method)])
    tab.index = [NAMES[k] for k in tab.index]
    n = res[res.method == "ours"]
    tag = args.split + fit.suffix(args.version) + (f"_limit{args.limit}" if args.limit else "")
    data.SCRATCH.mkdir(parents=True, exist_ok=True)
    res.to_csv(data.SCRATCH / f"tests_{tag}.csv", index=False)
    np.savez_compressed(data.SCRATCH / f"predictions_{tag}.npz", tests=tests.to_records(index=False, column_dtypes={"model": "U16", "type": "U4"}),
                        **{k: np.stack([pr[k] for _, pr in out]) for k in out[0][1]})
    tab.round(2).to_csv(data.RESULTS / f"table_{tag}.csv")
    tab[["II", "Ia", "all"]].to_latex(data.RESULTS / f"table_{tag}.tex", float_format="%.2f")
    print(f"{args.split}: {len(tests)} tests ({(n.type == 'II').sum()} II, {(n.type == 'Ia').sum()} Ia), "
          f"c delta = {params['delta_kms']:.0f} km/s, "
          f"K = {params['K']}, version {args.version}, not converged: {int((~res.converged).sum())}")
    print("Eq. 4 error (%), 3000-10000 A, type-balanced, brightness given\n" + tab.round(2).to_string())


if __name__ == "__main__":
    main()
