"""Score every method on the test epochs of one model, for several thinning spacings and start offsets.

    python wlf/run.py MODEL OUTPUT_DIR [--deltas 5 10 20 30] [--offsets 0 1 2] [--betas 1e-3] [--iters 600]

Writes OUTPUT_DIR/MODEL_d<deltas>.csv (one row per test epoch and method: Eq. 4 with brightness hidden and with the
exact total) and OUTPUT_DIR/MODEL_d<deltas>.json (settings and flow diagnostics).
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from common import DATASET, HELDOUT, endpoint_methods, load, log_spline, scores, split
from flow import Flow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    p.add_argument("--deltas", type=float, nargs="+", default=[5, 10, 20, 30])
    p.add_argument("--offsets", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--betas", type=float, nargs="+", default=[1e-3])
    p.add_argument("--length", type=float, default=30.0)
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--no-balanced", action="store_true")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--dataset", default=DATASET)
    args = p.parse_args()
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
    args.output.mkdir(parents=True, exist_ok=True)
    d = load(args.model, args.dataset)
    rows, diag = [], []
    for delta in args.deltas:
        for offset in args.offsets:
            train, tests = split(d["t"], d["type"], delta, offset)
            if not tests:
                continue
            t_tr, m_tr = d["t"][train], d["mass"][train]
            preds = [dict() for _ in tests]
            if not args.no_baselines:
                spline = log_spline(t_tr, m_tr, np.array([d["t"][i] for _, i, _, _ in tests]))
                for n, (a, i, b, alpha) in enumerate(tests):
                    preds[n].update(endpoint_methods(d["wave"], d["mass"][a], d["mass"][b], alpha))
                    preds[n]["log_spline"] = spline[n]
            flows = [(f"wlf_uot_b{b:g}", dict(balanced=False, beta=b)) for b in args.betas]
            if not args.no_balanced:
                flows.append(("wlf_ot", dict(balanced=True, beta=args.betas[0])))
            for name, kw in flows:
                t0 = time.time()
                flow = Flow(d["wave"], t_tr, m_tr, length=args.length, **kw)
                fit0 = flow.loss()[1]
                fit, action = flow.fit(iters=args.iters)
                diag.append(dict(delta=delta, offset=offset, method=name, n_train=len(train), fit_init=fit0,
                                 fit=fit, action=action, mean_abs_v=flow.pot.v.abs().mean().item(),
                                 seconds=time.time() - t0))
                for n, (a, i, b, alpha) in enumerate(tests):
                    preds[n][name] = flow.predict(int(np.flatnonzero(train == a)[0]), alpha)
            for n, (a, i, b, alpha) in enumerate(tests):
                for method, est in preds[n].items():
                    hidden, exact = scores(d["mass"][i], est)
                    rows.append(dict(model=args.model, type=d["type"], heldout=args.model in HELDOUT,
                                     delta=delta, offset=offset, ph1=d["t"][a], ph2=d["t"][i], ph3=d["t"][b],
                                     gap=d["t"][b] - d["t"][a], alpha=alpha, method=method,
                                     hidden=hidden, exact=exact))
    stem = args.model + "_d" + "-".join(f"{x:g}" for x in args.deltas)
    with (args.output / f"{stem}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = dict(vars(args), output=str(args.output), dataset=args.dataset, flows=diag,
                slurm_job=os.getenv("SLURM_JOB_ID"), slurm_array_task=os.getenv("SLURM_ARRAY_TASK_ID"),
                split_seed=42, metric="Eq. 4 over 3000-10000 A; hidden = as predicted, exact = rescaled to true total")
    (args.output / f"{stem}.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
