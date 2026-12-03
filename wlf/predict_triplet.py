"""WLF prediction of one hidden spectrum, for the poster's real-triplet figure (an illustration, not a test).

    python wlf/predict_triplet.py OUTPUT_DIR [--model DDC15] [--hidden 4.19] [--delta 15] [--offset 0]
                                  [--beta 1e-4] [--length 30] [--iters 400]

Thins the model's trajectory exactly as the benchmark does (common.split), checks that the hidden epoch lies
strictly between two consecutive training epochs, fits one unbalanced flow (run1 settings) and writes
OUTPUT_DIR/<model>_<hidden>.npz: wave, truth, left, right, t (left, hidden, right), alpha, wlf, log_spline,
t_train, and the flow diagnostics.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from common import load, log_spline, scores, split
from flow import Flow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="DDC15")
    p.add_argument("--hidden", type=float, default=4.19)
    p.add_argument("--delta", type=float, default=15.0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--beta", type=float, default=1e-4)
    p.add_argument("--length", type=float, default=30.0)
    p.add_argument("--iters", type=int, default=400)
    args = p.parse_args()
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
    args.output.mkdir(parents=True, exist_ok=True)
    d = load(args.model)
    train, _ = split(d["t"], d["type"], args.delta, args.offset)
    h = int(np.argmin(abs(d["t"] - args.hidden)))
    assert h not in train, "hidden epoch is a training epoch"
    k = int(np.searchsorted(d["t"][train], d["t"][h])) - 1
    a, b = train[k], train[k + 1]
    alpha = (d["t"][h] - d["t"][a]) / (d["t"][b] - d["t"][a])
    print(f"train {np.round(d['t'][train], 2)}; hidden {d['t'][h]:.2f} between {d['t'][a]:.2f} and "
          f"{d['t'][b]:.2f}, alpha {alpha:.3f}", flush=True)
    t0 = time.time()
    flow = Flow(d["wave"], d["t"][train], d["mass"][train], length=args.length, beta=args.beta)
    fit0 = flow.loss()[1]
    fit, action = flow.fit(iters=args.iters, log=lambda s: print(s, flush=True))
    wlf = flow.predict(k, alpha)
    spline = log_spline(d["t"][train], d["mass"][train], np.array([d["t"][h]]))[0]
    diag = dict(vars(args), output=str(args.output), fit_init=fit0, fit=fit, action=action,
                mean_abs_v=flow.pot.v.abs().mean().item(), seconds=time.time() - t0,
                eps_wlf=scores(d["mass"][h], wlf), eps_log_spline=scores(d["mass"][h], spline),
                slurm_job=os.getenv("SLURM_JOB_ID"))
    print(json.dumps(diag, default=str), flush=True)
    stem = f"{args.model}_{d['t'][h]:+.2f}"
    np.savez(args.output / f"{stem}.npz", wave=d["wave"], truth=d["mass"][h], left=d["mass"][a],
             right=d["mass"][b], t=d["t"][[a, h, b]], alpha=alpha, wlf=wlf, log_spline=spline,
             t_train=d["t"][train], diag=json.dumps(diag, default=str))


if __name__ == "__main__":
    main()
