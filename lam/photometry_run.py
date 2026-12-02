"""Trajectory benchmark, photometry-known setting (BVRI band fluxes of the hidden epoch are given).

    python lam/photometry_run.py OUTPUT_DIR [--workers 2]

Same split/tests as wlf/run.py. Methods (all use the true BVRI band fluxes of the hidden spectrum):
  <base>_mangled    linear, geometric, paper_ot (2024_OT), WFR geodesic (lam_c0), least action with the anchored
                    potential (lam_anchored, c = 0.3 as selected on dev in lam/run1): estimate colour-mangled to the
                    photometry (smooth multiplicative warp through the band effective wavelengths)
  lam_c0_bands      least action, no potential, band fluxes enforced at the hidden node (KL penalty weight 1e6)
  lam_anch_bands    least action, anchored potential c = 0.3, band fluxes enforced at the hidden node
Score: Eq. 4 over 3000-10000 A of the prediction as is (column `hidden`; `exact` = rescaled to the true total).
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
from common import DATASET, HELDOUT, cost_matrix, interpolate, load, scores, split  # noqa: E402
from photometry import band_matrix, mangle  # noqa: E402
from reference import Template, reference  # noqa: E402
from snprep.load import ModelDataset  # noqa: E402
from solver import grid, least_action  # noqa: E402

DELTAS, OFFSETS = (5.0, 10.0, 20.0, 30.0), (0, 1, 2)
C_ANCH, BAND_WEIGHT, STEPS, LENGTH = 0.3, 1e6, 8, 30.0


def run_model(job):
    model, out_dir = job
    data = {m: load(m) for m in ModelDataset(DATASET).names()}
    d = data[model]
    kind, t, f, wave = d["type"], d["t"], d["mass"], d["wave"]
    width = float(wave[1] - wave[0])
    R, eff = band_matrix(wave)
    M = cost_matrix(wave)
    template = Template([data[m] for m in data if data[m]["type"] == kind and m not in HELDOUT and m != model])
    cache, rows = {}, []
    tic = time.time()
    for delta in DELTAS:
        for offset in OFFSETS:
            for a, i, b, alpha in split(t, kind, delta, offset)[1]:
                if (a, i, b) not in cache:
                    times, k = grid(alpha, STEPS)
                    gap = t[b] - t[a]
                    target = R @ f[i]
                    ra, rb = f[a] / f[a].sum(), f[b] / f[b].sum()
                    q = reference(template, "anchored", t[a], t[b], f[a], f[b], times)
                    base = {
                        "linear": interpolate(ra, rb, alpha, method="linear")[0][0],
                        "geometric": interpolate(ra, rb, alpha, method="geometric")[0][0],
                        "2024_OT": interpolate(ra, rb, alpha, method="ot", M=M, solver="paper", backend="numpy")[0][0],
                        "lam_c0": least_action(f[a], f[b], times, width, LENGTH)[0][k],
                        "lam_anchored": least_action(f[a], f[b], times, width, LENGTH, gap=gap, q=q, c=C_ANCH)[0][k],
                    }
                    est = {f"{n}_mangled": mangle(e, wave, R, eff, target) for n, e in base.items()}
                    bands = (R, target, k, BAND_WEIGHT)
                    est["lam_c0_bands"] = least_action(f[a], f[b], times, width, LENGTH, gap=gap, bands=bands)[0][k]
                    est["lam_anch_bands"] = least_action(f[a], f[b], times, width, LENGTH, gap=gap, q=q, c=C_ANCH,
                                                         bands=bands)[0][k]
                    cache[(a, i, b)] = {m: scores(f[i], e) for m, e in est.items()}
                for method, (hidden, exact) in cache[(a, i, b)].items():
                    rows.append(dict(model=model, type=kind, heldout=model in HELDOUT, delta=delta, offset=offset,
                                     ph1=t[a], ph2=t[i], ph3=t[b], gap=t[b] - t[a], alpha=alpha, method=method,
                                     hidden=hidden, exact=exact))
    pd.DataFrame(rows).to_csv(Path(out_dir) / f"{model}.csv", index=False)
    return model, len(cache), time.time() - tic


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--models", nargs="*")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models or ModelDataset(DATASET).names()
    (out / "settings.txt").write_text(
        f"photometry known: Bessell BVRI, photon-weighted, discretized on 5 A bins\nheldout={HELDOUT} (seed 42)\n"
        f"c_anchored={C_ANCH} band_weight={BAND_WEIGHT} steps={STEPS} length={LENGTH}\n"
        "metric: Eq. 4 over 3000-10000 A, prediction as is (hidden column)\n")
    with Pool(args.workers) as pool:
        for model, n, sec in pool.imap_unordered(run_model, [(m, out) for m in models]):
            print(f"{model}: {n} distinct tests in {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
