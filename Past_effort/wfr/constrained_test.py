"""Method 2 on the Figure 3 held-out triplets: WFR geodesic with the hidden
spectrum's total flux imposed as a constraint at alpha, versus WFR followed by
rescaling. Same 258 triplets, metric (Eq. 4) and weighting as brightness_test."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from geodesic import constrained_geodesic
from pilot import ModelDataset  # also puts otrep on sys.path
from otrep.metrics import eps

KEYS = ("model", "type", "ph1", "ph2", "ph3", "alpha")


def evaluate(dataset, reference, length, steps, limit=None):
    reader = ModelDataset(dataset)
    for model in sorted({r["model"] for r in reference}):
        rows = [r for r in reference if r["model"] == model][:limit]
        data = reader.ot_measures(model, window=(3000, 10000))
        width = float(data["wave"][1] - data["wave"][0])
        phases = {float(t): i for i, t in enumerate(data["t"])}
        for ref in rows:
            left, truth, right = (data["mass"][phases[float(ref[k])]] for k in ("ph1", "ph2", "ph3"))
            alpha = float(ref["alpha"])
            start = time.perf_counter()
            free, _, m, _ = constrained_geodesic(left, right, None, alpha, width, length, steps)
            pinned, _, m, info = constrained_geodesic(left, right, truth.sum(), alpha, width, length, steps)
            rescaled = free[m] * truth.sum() / free[m].sum()
            row = {k: ref[k] for k in KEYS}
            row.update(wfr_node_exact=float(eps(truth, rescaled)),
                       wfr_constrained=float(eps(truth, pinned[m])),
                       shape_change_l1=float(abs(pinned[m] - rescaled).sum() / truth.sum()),
                       seconds=time.perf_counter() - start, iterations=info["iterations"])
            yield row


def summarize(rows, columns):
    by_model = {n: {k: float(np.mean([r[k] for r in rows if r["model"] == n])) for k in columns}
                for n in sorted({r["model"] for r in rows})}
    by_type = {}
    for kind in ("Ia", "II"):
        names = sorted({r["model"] for r in rows if r["type"] == kind})
        by_type[kind] = {k: float(np.mean([by_model[n][k] for n in names])) for k in columns}
    overall = {k: float(np.mean([v[k] for v in by_type.values()])) for k in columns}
    return overall, by_type, by_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reference", type=Path, help="Figure 3 paired results directory")
    parser.add_argument("brightness", type=Path, help="brightness-test results directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="triplets per model (smoke test)")
    args = parser.parse_args()
    with (args.reference / "scores.csv").open() as f:
        reference = list(csv.DictReader(f))
    with (args.brightness / "scores.csv").open() as f:
        old = {tuple(r[k] for k in KEYS[:5]): r for r in csv.DictReader(f)}
    cfg = json.loads((args.reference / "config.json").read_text())
    rows = list(evaluate(args.dataset, reference, cfg["length"], cfg["steps"], args.limit))
    for r in rows:
        prev = old[tuple(r[k] for k in KEYS[:5])]
        for k in ("paper_hidden", "paper_exact", "wfr_hidden", "wfr_exact"):
            r[k] = float(prev[k])
    if args.limit is None:
        assert len({tuple(r[k] for k in KEYS[:5]) for r in rows}) == len(rows) == 258
    columns = ["paper_hidden", "wfr_hidden", "paper_exact", "wfr_exact", "wfr_node_exact",
               "wfr_constrained", "shape_change_l1"]
    overall, by_type, by_model = summarize(rows, columns)
    summary = dict(overall=overall, by_type=by_type, by_model=by_model, n=len(rows),
                   metric="Eq. 4, mean absolute relative residual per wavelength bin, 3000-10000 A",
                   weighting="mean per model, then per type, then Ia/II average",
                   calibration="exact hidden total (wfr_node_exact: rescale after; wfr_constrained: constraint)",
                   length_angstrom=cfg["length"], steps=cfg["steps"], split_seed=42,
                   dataset=str(args.dataset.resolve()), reference=str(args.reference),
                   slurm_job=os.getenv("SLURM_JOB_ID"))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(overall, indent=1))


if __name__ == "__main__":
    main()
