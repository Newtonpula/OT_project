"""Rescore the same endpoint predictions before and after revealing the target total."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from compare_paper import band_response, calibrated_error
from otrep.barycenter import cost_matrix
from otrep.metrics import eps
from pilot import ModelDataset, interpolate, predict


def paired_errors(estimate, target):
    corrected = estimate * (target.sum() / estimate.sum())
    np.testing.assert_allclose(corrected.sum(), target.sum(), rtol=1e-13, atol=0)
    return float(eps(target, estimate)), float(eps(target, corrected))


def evaluate(dataset, reference, length, steps):
    reader = ModelDataset(dataset)
    for model in sorted({r["model"] for r in reference}):
        rows = [r for r in reference if r["model"] == model]
        data = reader.ot_measures(model, window=(3000, 10000))
        phases = {float(t): i for i, t in enumerate(data["t"])}
        left, truth, right = [
            data["mass"][[phases[float(row[key])] for row in rows]]
            for key in ("ph1", "ph2", "ph3")
        ]
        alpha = np.array([float(row["alpha"]) for row in rows])
        total_a, total_b = left.sum(axis=1), right.sum(axis=1)
        shape, _ = interpolate(left / total_a[:, None], right / total_b[:, None], alpha,
                               M=cost_matrix(data["wave"]), solver="paper", backend="numpy")
        paper = shape * ((1-alpha)*total_a + alpha*total_b)[:, None]
        response = band_response(data["wave"])
        for i, ref in enumerate(rows):
            pred, _, _ = predict(left[i], right[i], alpha[i:i+1], data["wave"], length, steps)
            row = {key: ref[key] for key in ("model", "type", "ph1", "ph2", "ph3", "alpha")}
            for method, estimate, archived in (("paper", paper[i], "original"),
                                               ("wfr", pred["wfr"][0], "wfr")):
                np.testing.assert_allclose(calibrated_error(estimate, truth[i], response),
                                           float(ref[archived]), rtol=1e-8, atol=1e-12)
                row[method+"_hidden"], row[method+"_exact"] = paired_errors(estimate, truth[i])
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reference", type=Path, help="Figure 3 paired results directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.reference/"scores.csv").open() as f:
        reference = list(csv.DictReader(f))
    cfg = json.loads((args.reference/"config.json").read_text())
    rows = list(evaluate(args.dataset, reference, cfg["length"], cfg["steps"]))
    keys = [(r["model"], r["ph1"], r["ph2"], r["ph3"]) for r in rows]
    assert len(set(keys)) == len(rows) == 258
    columns = ["paper_hidden", "wfr_hidden", "paper_exact", "wfr_exact"]
    by_model = {name: {k: np.mean([r[k] for r in rows if r["model"] == name]) for k in columns}
                for name in sorted({r["model"] for r in rows})}
    by_type = {}
    for kind in ("Ia", "II"):
        names = sorted({r["model"] for r in rows if r["type"] == kind})
        by_type[kind] = {k: np.mean([by_model[n][k] for n in names]) for k in columns}
    overall = {k: np.mean([v[k] for v in by_type.values()]) for k in columns}
    summary = dict(overall=overall, by_type=by_type, by_model=by_model, n=len(rows),
                   metric="Eq. 4, mean absolute relative residual per wavelength bin",
                   length_angstrom=cfg["length"], steps=cfg["steps"], seed=None, split_seed=42,
                   dataset=str(args.dataset.resolve()), reference=str(args.reference),
                   slurm_job=os.getenv("SLURM_JOB_ID"))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(overall)


if __name__ == "__main__":
    main()
