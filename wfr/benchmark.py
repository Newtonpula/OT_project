"""Compare endpoint interpolation on prespecified single and three-epoch gaps."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from pilot import ModelDataset, predict


def trough(wave, mass, kind):
    # Fixed windows around the blue absorption troughs near Si II and H alpha.
    lo, hi = (5900, 6300) if kind == "Ia" else (6050, 6500)
    use = (wave >= lo) & (wave <= hi)
    w, f = wave[use], mass[use]
    pad = 3
    continuum = np.interp(
        w, [w[:pad].mean(), w[-pad:].mean()], [f[:pad].mean(), f[-pad:].mean()]
    )
    depth = 1 - f / continuum
    k = np.argmax(depth)
    if k < pad or k >= len(w) - pad or depth[k] < 0.05:
        return np.nan, np.nan
    return w[k], depth[k]


def evaluate(dataset, names, lengths, steps):
    for name in sorted(names):
        series = dataset.ot_measures(name, window=(3000, 10000))
        order = np.argsort(series["t_exp"])
        ages, mass = series["t_exp"][order], series["mass"][order]
        for fraction in (0.25, 0.65):
            start = int(fraction * (len(ages) - 1))
            for span in (2, 4):
                end = start + span
                gap = ages[end] - ages[start]
                frac = (ages[start + 1 : end] - ages[start]) / gap
                for length in lengths:
                    pred, _, info = predict(
                        mass[start], mass[end], frac, series["wave"], length, steps
                    )
                    for method, predictions in pred.items():
                        if method != "wfr" and length != lengths[0]:
                            continue
                        for idx, estimate in enumerate(predictions, start + 1):
                            target = mass[idx]
                            flux = target.sum()
                            kind = dataset.info(name)["type"]
                            w0, d0 = trough(series["wave"], target, kind)
                            w1, d1 = trough(series["wave"], estimate, kind)
                            yield dict(
                                truth_trough=w0,
                                estimated_trough=w1,
                                depth_error=abs(d1 - d0),
                                model=name,
                                type=dataset.info(name)["type"],
                                method=method,
                                length=length if method == "wfr" else 0,
                                start=ages[start],
                                end=ages[end],
                                day=ages[idx],
                                hidden=span - 1,
                                relative_l1=abs(estimate - target).sum() / flux,
                                brightness=abs(estimate.sum() / flux - 1),
                                shape_l1=abs(
                                    estimate / estimate.sum() - target / flux
                                ).sum(),
                                mean_relative=np.mean(abs(estimate / target - 1)),
                            )


def score(rows, method, length, metric="relative_l1"):
    selected = [r for r in rows if r["method"] == method and r["length"] == length]
    types = []
    for kind in ("Ia", "II"):
        group = [r for r in selected if r["type"] == kind]
        types.append(
            np.mean(
                [
                    np.mean([r[metric] for r in group if r["model"] == m])
                    for m in sorted({r["model"] for r in group})
                ]
            )
        )
    return float(np.mean(types))


def save_rows(path, stream):
    rows = []
    with path.open("x", newline="") as f:
        for row in stream:
            if not rows:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            f.flush()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument(
        "split", type=Path, help="Existing result.json containing heldout_models"
    )
    p.add_argument("output", type=Path)
    args = p.parse_args()
    dataset = ModelDataset(args.dataset)
    held = json.loads(args.split.read_text())["heldout_models"]
    dev = sorted(set(dataset.names()) - set(held))
    lengths, steps = [30.0, 100.0, 300.0], 8
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(
        dataset=str(args.dataset.resolve()),
        development=dev,
        heldout=held,
        lengths=lengths,
        steps=steps,
        window=[3000, 10000],
        seed=None,
        split_seed=42,
        job=os.getenv("SLURM_JOB_ID"),
        fractions=[0.25, 0.65],
        spans=[2, 4],
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    rows = save_rows(
        args.output / "development.csv", evaluate(dataset, dev, lengths, steps)
    )
    validation = {ell: score(rows, "wfr", ell) for ell in lengths}
    best = min(validation, key=validation.get)
    test = save_rows(
        args.output / "heldout.csv", evaluate(dataset, held, [best], steps)
    )
    result = dict(
        development_wfr=validation,
        selected_length=best,
        heldout={
            method: score(test, method, best if method == "wfr" else 0)
            for method in ("linear", "balanced", "fisher_rao", "wfr")
        },
    )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
