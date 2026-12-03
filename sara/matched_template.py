"""Evaluate endpoint-matched spectral templates on the brightness-known Figure 3 task."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lam.reference import Template, reference
from replicate_paper_results.otrep.metrics import eps
from replicate_paper_results.otrep.pairs import triplets

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "wfr/results/figure3-paired/scores.csv"
WINDOW = (3000, 10000)
PHASES = {"Ia": (-5.0, 30.0), "II": (-120.0, 0.0)}
HELDOUT = ("DDC10", "DDC25", "PDDEL1", "PDDEL11", "m15mlt3", "m15z2m3")
NEIGHBOR_COUNTS = (1, 2, 3)
BASELINES = ("geometric", "average_template")


def load_models(dataset):
    from snprep.load import ModelDataset

    reader = ModelDataset(dataset)
    models = {}
    for name in sorted(reader.names()):
        kind = reader.info(name)["type"]
        data = reader.ot_measures(name, window=WINDOW)
        order = np.argsort(data["t"])
        phase, mass = data["t"][order], data["mass"][order]
        if (kind not in PHASES or len(phase) < 2 or not np.all(np.isfinite(phase))
                or np.any(np.diff(phase) <= 0) or not np.all(np.isfinite(mass) & (mass > 0))):
            raise ValueError(f"{name}: need a known type, distinct phases, and positive finite flux.")
        models[name] = dict(type=kind, t=phase, mass=mass)
    return models


def development_cases(model):
    lo, hi = PHASES[model["type"]]
    window_indices = np.flatnonzero((model["t"] >= lo) & (model["t"] <= hi))
    indices, _ = triplets(model["t"][window_indices], max_gap=45.0)
    return window_indices[indices]


def heldout_cases(models):
    cases = {name: [] for name in HELDOUT}
    phase_indices = {name: {float(t): i for i, t in enumerate(models[name]["t"])} for name in HELDOUT}
    seen = set()
    with ARCHIVE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["model"]
            phases = tuple(float(row[key]) for key in ("ph1", "ph2", "ph3"))
            if (name not in cases or row["type"] != models[name]["type"]
                    or not phases[0] < phases[1] < phases[2] or (name, phases) in seen):
                raise ValueError(f"Unexpected or duplicate archived Figure 3 triplet: {name}, {phases}")
            try:
                cases[name].append(tuple(phase_indices[name][t] for t in phases))
            except KeyError as error:
                raise ValueError(f"{name}: archived phase {error} missing from the HDF5 dataset.") from error
            seen.add((name, phases))
    if len(seen) != 258 or not all(cases.values()):
        raise ValueError("Expected all 258 archived triplets from the six Figure 3 held-out models.")
    return cases


def log_shape_change(left_log, right_log):
    change = right_log - left_log
    return change - change.mean()


def ranked_corrections(templates, phases, alpha, left_log, right_log):
    """Rank by endpoint shape change. Each returned correction describes curvature in log flux."""
    change = log_shape_change(left_log, right_log)
    candidates = []
    for name, (candidate_phases, template) in templates.items():
        if candidate_phases[0] <= phases[0] and phases[-1] <= candidate_phases[-1]:
            a, middle, b = template(phases)
            distance = np.mean((change - log_shape_change(a, b)) ** 2)
            correction = middle - ((1 - alpha) * a + alpha * b)
            candidates.append((distance, name, correction))
    return sorted(candidates, key=lambda candidate: (candidate[0], candidate[1]))


def calibrate(log_flux, total):
    shape = np.exp(log_flux - log_flux.max())
    return shape * (total / shape.sum())


def match_key(count):
    return f"matched_k{count}"


def evaluate(models, cases, counts):
    for name, indices in cases.items():
        model = models[name]
        pool = {other: candidate for other, candidate in models.items()
                if other != name and other not in HELDOUT and candidate["type"] == model["type"]}
        if not pool:
            raise ValueError(f"{name}: no same-type development templates.")
        average = Template(pool.values())
        templates = {other: (candidate["t"], Template([candidate])) for other, candidate in pool.items()}
        for i, j, k in indices:
            phases = model["t"][[i, j, k]]
            alpha = (phases[1] - phases[0]) / (phases[2] - phases[0])
            left, truth, right = model["mass"][[i, j, k]]
            total = truth.sum()
            left_log, right_log = np.log(left), np.log(right)
            geometric = (1 - alpha) * left_log + alpha * right_log
            anchored = reference(average, "anchored", phases[0], phases[2], left, right, np.array([alpha]))[0]
            ranked = ranked_corrections(templates, phases, alpha, left_log, right_log)
            row = dict(model=name, type=model["type"], ph1=float(phases[0]), ph2=float(phases[1]),
                       ph3=float(phases[2]), alpha=float(alpha), target_total=float(total),
                       geometric=float(eps(truth, calibrate(geometric, total))),
                       average_template=float(eps(truth, calibrate(np.log(anchored), total))),
                       candidates=len(ranked))
            for count in counts:
                neighbors = ranked[:count]
                key = match_key(count)
                if neighbors:
                    correction = np.mean([item[2] for item in neighbors], axis=0)
                    row[key] = float(eps(truth, calibrate(geometric + correction, total)))
                else:
                    row[key] = row["average_template"]
                row[f"{key}_neighbors"] = " ".join(item[1] for item in neighbors)
            yield row


def summarize(rows, methods):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["type"], row["model"]), []).append(row)
    by_model = {name: {method: float(np.mean([r[method] for r in group])) for method in methods}
                for (_, name), group in grouped.items()}
    by_type = {
        kind: {method: float(np.mean([by_model[name][method] for sn_type, name in grouped if sn_type == kind]))
               for method in methods}
        for kind in PHASES
    }
    overall = {method: float(np.mean([group[method] for group in by_type.values()])) for method in methods}
    return dict(n=len(rows), by_model=by_model, by_type=by_type, overall=overall,
                average_template_fallbacks=sum(row["candidates"] == 0 for row in rows))


def run(dataset, output):
    models = load_models(dataset)
    development = {name: development_cases(model) for name, model in models.items() if name not in HELDOUT}
    if len(development) != 16 or any(len(cases) == 0 for cases in development.values()):
        raise ValueError("Expected 16 development models with Figure 3 triplets.")
    heldout = heldout_cases(models)

    dev_rows = list(evaluate(models, development, NEIGHBOR_COUNTS))
    dev_summary = summarize(dev_rows, BASELINES + tuple(map(match_key, NEIGHBOR_COUNTS)))
    best_count = min(NEIGHBOR_COUNTS, key=lambda count: dev_summary["overall"][match_key(count)])
    held_rows = list(evaluate(models, heldout, (best_count,)))
    held_summary = summarize(held_rows, BASELINES + (match_key(best_count),))

    summary = dict(
        dataset=str(dataset.resolve()), reference=str(ARCHIVE.relative_to(ROOT)),
        slurm_job=os.getenv("SLURM_JOB_ID"), split_seed=42, heldout_models=list(HELDOUT),
        calibration="Each prediction is globally rescaled to the exact target total flux.",
        metric="Eq. 4 mean absolute relative residual per wavelength bin (fractional units).",
        window_angstrom=list(WINDOW), weighting="Mean over triplets within model, models within type, and types equally.",
        ranking="Mean squared difference in centered endpoint log-flux changes, among templates spanning both phases.",
        candidate_neighbor_counts=list(NEIGHBOR_COUNTS), selected_neighbors=best_count,
        development=dev_summary, heldout=held_summary,
    )
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("development.csv", dev_rows), ("heldout.csv", held_rows)):
        with (output / filename).open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(dev_rows)} development and {len(held_rows)} held-out triplets to {output}.")


def check():
    phases = np.array([0.0, 1.0, 2.0])
    left = np.array([1.0, 1.0])
    right = np.array([4.0, 1.0])
    middle = np.array([1.0, 3.0])
    match = dict(t=phases, mass=np.array([3 * left, 3 * middle, 9 * right]))
    other = dict(t=phases, mass=np.array([left, left, right[::-1]]))
    templates = {name: (data["t"], Template([data])) for name, data in (("match", match), ("other", other))}
    ranked = ranked_corrections(templates, phases, 0.5, np.log(left), np.log(right))
    assert [name for _, name, _ in ranked] == ["match", "other"]
    estimate = calibrate(0.5 * (np.log(left) + np.log(right)) + ranked[0][2], middle.sum())
    np.testing.assert_allclose(estimate, middle)
    assert not ranked_corrections(templates, [-1.0, 1.0, 2.0], 2 / 3, np.log(left), np.log(right))

    models = {"DDC10": dict(type="Ia", t=phases, mass=np.array([left, middle, right])),
              "DDC25": dict(type="Ia", **match), "good": dict(type="Ia", **match), "bad": dict(type="Ia", **other)}
    row, = evaluate(models, {"DDC10": [(0, 1, 2)]}, (1,))
    assert row["matched_k1_neighbors"] == "good" and row["candidates"] == 2
    assert row["matched_k1"] < 1e-12 < row["average_template"]
    dev_row, = evaluate(models, {"good": [(0, 1, 2)]}, (1,))
    assert dev_row["matched_k1_neighbors"] == "bad"
    print("Passed synthetic checks for ranking, exact-total calibration, phase coverage, and split isolation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check", action="store_true", help="Run a small synthetic check without the HDF5 dataset.")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.dataset is None or args.output is None:
        parser.error("pass DATASET OUTPUT for the benchmark or --check for the synthetic check")
    else:
        run(args.dataset, args.output)


if __name__ == "__main__":
    main()
