"""Leave-one-model-out sensitivity for the frozen paired brightness benchmark.

The input is ``wfr/results/brightness-test/scores.csv`` (or an equivalent
paired score file). This script does not rerun either interpolant. For each
condition it averages triplets within model, models equally within type, and
then the two types equally, matching the benchmark aggregation. It then
repeats that aggregation after omitting each held-out model in turn.

Scores are Eq. 4 mean absolute relative residual per wavelength bin. The
``hidden`` columns use predictions without a brightness correction; the
``exact`` columns multiply each prediction by true_total / predicted_total
before scoring. The predictions were checked against the archived
photometrically calibrated errors when the paired benchmark was produced.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


CONDITIONS = {
    "hidden": ("paper_hidden", "wfr_hidden"),
    "exact": ("paper_exact", "wfr_exact"),
}
EXPECTED_MODELS = {
    "DDC10": "Ia",
    "DDC25": "Ia",
    "PDDEL1": "Ia",
    "PDDEL11": "Ia",
    "m15mlt3": "II",
    "m15z2m3": "II",
}


def read_scores(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"model", "type", *(col for pair in CONDITIONS.values() for col in pair)}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")

    seen = defaultdict(set)
    for row in rows:
        model, kind = row["model"], row["type"]
        if model not in EXPECTED_MODELS or EXPECTED_MODELS[model] != kind:
            raise ValueError(f"Unexpected model/type pair: {model}/{kind}")
        seen[model].add(kind)
        for column in required - {"model", "type"}:
            value = float(row[column])
            if value < 0:
                raise ValueError(f"Negative error in {column}: {value}")
            row[column] = value

    if set(seen) != set(EXPECTED_MODELS) or any(len(kinds) != 1 for kinds in seen.values()):
        raise ValueError("Expected all six Figure 3 held-out models, each with one type")
    return rows


def aggregate(rows, omitted=None):
    """Return type-balanced paper and WFR scores, in fractional error units."""
    selected = [row for row in rows if row["model"] != omitted]
    output = {}
    for condition, (paper_col, wfr_col) in CONDITIONS.items():
        model_means = defaultdict(lambda: defaultdict(list))
        for row in selected:
            model_means[row["type"]][row["model"]].append(
                (row[paper_col], row[wfr_col])
            )

        type_scores = {}
        for kind, models in model_means.items():
            pairs = [
                (
                    sum(paper for paper, _ in values) / len(values),
                    sum(wfr for _, wfr in values) / len(values),
                )
                for values in models.values()
            ]
            type_scores[kind] = tuple(
                sum(pair[i] for pair in pairs) / len(pairs) for i in range(2)
            )

        if set(type_scores) != {"Ia", "II"}:
            raise ValueError("Both types must remain after omission")
        paper = sum(type_scores[kind][0] for kind in ("Ia", "II")) / 2
        wfr = sum(type_scores[kind][1] for kind in ("Ia", "II")) / 2
        output[condition] = {
            "paper": paper,
            "wfr": wfr,
            "wfr_minus_paper": wfr - paper,
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="paired benchmark scores.csv")
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()

    rows = read_scores(args.scores)
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)

    records = []
    for omitted in [None, *sorted(EXPECTED_MODELS)]:
        result = aggregate(rows, omitted)
        record = {"omitted_model": omitted or "none"}
        for condition, values in result.items():
            for metric, value in values.items():
                record[f"{condition}_{metric}"] = value
        records.append(record)

    with (args.output / "leave_one_model_out.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    metadata = {
        "n_triplets": len(rows),
        "models": EXPECTED_MODELS,
        "aggregation": "triplets within model; models equally within type; types equally",
        "metric": "Eq. 4 mean absolute relative residual per wavelength bin, 3000-10000 Angstrom",
        "hidden_calibration": "none; score unmodified prediction",
        "exact_calibration": "multiply prediction by true total / predicted total before scoring",
        "prediction_check": "archived photometrically calibrated errors from paired benchmark",
        "input": str(args.scores),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(records)} aggregations for {len(rows)} paired triplets to {args.output}")


if __name__ == "__main__":
    main()
