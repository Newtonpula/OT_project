"""Score the frozen WFR interpolant on the archived Figure 3 held-out triplets."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from pilot import ModelDataset, predict, ROOT
from snprep.synphot import FILES
from otrep.metrics import eps


def band_response(wave):
    bands = []
    for band in "BVRIgri":
        path = ROOT / "data/meta/filters" / (FILES[band] + ".dat")
        wavelength, transmission = np.loadtxt(path, unpack=True)
        response = np.interp(wave, wavelength, transmission, left=0, right=0)
        response[[0, -1]] *= 0.5
        if response.sum() * np.diff(wave)[0] >= 0.95 * np.trapezoid(transmission, wavelength):
            bands.append(response / response.sum())
    return np.asarray(bands).T


def calibrated_error(prediction, truth, response):
    ratio = np.median((prediction @ response) / (truth @ response))
    return float(eps(truth[None, :], prediction[None, :] / ratio)[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("triplets", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    reader = ModelDataset(args.dataset)
    with args.triplets.open() as f:
        rows = list(csv.DictReader(f))
    args.output.mkdir(parents=True, exist_ok=False)
    length = json.loads((ROOT / "wfr/results/interpolation/summary.json").read_text())["selected_length"]
    config = dict(dataset=str(args.dataset), triplets=str(args.triplets), length=length, steps=8,
                  seed=None, job=os.environ.get("SLURM_JOB_ID"))
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    with (args.output / "scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "wfr", "fisher_rao"])
        writer.writeheader()
        for model in sorted({row["model"] for row in rows}):
            data = reader.ot_measures(model, window=(3000, 10000))
            phases = {float(t): i for i, t in enumerate(data["t"])}
            response = band_response(data["wave"])
            for row in rows:
                if row["model"] != model:
                    continue
                left, truth, right = data["mass"][[phases[float(row[k])] for k in ("ph1", "ph2", "ph3")]]
                alpha = float(row["alpha"])
                # Verify the joined spectrum, calibration and scoring against the archived linear result.
                linear = (1-alpha)*left/left.sum() + alpha*right/right.sum()
                np.testing.assert_allclose(calibrated_error(linear, truth, response), float(row["linear"]), rtol=1e-10)
                pred, _, _ = predict(left, right, np.array([alpha]), data["wave"], length, 8)
                for method in ("wfr", "fisher_rao"):
                    row[method] = calibrated_error(pred[method][0], truth, response)
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
