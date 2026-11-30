"""Withhold three consecutive DDC15 spectra and compare four endpoint-only paths."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geodesic import geodesic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replicate_paper_results"))
from otrep.interpolate import interpolate
from otrep import paths  # exposes the project's snprep reader
from snprep.load import ModelDataset


def predict(left, right, frac, wave, length, steps):
    width = float(wave[1] - wave[0])
    path, diagnostics = geodesic(left, right, width, length, steps)
    position = frac * steps
    k = position.astype(int)
    weight = (position - k)[:, None]
    a = frac[:, None]
    linear = (1 - a) * left + a * right
    edges = np.r_[wave - width / 2, wave[-1] + width / 2]
    shape, _ = interpolate(
        left / left.sum(), right / right.sum(), frac, solver="exact", edges=edges
    )
    predictions = dict(
        linear=linear,
        balanced=shape * linear.sum(axis=1)[:, None],
        fisher_rao=((1 - a) * np.sqrt(left) + a * np.sqrt(right)) ** 2,
        wfr=(1 - weight) * path[k] + weight * path[k + 1],
    )
    return predictions, path, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--length", type=float, default=100.0)
    args = parser.parse_args()
    data = ModelDataset(args.dataset).ot_measures("DDC15", window=(3000, 10000))
    wave = data["wave"]
    width = float(np.diff(wave)[0])
    np.testing.assert_allclose(np.diff(wave), width)
    order = np.argsort(data["t_exp"])
    # First retained epoch at or after day 12, fixed independently of fluxes.
    start = np.searchsorted(data["t_exp"][order], 12.0)
    block = order[start : start + 5]
    ages, truth = data["t_exp"][block], data["mass"][block]
    if len(block) != 5 or np.any(np.diff(ages) <= 0):
        raise ValueError("Pilot needs five successive distinct epochs")
    left, right = truth[[0, -1]]
    frac = (ages[1:-1] - ages[0]) / (ages[-1] - ages[0])
    predictions, path, diagnostics = predict(
        left, right, frac, wave, args.length, args.steps
    )
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(
        model="DDC15",
        ages_days=ages.tolist(),
        dataset=str(args.dataset.resolve()),
        steps=args.steps,
        length_angstrom=args.length,
        bin_width_angstrom=width,
        window_angstrom=[3000, 10000],
        deterministic=True,
        seed=None,
        job=os.getenv("SLURM_JOB_ID"),
        diagnostics=diagnostics,
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    with (args.output / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["method", "age_days", "relative_l1", "relative_brightness", "shape_l1"]
        )
        for method, pred in predictions.items():
            for day, target, estimate in zip(ages[1:-1], truth[1:-1], pred):
                writer.writerow(
                    [
                        method,
                        day,
                        abs(estimate - target).sum() / target.sum(),
                        abs(estimate.sum() / target.sum() - 1),
                        abs(estimate / estimate.sum() - target / target.sum()).sum(),
                    ]
                )
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    times = np.linspace(ages[0], ages[-1], args.steps + 1)
    vmax = truth.max() / width
    for ax, densities, epochs, title in zip(
        axes[0], [truth, path], [ages, times], ["Observed", "WFR"]
    ):
        mesh = ax.pcolormesh(
            wave, epochs, densities / width, shading="nearest", vmin=0, vmax=vmax
        )
        ax.set(title=title, ylabel="Age since explosion (days)")
        ax.scatter(
            [wave[0]] * 2,
            ages[[0, -1]],
            color="white",
            edgecolor="black",
            clip_on=False,
        )
    axes[0, 2].set_visible(False)
    fig.colorbar(mesh, ax=axes[0, :2], label="Flux density at 10 pc (erg s⁻¹ cm⁻² Å⁻¹)")
    for i, ax in enumerate(axes[1]):
        ax.plot(wave, truth[i + 1] / width, color="black", label="Hidden truth")
        for method, pred in predictions.items():
            ax.plot(wave, pred[i] / width, label=method, alpha=0.8, linewidth=0.8)
        ax.set(title=f"Day {ages[i+1]:.2f}", xlabel="Rest wavelength (Å)")
    axes[1, 0].legend(fontsize=8)
    fig.savefig(args.output / "sequence.png", dpi=150)
    plt.close(fig)
    print(json.dumps(config))


if __name__ == "__main__":
    main()
