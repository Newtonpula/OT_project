"""Poster figures (results/*.png):

  example_heldout.png   one SN Ia and one SN II held-out triplet (the test with the median error of "Ours" in each
                        type): true hidden spectrum and the predictions, with the relative error per bin below
  delta_dev.png         dev Eq. 4 error (K = 8, as fitted) against c*delta, with the prior delta0

Needs results/fit_grid.csv, results/prior.json and data.SCRATCH/{tests,predictions}_heldout.npz (evaluate.py).
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import data  # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COLORS = {"ours": "#257de0", "geometric": "#f47230", "linear": "#00b894", "ot": "#f2a600"}
LABELS = {"ours": "Ours", "geometric": "Geometric mean", "linear": "Linear", "ot": '"OT" (2024)'}


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def example():
    res = pd.read_csv(data.SCRATCH / "tests_heldout.csv")
    pred = np.load(data.SCRATCH / "predictions_heldout.npz")
    tests = pd.DataFrame(pred["tests"])
    models = data.load("heldout")
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
    for col, kind in enumerate(("Ia", "II")):
        ours = res[(res.method == "ours") & (res.type == kind)].reset_index(drop=True)
        row = ours.iloc[(ours.eps - ours.eps.median()).abs().argmin()]
        idx = int(np.flatnonzero((tests.model == row.model) & (tests.i == row.i) & (tests.j == row.j)
                                 & (tests.k == row.k))[0])
        m = models[row.model]
        dl = np.diff(m["edges"])
        truth = m["mass"][row.j] / dl
        top, bot = axes[0, col], axes[1, col]
        top.plot(m["wave"], truth, color=INK, lw=2.2, label=f"Truth (t = {m['t'][row.j]:.1f} d)")
        for k in ("linear", "ot", "geometric", "ours"):
            f = pred[k][idx] / dl
            e = res[(res.method == k) & (res.model == row.model) & (res.j == row.j) & (res.i == row.i)
                    & (res.k == row.k)].eps.iloc[0]
            top.plot(m["wave"], f, color=COLORS[k], lw=1.6 if k != "ours" else 2.0, label=f"{LABELS[k]}: {e:.1f}%")
            bot.plot(m["wave"], 100 * np.abs(f - truth) / truth, color=COLORS[k], lw=1.2)
        top.set_title(f"SN {kind}, {row.model}: t_a = {m['t'][row.i]:.1f} d, t_b = {m['t'][row.k]:.1f} d "
                      f"(α = {row.alpha:.2f})", color=INK, fontsize=11, loc="left")
        top.set_ylabel(r"$f_\lambda$ [erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]", color=INK)
        bot.set_ylabel("|error| / truth [%]", color=INK)
        bot.set_xlabel("Wavelength [Å]", color=INK)
        bot.set_yscale("log")
        top.legend(frameon=False, fontsize=9)
        for ax in (top, bot):
            style(ax)
    fig.tight_layout()
    fig.savefig(data.RESULTS / "example_heldout.png", dpi=200)


def delta_curve():
    g = pd.read_csv(data.RESULTS / "fit_grid.csv").sort_values("delta")
    prior = json.load(open(data.RESULTS / "prior.json"))["all"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for col, color, label in (("all", COLORS["ours"], "Ia and II equally"), ("Ia", "#6b6b6b", "SN Ia"),
                              ("II", "#b0b0b0", "SN II")):
        ax.plot(g.delta_kms, g[col], color=color, lw=2 if col == "all" else 1.4, marker="o", ms=7 if col == "all"
                else 5, label=label)
    b = g.loc[g["all"].idxmin()]
    ax.annotate(f"{b['all']:.2f}%", (b.delta_kms, b["all"]), textcoords="offset points", xytext=(0, -16),
                ha="center", color=INK, fontsize=9)
    ax.axvline(prior["delta0_kms"], color=MUTED, ls="--", lw=1.2)
    ax.text(prior["delta0_kms"], ax.get_ylim()[1], r" prior $\sigma_\omega/\sigma_g$", color=MUTED, va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel(r"$c\,\delta$ [km/s]", color=INK)
    ax.set_ylabel("Dev Eq. 4 error [%], type-balanced", color=INK)
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(data.RESULTS / "delta_dev.png", dpi=200)


if __name__ == "__main__":
    delta_curve()
    example()
