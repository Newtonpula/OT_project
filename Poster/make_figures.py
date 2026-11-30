"""Figures for the poster (vector PDFs in Poster/figures/).

    /scratch/ql2221/envs/ot_wlf/bin/python Poster/make_figures.py H5 [WLF_RUN]

H5       data/processed/model_spectra_ot.h5 (see data/data_description.md)
WLF_RUN  trajectory-benchmark run directory (default /scratch/ql2221/Claude/OT_project/wlf/run1)

Each figure is one function; edit or rerun any of them independently. Colours are fixed per method
(METHOD_COLORS) so a method has the same colour in every panel.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wfr"))
sys.path.insert(0, str(ROOT / "replicate_paper_results"))
from pilot import ModelDataset, predict  # noqa: E402
from otrep.barycenter import cost_matrix  # noqa: E402
from otrep.interpolate import interpolate  # noqa: E402
import moving_line  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
METHOD_COLORS = {"truth": INK, "linear": "#8a8a8a", "2024_OT": "#257de0", "exact W2": "#f47230",
                 "WFR": "#00b894", "WLF": "#6a4ce2"}
TYPE_COLORS = {"Ia": "#257de0", "II": "#f47230"}
TRIPLET = ("DDC15", -3.70, 4.19, 12.43)   # model, phases of left, hidden, right [d]
WLF_TRIPLET = Path("/scratch/ql2221/Claude/OT_project/wlf/triplet_DDC15/DDC15_+4.19.npz")

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def ramp(hex_color, n, light=0.25):
    """n shades of one hue from light to full (sequential = one hue)."""
    c = np.array(matplotlib.colors.to_rgb(hex_color))
    return [tuple(1 - (1 - c) * f) for f in np.linspace(light, 1.0, n)]


def density(mass):            # erg/s/cm^2/A at 10 pc, from mass per 5 A bin
    return mass / 5.0


def fig_supernova(reader):
    """What the data are: spectra change shape AND brightness with time."""
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.4), constrained_layout=True,
                             gridspec_kw=dict(height_ratios=[1.5, 1]))
    for col, (kind, model, phases) in enumerate((
            ("Ia", "DDC15", [-3.70, 1.93, 9.42, 19.39, 27.81]),
            ("II", "m15mlt3", [-116.35, -86.30, -57.66, -27.71, -3.01]))):
        d = reader.ot_measures(model, window=(3000, 10000))
        idx = [int(np.argmin(abs(d["t"] - p))) for p in phases]
        ax = axes[0, col]
        for i, c in zip(idx, ramp(TYPE_COLORS[kind], len(idx))):
            ax.plot(d["wave"], density(d["mass"][i]), color=c, lw=1.4, label=f"{d['t'][i]:+.0f} d")
        ax.set(yscale="log", title=f"SN {kind} model {model}", xlabel="wavelength (Å)",
               ylabel="flux density")
        ax.legend(title="phase", loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.2)
        ax = axes[1, col]
        for name in reader.names(sn_type=kind):
            m = reader.ot_measures(name, window=(3000, 10000))
            lo, hi = (-5, 30) if kind == "Ia" else (-120, 0)
            keep = (m["t"] >= lo) & (m["t"] <= hi)
            ax.plot(m["t"][keep], m["total"][keep], color=TYPE_COLORS[kind], lw=1.0, alpha=0.6)
        ax.set(yscale="log", xlabel="phase (days)", ylabel=r"brightness $F=\sum_j f^j$",
               title=f"brightness of all {len(reader.names(sn_type=kind))} SN {kind} models")
    fig.savefig(OUT / "supernova.pdf")
    plt.close(fig)


def load_triplet(reader):
    model, *phases = TRIPLET
    d = reader.ot_measures(model, window=(3000, 10000))
    idx = [int(np.argmin(abs(d["t"] - p))) for p in phases]
    (a, t, b), (ta, tt, tb) = d["mass"][idx], d["t"][idx]
    return d["wave"], a, t, b, (ta, tt, tb), (tt - ta) / (tb - ta)


def fig_task(reader, model="DDC15", spacing=10.0):
    """The task: a thinned trajectory of training spectra; rebuild a hidden epoch with alpha ~ 0.5."""
    d = reader.ot_measures(model, window=(3000, 10000), phase_range=(-5, 30))
    wave, mass, t = d["wave"], d["mass"], d["t"]
    train = [0]
    for k in range(1, len(t)):
        if t[k] - t[train[-1]] >= spacing - 0.5:
            train.append(k)
    best = None   # hidden epoch: alpha closest to 0.5 over all training intervals
    for a, b in zip(train[:-1], train[1:]):
        for k in range(a + 1, b):
            al = (t[k] - t[a]) / (t[b] - t[a])
            if best is None or abs(al - 0.5) < abs(best[1] - 0.5):
                best = (k, al)
    h, alpha = best
    rows = sorted(set(train) | {h}, key=lambda k: t[k])
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    scale = density(mass[rows]).max()
    for r, k in enumerate(rows):
        off = 0.9 * r
        is_h = k == h
        ax.plot(wave, density(mass[k]) / scale + off, color=MUTED if is_h else INK, ls="--" if is_h else "-",
                lw=1.4)
        tag = rf"$t={t[k]:+.1f}$ d" + (rf"  hidden, $\alpha={alpha:.2f}$" if is_h else "  training")
        ax.text(10080, off + 0.05, tag, va="bottom", ha="left", fontsize=11,
                color=MUTED if is_h else INK, weight="bold" if is_h else "normal")
    ax.set(xlabel="wavelength (Å)", yticks=[], xlim=(3000, 10000),
           title=rf"SN Ia {model}, $\Delta={spacing:.0f}$ d")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "task.pdf")
    plt.close(fig)


def fig_toy():
    """Why 1-D W2 can fail: it matches quantiles, so reddening drags a line."""
    wave = np.arange(3002.5, 10000, 5.0)
    edges = np.r_[wave - 2.5, wave[-1] + 2.5]
    tilt = 0.0452   # DDC15 Si II calibration of moving_line.py, panel (d)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), constrained_layout=True)
    for ax, (title, kind, shift, tl) in zip(axes, (("(a) a lone line moves 400 Å", "lone peak", 400.0, 0.0),
                                                   ("(b) line moves 20 Å, continuum reddens", "absorption", 20.0, tilt))):
        r1, r3, truth = moving_line.toy(wave, kind, shift, tl)
        out = moving_line.interpolations(r1, r3, edges)
        for y in (r1, r3):
            ax.plot(wave, y, color=GRID, lw=1.4)
        ax.plot(wave, truth, color=INK, lw=2.2, label="truth")
        ax.plot(wave, out["linear"], color=METHOD_COLORS["linear"], ls="--", label="linear")
        ax.plot(wave, out["exact"], color=METHOD_COLORS["exact W2"], label=r"exact $W_2$")
        ax.set(title=title, xlim=(5500, 6900) if kind == "lone peak" else (5600, 6400),
               xlabel="wavelength (Å)", yticks=[])
    axes[0].legend(loc="upper right")
    fig.savefig(OUT / "toy.pdf")
    plt.close(fig)


def fig_real(reader):
    """The same failure on a real SN Ia triplet: exact W2 shifts Si II; geometric-type methods don't."""
    wave, a, t, b, _, alpha = load_triplet(reader)
    edges = np.r_[wave - 2.5, wave[-1] + 2.5]
    ra, rb = a / a.sum(), b / b.sum()
    F = t.sum()
    shapes = {
        "linear": interpolate(ra, rb, alpha, method="linear")[0][0],
        "exact W2": interpolate(ra, rb, alpha, solver="exact", edges=edges)[0][0],
        "2024_OT": interpolate(ra, rb, alpha, M=cost_matrix(wave), solver="paper", backend="numpy")[0][0],
    }
    preds = {k: v * F for k, v in shapes.items()}
    methods = ["linear", "2024_OT", "exact W2"]
    if WLF_TRIPLET.exists():   # wlf/predict_triplet.py (Slurm 25249832): DDC15 thinned to delta = 15 d
        z = np.load(WLF_TRIPLET)
        assert np.allclose(z["truth"], t), "WLF triplet does not match TRIPLET"
        preds["WLF"] = z["wlf"] * F / z["wlf"].sum()
        methods.append("WLF")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    for ax, xlim in zip(axes, ((3000, 10000), (5600, 6700))):
        ax.plot(wave, density(t), color=INK, lw=2.4, label="truth")
        for k in methods:
            ax.plot(wave, density(preds[k]), color=METHOD_COLORS[k], lw=2.2 if k == "WLF" else 1.5,
                    ls="--" if k == "linear" else "-", label=k)
        ax.set(xlim=xlim, xlabel="wavelength (Å)")
    axes[0].set(ylabel="flux density", title="hidden spectrum, exact total imposed")
    axes[1].set(title="zoom: Si II 6355 Å")
    axes[1].axvline(6150, color=GRID, lw=1)
    axes[0].legend(ncol=1)
    fig.savefig(OUT / "real_triplet.pdf")
    plt.close(fig)


def fig_wlf(run):
    """Median error vs gap for the trajectory benchmark (brightness hidden, all 22 models)."""
    best = json.loads((run / "summary.json").read_text())["selected"]
    names = {"linear": "linear", "paper_ot": "2024_OT", "exact_w2": "exact W2", best: "WLF"}
    df = pd.concat([pd.read_csv(f) for f in sorted(run.glob("*_d*.csv")) if not f.name.startswith("table")],
                   ignore_index=True)
    df = df[df.method.isin(names)].replace({"method": names})
    df["gap_bin"] = pd.cut(df.gap, [0, 10, 20, 30, 45])
    med = df.groupby(["type", "gap_bin", "method"], observed=True).hidden.median().unstack("method")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 5.0), constrained_layout=True)
    for ax, kind in zip(axes, ("II", "Ia")):
        m = med.loc[kind]
        x = [f"{iv.left}–{iv.right}" for iv in m.index]
        for meth in names.values():
            ax.plot(x, 100 * m[meth], marker="o", ms=7, color=METHOD_COLORS[meth],
                    ls="--" if meth == "linear" else "-", lw=2.6 if meth == "WLF" else 1.6, label=meth)
        ax.set(title=f"SN {kind}", xlabel="gap between training spectra (d)",
               ylabel=r"median error $\epsilon$ (%)", yscale="log")
    axes[0].legend()
    fig.savefig(OUT / "wlf_gap.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    reader = ModelDataset(Path(sys.argv[1]))
    run = Path(sys.argv[2] if len(sys.argv) > 2 else "/scratch/ql2221/Claude/OT_project/wlf/run1")
    fig_supernova(reader)
    fig_real(reader)
    fig_wlf(run)


if __name__ == "__main__":
    main()
