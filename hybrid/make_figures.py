"""Figures and numbers for the hybrid on all spectra (run.py). The colours, fonts and layouts are copied from
Poster/make_duot_figures.py, so that the figures match the duot poster.

    python hybrid/make_figures.py [--data data/processed/model_spectra_ot.h5]

Reads results/tests.csv.gz, scores.csv.gz, observed.csv.gz and settings.json.

| Figure | Content | Layout |
| --- | --- | --- |
| figures/hybrid_when.pdf | gain of the hybrid over GM against Delta/w (the line shift over the line width), per type: median, quartiles, count; all T1 triplets | duot_when.pdf |
| figures/hybrid_phase.pdf | the same gain against the phase of the hidden spectrum on the whole model series: before, inside, after the Fig. 3 window | duot_when.pdf |
| figures/hybrid_gap.pdf | median error against the gap, per type, T1: linear, GM, hybrid | duot_gap.pdf |
| figures/hybrid_observed.pdf | gain of the hybrid over GM against the gap, observed SNe (leave-one-out), per type | duot_when.pdf |
| figures/hybrid_example.pdf | the held-out SN Ia T1 triplet with the largest Delta/w (ties: the longer gap): truth, GM, hybrid; log(f / GM) below | duot_example.pdf |

It also writes results/numbers.json, the tables printed here.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402  (hybrid/run.py: tests, trough finder, Eq. 4, type-balanced means; puts snprep on the path)
import hybrid  # noqa: E402
from snprep.load import ModelDataset  # noqa: E402

RES, FIG = HERE / "results", HERE / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"     # as in Poster/make_duot_figures.py
STYLE = {
    "linear": dict(color="#8a8a8a", ls="--", marker="s", lw=1.6, label="Linear"),
    "geometric": dict(color="#1baf7a", ls=":", marker="^", lw=2.0, label="Geometric mean"),
    "hybrid": dict(color="#d6336c", ls="-", marker="P", lw=2.8, label="Hybrid"),
}
TYPE_STYLE = {"Ia": dict(color="#257de0", marker="o", dx=-0.12), "II": dict(color="#f47230", marker="s", dx=0.12)}
REGIMES = ["before the window", "inside the window", "after the window"]
REGIME_TICKS = ["before the window\nIa < −5 d, II < −120 d", "inside the window\nIa −5 to 30 d, II −120 to 0 d",
                "after the window\nIa > 30 d, II > 0 d"]
METHODS = ["linear", "geometric", "hybrid"]
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def density(mass):
    return mass / 5.0 / 1e-12   # per 5 A bin -> per A, in 1e-12 units (arbitrary, same for all curves)


def load():
    tests = pd.read_csv(RES / "tests.csv.gz")
    scores = pd.read_csv(RES / "scores.csv.gz").merge(tests, on="test")
    observed = pd.read_csv(RES / "observed.csv.gz").rename(columns={"sn": "model"})
    return tests, scores, observed, json.loads((RES / "settings.json").read_text())


def wide(part):
    meta = part.drop_duplicates("test").set_index("test")
    cols = [c for c in ["model", "type", "heldout", "ratio", "gap", "t", "phase"] if c in meta]
    return part.pivot_table(index="test", columns="method", values="eps").join(meta[cols]).reset_index()


def regime(t, kind):
    lo, hi = run.PHASES[kind]
    return REGIMES[0] if t < lo else REGIMES[2] if t > hi else REGIMES[1]


def table(part):
    """Type-balanced mean Eq. 4 (%) per method, test counts, and the share of tests where the hybrid beats GM."""
    w = wide(part)
    return {"n": {k: int(v) for k, v in w.groupby("type").size().items()},
            "eps": (100 * run.summarize(part)).round(2).to_dict(orient="index"),
            "hybrid_beats_geometric": round(float((w.hybrid < w.geometric).mean()), 3)}


def numbers(scores, observed, settings):
    res = {"settings": settings, "sets": {}}
    sets = {"T1": scores[scores.in_T1], "T2": scores[scores.n_T2 > 0], "whole series": scores[scores.in_whole]}
    for name, part in sets.items():
        res["sets"][name] = {split: table(sub) for split, sub in
                             (("heldout", part[part.heldout]), ("dev", part[~part.heldout]), ("all", part))}
        for split, entry in res["sets"][name].items():
            print(f"\n== {name}, {split}, tests {entry['n']}, Eq. 4 %, type-balanced; hybrid beats GM on "
                  f"{100 * entry['hybrid_beats_geometric']:.0f}%")
            print(pd.DataFrame(entry["eps"]).T.to_string())
        w = wide(part)
        w["gain"] = 100 * (w.geometric - w.hybrid)
        pm = w.groupby(["type", "model"]).gain.agg(["size", "mean", "median", lambda v: (v > 0).mean()])
        pm.columns = ["n", "mean_gain", "median_gain", "win"]
        res["sets"][name]["per_model"] = {f"{t} {m}": {k: round(float(v), 3) for k, v in r.items()}
                                          for (t, m), r in pm.iterrows()}
        print(f"{name}: models where the hybrid beats GM on average: {int((pm.mean_gain > 0).sum())} of {len(pm)}")
    sub = scores[scores.in_T1 & (scores.ratio > 0.5)]
    res["T1 Delta/w > 0.5"] = {split: table(part) for split, part in
                               (("heldout", sub[sub.heldout]), ("dev", sub[~sub.heldout]), ("all", sub))}
    res["T1 Delta/w > 0.5"]["eps_line_all"] = (100 * run.summarize(sub, value="eps_line")).round(2).to_dict(
        orient="index")
    off = sub[sub.lam_t.notna()].assign(off=lambda d: (d.lam_pred - d.lam_t).abs())
    res["T1 Delta/w > 0.5"]["trough_offset_median_A"] = off.groupby(["type", "method"]).off.median().unstack(0).to_dict()
    w = wide(observed)
    w["gain"] = 100 * (w.geometric - w.hybrid)
    per_sn = w.groupby(["type", "model"]).gain.mean()
    res["observed"] = {
        "tests": int(len(w)), "SNe": int(w.model.nunique()),
        "left_out_nonpositive_endpoints": settings["observed_skipped_nonpositive_endpoints"],
        "eps_type_balanced": (100 * run.summarize(observed)).round(2).to_dict(orient="index"),
        "eps_median": (100 * w.groupby("type")[METHODS].median()).round(2).to_dict(orient="index"),
        "hybrid_beats_geometric": {k: round(float(v), 3)
                                   for k, v in w.groupby("type").gain.apply(lambda v: (v > 0).mean()).items()},
        "SNe_with_positive_mean_gain": {k: f"{int((v > 0).sum())}/{len(v)}" for k, v in per_sn.groupby(level=0)}}
    print("\n== observed SNe:", {k: v for k, v in res["observed"].items() if k != "eps_type_balanced"})
    print(pd.DataFrame(res["observed"]["eps_type_balanced"]).T.to_string())
    return res


def gain_table(w, key):
    g = w.groupby(["type", key], observed=True).gain
    return pd.DataFrame({"n": g.size(), "median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75),
                         "mean": g.mean(), "win": g.apply(lambda v: (v > 0).mean())})


def when_plot(tab, cats, ticks, xlabel, fname, legend=dict(loc="upper center")):
    """The layout of duot_when.pdf: per-type median and quartiles of the gain in each category, with counts."""
    fig, ax = plt.subplots(figsize=(8.5, 3.7), constrained_layout=True)
    for kind in ("Ia", "II"):
        st = TYPE_STYLE[kind]
        t = tab.loc[kind]
        pos = np.array([cats.index(c) for c in t.index]) + st["dx"]
        ax.errorbar(pos, t["median"], yerr=[t["median"] - t.q25, t.q75 - t["median"]], color=st["color"],
                    marker=st["marker"], ms=9, lw=2.2, capsize=4, label=f"SN {kind}")
        for p, (_, row) in zip(pos, t.iterrows()):
            ax.annotate(f"{int(row.n)}", (p, row.q75), textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=9, color=MUTED)
    ax.axhline(0, color=INK, lw=1)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, -0.12 * (hi - lo)), hi)          # room below zero for the "worse" label
    ax.set_xticks(range(len(cats)), ticks)
    ax.set(xlabel=xlabel, ylabel="error of GM − error of hybrid (points)")
    ax.text(0.01, 0.97, "hybrid better ↑", transform=ax.transAxes, va="top", color=MUTED)
    ax.text(0.01, 0.03, "hybrid worse ↓", transform=ax.transAxes, va="bottom", color=MUTED)
    ax.legend(**legend)
    fig.savefig(FIG / fname)
    plt.close(fig)


def interval_ticks(cats):
    return [f"above {iv.left:g}" if np.isinf(iv.right) else f"{iv.left:g} to {iv.right:g}" for iv in cats]


def fig_when(scores):
    w = wide(scores[scores.in_T1 & scores.ratio.notna()])
    w["gain"] = 100 * (w.geometric - w.hybrid)
    w["rbin"] = pd.cut(w.ratio, [0, 0.1, 0.25, 0.5, 0.75, 1.0, np.inf])
    tab = gain_table(w, "rbin")
    print("\n== gain of the hybrid over GM (points) by Delta/w, T1\n", tab.round(3).to_string())
    cats = list(w.rbin.cat.categories)
    when_plot(tab, cats, interval_ticks(cats), "line shift / line width  Δ/w  (Si II for Ia, Hα for II)",
              "hybrid_when.pdf", legend=dict(loc="upper left", bbox_to_anchor=(0.0, 0.9)))
    return tab


def fig_phase(scores):
    w = wide(scores[scores.in_whole])
    w["gain"] = 100 * (w.geometric - w.hybrid)
    w["regime"] = [regime(t, k) for t, k in zip(w.t, w.type)]
    tab = gain_table(w, "regime")
    print("\n== gain of the hybrid over GM (points) by phase of the hidden spectrum, whole model series\n",
          tab.round(3).to_string())
    when_plot(tab, REGIMES, REGIME_TICKS, "phase of the hidden spectrum (whole model series)", "hybrid_phase.pdf",
              legend=dict(loc="lower center"))
    return tab


def fig_observed(observed):
    w = wide(observed)
    w["gain"] = 100 * (w.geometric - w.hybrid)
    w["gbin"] = pd.cut(w.gap, [0, 5, 10, 20, 40])
    tab = gain_table(w, "gbin")
    print("\n== gain of the hybrid over GM (points) by gap, observed SNe\n", tab.round(3).to_string())
    cats = list(w.gbin.cat.categories)
    when_plot(tab, cats, interval_ticks(cats), "gap between the two observed spectra (d)", "hybrid_observed.pdf")
    return tab


def fig_gap(scores):
    """The layout of duot_gap.pdf: median error against the gap, per type, all T1 triplets."""
    w = wide(scores[scores.in_T1])
    w["gap_bin"] = pd.cut(w.gap, [0, 10, 20, 30, 45])
    med = w.groupby(["type", "gap_bin"], observed=True)[METHODS].median()
    print("\n== median Eq. 4 (%) by gap, T1\n", (100 * med).round(2).to_string())
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.6), constrained_layout=True)
    for ax, kind in zip(axes, ("II", "Ia")):
        m = med.loc[kind]
        x = [f"{iv.left}–{iv.right}" for iv in m.index]
        for k in METHODS:
            st = STYLE[k]
            ax.plot(x, 100 * m[k], color=st["color"], ls=st["ls"], marker=st["marker"], ms=8, lw=st["lw"],
                    label=st["label"])
        ax.set(title=f"SN {kind}", xlabel="gap between the two spectra (d)", ylabel=r"median error $\epsilon$ (%)",
               yscale="log")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain)
    axes[0].legend()
    fig.savefig(FIG / "hybrid_gap.pdf")
    plt.close(fig)
    return med


def fig_example(tests, data, setting):
    """The held-out SN Ia T1 triplet with the largest Delta/w: truth, GM and hybrid; log(f / GM) below."""
    row = tests[tests.in_T1 & tests.heldout & (tests.type == "Ia")].sort_values(["ratio", "gap"],
                                                                               ascending=False).iloc[0]
    d = ModelDataset(str(data)).ot_measures(row.model, window=run.WINDOW)
    f = d["mass"][np.argsort(d["t"])]
    wave, fa, ft, fb = d["wave"], f[int(row.a)], f[int(row.i)], f[int(row.b)]
    alpha, F = float(row.alpha), ft.sum()
    g = fa ** (1 - alpha) * fb ** alpha
    est = {"geometric": g * (F / g.sum())}
    est["hybrid"], shift = hybrid.predict(wave, fa, fb, alpha, F, setting)
    eps = {k: 100 * run.eps(ft, v) for k, v in est.items()}
    lam = {k: run.trough(wave, v, "Ia")[0] for k, v in [("a", fa), ("t", ft), ("b", fb)] + list(est.items())}
    ex = dict(model=row.model, phases=(row.t_a, row.t, row.t_b), ratio=float(row.ratio), setting=setting,
              eps={k: round(v, 2) for k, v in eps.items()}, trough_A=lam,
              trough_shift_kms=round(float(hybrid.C_KMS * np.log(lam["b"] / lam["a"]))),
              fitted_shift_at_line_kms=round(float(np.interp(0.5 * (lam["a"] + lam["b"]), wave, shift))))
    print("\nexample:", ex)
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.6), constrained_layout=True, sharex=True,
                             gridspec_kw=dict(height_ratios=[1.25, 1]))
    ax = axes[0]
    ax.plot(wave, density(ft), color=INK, lw=2.6, label="truth")
    for k in ("geometric", "hybrid"):
        st = STYLE[k]
        ax.plot(wave, density(est[k]), color=st["color"], ls=st["ls"], lw=st["lw"],
                label=f"{st['label']}  ε = {eps[k]:.1f}%")
    ax.set(ylabel="flux density (arb.)",
           title=f"SN Ia {row.model}: hidden {row.t:+.1f} d, from {row.t_a:+.1f} d and {row.t_b:+.1f} d")
    ax.legend(loc="upper right")
    ax = axes[1]
    ax.plot(wave, np.log(ft / est["geometric"]), color=INK, lw=1.0, alpha=0.55, label="truth")
    ax.plot(wave, np.log(est["hybrid"] / est["geometric"]), color=STYLE["hybrid"]["color"], lw=2.8,
            label="hybrid: lines moved, continuum kept")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(xlabel="wavelength (Å)", ylabel="log(f / geometric mean)", xlim=(3000, 10000),
           title=f"where the hybrid departs from GM (Si II trough: truth {lam['t']:.0f} Å, GM "
                 f"{lam['geometric']:.0f} Å, hybrid {lam['hybrid']:.0f} Å)")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "hybrid_example.pdf")
    plt.close(fig)
    return ex


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(run.ROOT / "data" / "processed" / "model_spectra_ot.h5"))
    args = p.parse_args()
    warnings.filterwarnings("ignore")
    FIG.mkdir(exist_ok=True)
    tests, scores, observed, settings = load()
    res = numbers(scores, observed, settings)
    res["when_Delta_w_T1"] = fig_when(scores).reset_index().astype({"rbin": str}).to_dict(orient="records")
    res["when_phase_whole_series"] = fig_phase(scores).reset_index().to_dict(orient="records")
    res["when_gap_observed"] = fig_observed(observed).reset_index().astype({"gbin": str}).to_dict(orient="records")
    fig_gap(scores)
    res["example"] = fig_example(tests, args.data, settings["chosen"])
    (RES / "numbers.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", RES / "numbers.json")


if __name__ == "__main__":
    main()
