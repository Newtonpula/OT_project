"""Figures for the duot poster (brightness of the hidden spectrum GIVEN), vector PDFs in Poster/figures/.

    /scratch/ql2221/envs/ot_wlf/bin/python Poster/make_duot_figures.py [--rmin 0.1]

duot_rule.pdf     toy: how the given brightness is distributed (rescaling vs ours).
duot_when.pdf     gain over "OT" vs r = log(F / brightness of the geometric mean), per type (median, IQR, counts).
duot_example.pdf  one SN Ia triplet: truth, "OT" (rescaled), ours; and where each method puts the brightness change
                  relative to the unconstrained geometric mean. Chosen by rule, not by eye: among SN Ia triplets with
                  r > --rmin (brightness well above the geometric mean's), the one with the median gain over "OT".
duot_gap.pdf      median error vs gap, per type, all 22 models (not on the poster).
Scores come from duot/e1_growth.py (/scratch/ql2221/Claude/OT_project/duot/e1/scores.csv).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "duot"))
from common import baselines, eps, models, tests  # noqa: E402
from e1_growth import log_constrained  # noqa: E402

E1 = Path("/scratch/ql2221/Claude/OT_project/duot/e1/scores.csv")
OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
# colour + line style + marker per method (identity never by colour alone)
STYLE = {
    "linear": dict(color="#8a8a8a", ls="--", marker="s", lw=1.6, label="Linear"),
    "paper_ot": dict(color="#257de0", ls="-", marker="o", lw=1.6, label='"OT" (2024)'),
    "geometric": dict(color="#1baf7a", ls=":", marker="^", lw=2.0, label="Geometric mean"),
    "log_constrained": dict(color="#6a4ce2", ls="-", marker="D", lw=2.8, label="Ours"),
}
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def scores():
    """One row per triplet (same order as duot/e1_growth.py), with r = log(F / brightness of the geometric mean)
    and the triplet indices; only triplets where ours is feasible."""
    d = pd.read_csv(E1)
    d["test"] = (d.method == "linear").cumsum()
    w = d.pivot_table(index=["test", "model", "type", "heldout", "gap", "alpha"], columns="method",
                      values="eps").reset_index()
    rows = []
    for m in models().values():
        f = m["mass"]
        for a, i, b, al in tests(m):
            rows.append(dict(model=m["name"], a=a, i=i, b=b,
                             r=np.log(f[i].sum() / (f[a] ** (1 - al) * f[b] ** al).sum())))
    r = pd.DataFrame(rows)
    assert len(r) == len(w) and (r.model.values == w.model.values).all()
    w[["a", "i", "b", "r"]] = r[["a", "i", "b", "r"]].values
    w[["a", "i", "b"]] = w[["a", "i", "b"]].astype(int)
    return w.dropna(subset=["log_constrained"]).reset_index(drop=True)


def density(mass):
    return mass / 5.0 / 1e-12   # per 5 A bin -> per A, in 1e-12 units (arbitrary, same for all curves)


def fig_example(w, rmin):
    """SN Ia triplet with r > rmin (true brightness well above the geometric mean's): the one whose gain over "OT"
    is the median gain of that group."""
    s = w[(w.type == "Ia") & (w.r > rmin)].copy()
    s["gain"] = s.paper_ot - s.log_constrained
    row = s.iloc[int(np.argmin(abs(s.gain - s.gain.median())))]
    m = models()[row.model]
    a, i, b, alpha = int(row.a), int(row.i), int(row.b), float(row.alpha)
    f, wave = m["mass"], m["wave"]
    F = f[i].sum()
    est = baselines(wave, f[a], f[b], alpha, F)
    ours = log_constrained(f[a], f[b], alpha, F)
    geo_raw = f[a] ** (1 - alpha) * f[b] ** alpha          # unconstrained least-action node (no rescaling)
    ta, ti, tb = m["t"][a], m["t"][i], m["t"][b]
    info = dict(model=row.model, heldout=bool(row.heldout), phases=(ta, ti, tb), alpha=alpha,
                group=f"Ia, r > {rmin}", n=len(s), median_gain=100 * s.gain.median(), F_over_geo=F / geo_raw.sum(),
                eps={k: 100 * eps(f[i], v) for k, v in {**est, "log_constrained": ours}.items()})
    print("example:", info)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.6), constrained_layout=True, sharex=True,
                             gridspec_kw=dict(height_ratios=[1.25, 1]))
    ax = axes[0]
    ax.plot(wave, density(f[i]), color=INK, lw=2.6, label="truth")
    for k in ("paper_ot", "log_constrained"):
        v = ours if k == "log_constrained" else est[k]
        st = STYLE[k]
        ax.plot(wave, density(v), color=st["color"], ls=st["ls"], lw=st["lw"],
                label=f"{st['label']}  ε = {info['eps'][k]:.1f}%")
    ax.set(ylabel="flux density (arb.)",
           title=f"SN Ia {row.model}: hidden {ti:+.1f} d, from {ta:+.1f} d and {tb:+.1f} d")
    ax.legend(loc="upper right")
    ax = axes[1]
    truth_shift = np.log(f[i] / geo_raw)
    ax.plot(wave, truth_shift, color=INK, lw=1.0, alpha=0.55, label="truth")
    ax.plot(wave, np.log(est["paper_ot"] / geo_raw), color=STYLE["paper_ot"]["color"], lw=2.0,
            label='"OT": rescale, same in every bin')
    ax.plot(wave, np.log(ours / geo_raw), color=STYLE["log_constrained"]["color"], lw=2.8,
            label="ours: ∝ flux of the bin")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(xlabel="wavelength (Å)", ylabel="log(f / geometric mean)", xlim=(3000, 10000),
           title=f"where the extra {100 * (info['F_over_geo'] - 1):.0f}% of brightness goes")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "duot_example.pdf")
    plt.close(fig)
    return info


def fig_rule():
    """Toy: a bright line on a faint continuum. The given brightness is 30% above the geometric mean's."""
    x = np.linspace(0, 1, 400)
    geo = 0.25 + 0.15 * x + 1.2 * np.exp(-0.5 * ((x - 0.35) / 0.04) ** 2) + 0.5 * np.exp(-0.5 * ((x - 0.7) / 0.05) ** 2)
    F = 1.3 * geo.sum()
    resc = geo * F / geo.sum()
    from scipy.optimize import brentq
    from scipy.special import lambertw
    z = np.log(geo)
    lam = brentq(lambda l: np.exp(z - lambertw(-l * np.exp(z)).real).sum() - F, 0, 1 / (np.e * geo.max()) * (1 - 1e-12))
    ours = np.exp(z - lambertw(-lam * np.exp(z)).real)
    fig, ax = plt.subplots(figsize=(8.5, 2.5), constrained_layout=True)
    ax.plot(x, geo, color=MUTED, lw=2.2, ls=":", label="geometric mean (no constraint)")
    ax.plot(x, resc, color=STYLE["paper_ot"]["color"], lw=2.0, label="rescaled: every bin ×1.3")
    ax.plot(x, ours, color=STYLE["log_constrained"]["color"], lw=2.8, label="ours: bright bins grow most")
    ax.set(xlabel="wavelength", ylabel="flux", xticks=[], yticks=[], ylim=(0, None))
    ax.grid(False)
    ax.legend(loc="upper right")
    fig.savefig(OUT / "duot_rule.pdf")
    plt.close(fig)


def fig_when(w, edges=(-0.1, -0.03, 0, 0.03, 0.1, 0.3)):
    """Gain over "OT" vs r = log(true brightness / brightness of the geometric mean), all 22 models."""
    w = w.copy()
    w["gain"] = 100 * (w.paper_ot - w.log_constrained)
    w["rb"] = pd.cut(w.r, list(edges))
    g = w.groupby(["type", "rb"], observed=True).gain
    tab = pd.DataFrame({"n": g.size(), "median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75),
                        "win": g.apply(lambda v: (v > 0).mean())})
    print(tab.round(2))
    fig, ax = plt.subplots(figsize=(8.5, 3.7), constrained_layout=True)
    colors = {"Ia": "#257de0", "II": "#f47230"}
    for k, (kind, mk, dx) in enumerate((("Ia", "o", -0.12), ("II", "s", 0.12))):
        t = tab.loc[kind]
        pos = np.array([list(w.rb.cat.categories).index(iv) for iv in t.index]) + dx
        ax.errorbar(pos, t["median"], yerr=[t["median"] - t.q25, t.q75 - t["median"]], color=colors[kind],
                    marker=mk, ms=9, lw=2.2, capsize=4, label=f"SN {kind}")
        for p, (_, row) in zip(pos, t.iterrows()):
            ax.annotate(f"{int(row.n)}", (p, row.q75), textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=9, color=MUTED)
    ax.axhline(0, color=INK, lw=1)
    labels = [f"{iv.left:g} to {iv.right:g}" for iv in w.rb.cat.categories]
    ax.set_xticks(range(len(labels)), labels)
    ax.set(xlabel=r"$r=\log\,(F\,/\,$brightness of the geometric mean$)$",
           ylabel='error of "OT" − error of ours (points)')
    ax.text(0.01, 0.97, "ours better ↑", transform=ax.transAxes, va="top", color=MUTED)
    ax.text(0.01, 0.03, "ours worse ↓", transform=ax.transAxes, va="bottom", color=MUTED)
    ax.legend(loc="upper center")
    fig.savefig(OUT / "duot_when.pdf")
    plt.close(fig)
    return tab


def fig_gap(w):
    w = w.copy()
    w["gap_bin"] = pd.cut(w.gap, [0, 10, 20, 30, 45])
    methods = ["linear", "paper_ot", "geometric", "log_constrained"]
    med = w.groupby(["type", "gap_bin"], observed=True)[methods].median()
    n = w.groupby(["type", "gap_bin"], observed=True).size()
    print(100 * med.round(4)); print(n)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.6), constrained_layout=True)
    for ax, kind in zip(axes, ("II", "Ia")):
        m = med.loc[kind]
        x = [f"{iv.left}–{iv.right}" for iv in m.index]
        for k in methods:
            st = STYLE[k]
            ax.plot(x, 100 * m[k], color=st["color"], ls=st["ls"], marker=st["marker"], ms=8, lw=st["lw"],
                    label=st["label"])
        ax.set(title=f"SN {kind}", xlabel="gap between the two spectra (d)", ylabel=r"median error $\epsilon$ (%)",
               yscale="log")
    axes[0].legend()
    fig.savefig(OUT / "duot_gap.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rmin", type=float, default=0.1)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    w = scores()
    fig_rule()
    fig_when(w)
    fig_gap(w)
    fig_example(w, args.rmin)


if __name__ == "__main__":
    main()
