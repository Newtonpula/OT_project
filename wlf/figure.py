"""Writeup table and figure for the trajectory benchmark: linear, "OT" (2024 paper), our path with c=0 (WFR geodesic) and WLF only.

    python wlf/figure.py RUN_DIR [OUT_DIR]

WLF uses the beta that summarize.py selected on the development models (RUN_DIR/summary.json).
Scores are Eq. 4 over 3000-10000 A; mean within model, then within type, then the two types equally.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GAP_BINS = [0, 10, 20, 30, 45]


def type_means(df, col):
    t = df.groupby(["type", "model", "method"])[col].mean().groupby(["type", "method"]).mean().unstack("type")
    t["all"] = t.mean(axis=1)
    return t


def main():
    run = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    best = json.loads((run / "summary.json").read_text())["selected"]
    names = {"linear": "linear", "paper_ot": "\"OT\"", "wfr_geodesic": "path, c=0", best: "WLF"}
    df = pd.concat([pd.read_csv(f) for f in sorted(run.glob("*_d*.csv")) if not f.name.startswith("table")],
                   ignore_index=True)
    df = df[df.method.isin(names)].replace({"method": names})
    df["gap_bin"] = pd.cut(df.gap, GAP_BINS)
    order = list(names.values())
    lines = [f"WLF = {best}; Eq. 4 over 3000-10000 A, %"]
    for label, part in (("heldout", df[df.heldout]), ("all 22", df), ("all 22, gap <= 30 d", df[df.gap <= 30])):
        t = pd.concat({c: type_means(part, c) for c in ("hidden", "exact")}, axis=1).loc[order]
        lines += [f"\n== {label}: {part.groupby('method').size().iloc[0]} tests per method", (100 * t).round(2).to_string()]
    med = df.groupby(["type", "gap_bin", "method"], observed=True).hidden.median().unstack("method")[order]
    n = df[df.method == "linear"].groupby(["type", "gap_bin"], observed=True).size().rename("n")
    lines += ["\n== median hidden eps by gap, all 22", (100 * med).round(2).join(n).to_string()]
    (out / "trajectory_tables.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    style = {"linear": "C0", "\"OT\"": "C2", "path, c=0": "C4", "WLF": "C3"}
    for ax, kind in zip(axes, ("Ia", "II")):
        m = med.loc[kind]
        x = [f"{iv.left}-{iv.right}" for iv in m.index]
        for meth in order:
            ax.plot(x, 100 * m[meth], marker="o", color=style[meth], label=meth, lw=2.4 if meth == "WLF" else 1.4)
        ax.set(title=f"SN {kind} (all 22 models)", xlabel="gap between training spectra (d)",
               ylabel=r"median $\epsilon$, brightness hidden (%)")
    axes[0].legend(fontsize=8)
    fig.savefig(out / "trajectory_gap.png", dpi=150)


if __name__ == "__main__":
    main()
