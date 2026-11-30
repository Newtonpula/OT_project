"""Summarize a trajectory-benchmark run: select beta on the development models, then tabulate.

    python wlf/summarize.py RUN_DIR

Scores are Eq. 4 over 3000-10000 A, averaged over test epochs within a model, over models within a type,
then equally over the two types. Writes RUN_DIR/summary.json, RUN_DIR/table_*.csv and RUN_DIR/gap.png.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GAP_BINS = [0, 10, 20, 30, 45]


def weighted(df, col):
    by_model = df.groupby(["type", "model", "method"])[col].mean()
    by_type = by_model.groupby(["type", "method"]).mean().unstack("type")
    by_type["all"] = by_type.mean(axis=1)
    return by_type


def main():
    run = Path(sys.argv[1])
    df = pd.concat([pd.read_csv(f) for f in sorted(run.glob("*.csv")) if not f.name.startswith("table")], ignore_index=True)
    dev, held = df[~df.heldout], df[df.heldout]
    flows = sorted(m for m in df.method.unique() if m.startswith("wlf_uot_b"))
    dev_scores = weighted(dev[dev.method.isin(flows)], "hidden")["all"]
    best = dev_scores.idxmin()
    keep = [m for m in df.method.unique() if not m.startswith("wlf_uot_b") or m == best]
    rename = {best: "wlf_uot"}
    out = {"selected": best, "dev_selection": dev_scores.to_dict(), "n_tests": {}}
    tables = {}
    for name, part in (("heldout", held), ("dev", dev), ("all", df)):
        part = part[part.method.isin(keep)].replace({"method": rename})
        out["n_tests"][name] = int(part.groupby("method").size().iloc[0])
        t = pd.concat({c: weighted(part, c) for c in ("hidden", "exact")}, axis=1)
        t = t.sort_values(("hidden", "all"))
        tables[name] = t
        t.to_csv(run / f"table_{name}.csv")
        out[name] = {f"{c}_{k}": t[(c, k)].round(5).to_dict() for c in ("hidden", "exact") for k in ("Ia", "II", "all")}
        part = part.assign(gap_bin=pd.cut(part.gap, GAP_BINS))
        g = part.groupby(["type", "gap_bin", "method"], observed=True).hidden.median().unstack("method")
        g.to_csv(run / f"table_{name}_gap.csv")
    print("selected", best, dev_scores.round(4).to_dict())
    for name, t in tables.items():
        print(f"\n== {name} (n tests per method: {out['n_tests'][name]})\n", (100 * t).round(2).to_string())
    all_ = df[df.method.isin(keep)].replace({"method": rename}).assign(gap_bin=pd.cut(df.gap, GAP_BINS))
    show = ["linear", "geometric", "paper_ot", "fisher_rao", "wfr_geodesic", "log_spline", "wlf_ot", "wlf_uot"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, kind in zip(axes, ("Ia", "II")):
        sub = all_[all_.type == kind]
        med = sub.groupby(["gap_bin", "method"], observed=True).hidden.median().unstack("method")
        x = [f"{iv.left}-{iv.right}" for iv in med.index]
        for m in show:
            if m in med:
                ax.plot(x, 100 * med[m], marker="o", label=m, lw=2.2 if m.startswith("wlf") else 1.2)
        ax.set(title=f"SN {kind}, all 22 models", xlabel="gap between training spectra (d)",
               ylabel="median ε, brightness hidden (%)")
    axes[0].legend(fontsize=8)
    fig.savefig(run / "gap.png", dpi=150)
    (run / "summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
