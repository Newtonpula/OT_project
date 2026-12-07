"""Summarize a least-action run against the trajectory-benchmark baselines of wlf/run1.

    python lam/summarize.py RUN_DIR [--baselines /scratch/.../wlf/run1]

For every family lam_<ref>_c<c> (and families given as prefixes), the weight is selected on the development
models only, by the type-balanced mean hidden-brightness error (same weighting as wlf/summarize.py: mean over tests
within a model, over models within a type, then the two types equally). Held-out models are scored once with the
selected weight. Writes RUN_DIR/selection.csv, RUN_DIR/table_heldout.csv, RUN_DIR/table_dev.csv and gap tables.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wlf"))
from summarize import GAP_BINS, weighted  # noqa: E402

BASE = ["linear", "geometric", "paper_ot", "wfr_geodesic", "wlf_uot_b0.0001"]
RENAME = {"wlf_uot_b0.0001": "wlf_uot", "paper_ot": "2024_OT"}
KEYS = ["model", "delta", "offset", "ph2"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--extra", nargs="*", default=[], help="more run dirs to merge (e.g. a split-mode run)")
    p.add_argument("--baselines", default="/scratch/ql2221/Claude/OT_project/wlf/run1")
    args = p.parse_args()
    run = Path(args.run)
    files = [f for r in [run, *map(Path, args.extra)] for f in sorted(r.glob("*.csv"))
             if not f.name.startswith(("table", "select"))]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    base = pd.concat([pd.read_csv(f) for f in sorted(Path(args.baselines).glob("*_d*.csv"))], ignore_index=True)
    base = base[base.method.isin(BASE)]
    n_lam = df.groupby("method").size().iloc[0]
    n_base = base.groupby("method").size()
    assert (n_base == n_lam).all(), (n_lam, n_base)
    df = pd.concat([df, base], ignore_index=True).replace({"method": RENAME})

    df["heldout"] = df.heldout.astype(str) == "True"
    dev, held = df[~df.heldout], df[df.heldout]
    families = {}
    for m in df.method.unique():
        hit = re.match(r"^(lam_[a-z]+)_c[0-9.e+-]+(_F[0-9.e+-]+)?$", m)
        if hit:
            families.setdefault(hit.group(1), []).append(m)
    sel_rows, chosen = [], {}
    for fam, members in sorted(families.items()):
        dev_scores = weighted(dev[dev.method.isin(members)], "hidden")
        best = dev_scores["all"].idxmin()
        chosen[best] = fam
        for m in members:
            sel_rows.append(dict(family=fam, method=m, dev_hidden_all=dev_scores.loc[m, "all"],
                                 dev_Ia=dev_scores.loc[m, "Ia"], dev_II=dev_scores.loc[m, "II"], selected=m == best))
    pd.DataFrame(sel_rows).to_csv(run / "selection.csv", index=False)
    keep = ["linear", "geometric", "2024_OT", "wfr_geodesic", "wlf_uot", "lam_c0"]
    keep += [m for m in df.method.unique() if m.endswith("_inf")] + list(chosen)
    for name, part in (("heldout", held), ("dev", dev)):
        part = part[part.method.isin(keep)]
        t = pd.concat({c: weighted(part, c) for c in ("hidden", "exact")}, axis=1).sort_values(("hidden", "all"))
        t.to_csv(run / f"table_{name}.csv")
        n = int(part.groupby("method").size().iloc[0])
        print(f"\n== {name} ({n} tests per method; Eq. 4, 3000-10000 A, type-balanced mean, %)")
        print((100 * t).round(2).to_string())
        g = part.assign(gap_bin=pd.cut(part.gap, GAP_BINS))
        g = g.groupby(["type", "gap_bin", "method"], observed=True).hidden.median().unstack("method")
        g.to_csv(run / f"table_{name}_gap.csv")
    print("\nselected on dev:", {fam: m for m, fam in chosen.items()})


if __name__ == "__main__":
    main()
