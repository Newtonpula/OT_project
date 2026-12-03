"""Numbers for the duot poster (brightness of the hidden spectrum GIVEN), from the E1 and E2 score files.

    /scratch/ql2221/envs/ot_wlf/bin/python Poster/duot_numbers.py [E1_CSV] [E2_CSV]

E1 (duot/e1_growth.py): the paper's Fig. 3 triplets, all 22 models, no transport. Methods: linear, sqrt, geometric,
paper_ot (= "OT", Ramirez et al. 2024) on the normalized spectra, rescaled to the given brightness F; log_constrained
(ours: magnitude-geometry least action with sum_j rho_alpha = F imposed at the hidden time). Scores = Eq. 4 over
3000-10000 A, type-balanced (mean per model -> per type -> types equally), on the triplets where ours is feasible
(every method scored on the same triplets).
E2 (duot/e2_sweep.py): 160 random dev triplets, with transport (Doppler ground metric, length ell in km/s).
Writes Poster/figures/duot_numbers.json and prints everything.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "duot"))
from common import summarize  # noqa: E402

E1 = Path(sys.argv[1] if len(sys.argv) > 1 else "/scratch/ql2221/Claude/OT_project/duot/e1/scores.csv")
E2 = Path(sys.argv[2] if len(sys.argv) > 2 else "/scratch/ql2221/Claude/OT_project/duot/e2/dev160_doppler.csv")
OUT = Path(__file__).resolve().parent / "figures" / "duot_numbers.json"
OURS = "log_constrained"


def load_e1():
    d = pd.read_csv(E1)
    d["test"] = (d.method == "linear").cumsum()          # rows per test: linear, geometric, sqrt, paper_ot, [ours]
    feasible = set(d.loc[d.method == OURS, "test"])
    return d, feasible


def main():
    d, feasible = load_e1()
    res = {"tests": int(d.test.nunique()), "feasible": len(feasible)}
    infeasible = d[(~d.test.isin(feasible)) & (d.method == "linear")]
    res["infeasible"] = infeasible.groupby(["heldout", "type"]).size().rename(lambda x: str(x)).to_dict()
    res["infeasible"] = {f"{'held' if h else 'dev'}_{t}": int(n)
                         for (h, t), n in infeasible.groupby(["heldout", "type"]).size().items()}
    c = d[d.test.isin(feasible)]
    for name, part in (("heldout", c[c.heldout]), ("dev", c[~c.heldout]), ("all", c)):
        tab = (100 * summarize(part)).round(2)
        n = part[part.method == "linear"].groupby("type").size()
        res[name] = {"n": {k: int(v) for k, v in n.items()}, "models": int(part.model.nunique()),
                     "table": tab.to_dict(orient="index")}
        w = part.pivot_table(index="test", columns="method", values="eps")
        res[name]["wins_vs_geometric"] = float((w[OURS] < w.geometric).mean())
        res[name]["wins_vs_ot"] = float((w[OURS] < w.paper_ot).mean())
        print(f"\n== {name}: {part.test.nunique()} triplets {res[name]['n']}, Eq. 4 %, type-balanced")
        print(tab.to_string())
        print(f"ours beats geometric on {100 * res[name]['wins_vs_geometric']:.0f}%, "
              f"\"OT\" on {100 * res[name]['wins_vs_ot']:.0f}% of triplets")
    # wins by type and gap (all 22 models)
    w = c.pivot_table(index=["test", "type", "gap"], columns="method", values="eps").reset_index()
    w["gap_bin"] = pd.cut(w.gap, [0, 10, 20, 30, 45])
    wins = (w[OURS] < w.paper_ot).groupby([w.type, w.gap_bin], observed=True).mean()
    print("\nfraction of triplets where ours beats \"OT\", by type and gap:\n", (100 * wins).round(0).unstack())
    res["wins_vs_ot_by_gap"] = {f"{t} {iv}": round(float(v), 3) for (t, iv), v in wins.items()}

    if E2.exists():
        e = pd.read_csv(E2)
        print("\n== E2 columns:", list(e.columns))
        res["e2_file"] = str(E2)
    print(f"\n{res['tests']} triplets, ours feasible on {res['feasible']}; infeasible {res['infeasible']}")
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
