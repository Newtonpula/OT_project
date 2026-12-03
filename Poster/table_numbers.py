"""Numbers for the poster's results table.

    python Poster/table_numbers.py H5 [CONSTRAINED_RUN]

Two-spectrum test: the 258 Figure 3 held-out triplets (6 models, split seed 42, alpha in [0.45, 0.55],
gap <= 45 d). Adds linear and exact W2 (cheap, computed here) to the paper-OT / WFR / constrained-WFR
scores of the Slurm run (wfr/constrained_test.py). Trajectory test: wlf/outputs/trajectory_tables.txt.
Eq. 4 over 3000-10000 A; mean within model, then within type, then Ia and II equally.
Hidden: linear total (1-a)F_a + a F_b (WFR predicts flux itself). Exact: rescaled to the true total.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wfr"))
from pilot import ModelDataset  # noqa: E402  (puts otrep on sys.path)
from otrep.interpolate import interpolate  # noqa: E402
from otrep.metrics import eps  # noqa: E402
from constrained_test import summarize  # noqa: E402

h5 = Path(sys.argv[1])
run = Path(sys.argv[2] if len(sys.argv) > 2 else "/scratch/ql2221/Claude/OT_project/wfr_constrained/run1")
with (run / "scores.csv").open() as f:
    rows = list(csv.DictReader(f))
reader = ModelDataset(h5)
for model in sorted({r["model"] for r in rows}):
    d = reader.ot_measures(model, window=(3000, 10000))
    w = d["wave"]
    edges = np.r_[w - 2.5, w[-1] + 2.5]
    ph = {float(t): i for i, t in enumerate(d["t"])}
    for r in (r for r in rows if r["model"] == model):
        a, t, b = (d["mass"][ph[float(r[k])]] for k in ("ph1", "ph2", "ph3"))
        al = float(r["alpha"])
        lin = (1 - al) * a + al * b
        w2 = interpolate(a / a.sum(), b / b.sum(), al, solver="exact", edges=edges)[0][0]
        r["linear_hidden"], r["linear_exact"] = eps(t, lin), eps(t, lin * t.sum() / lin.sum())
        r["w2_hidden"], r["w2_exact"] = eps(t, w2 * lin.sum()), eps(t, w2 * t.sum())
cols = ["linear_hidden", "linear_exact", "w2_hidden", "w2_exact", "paper_hidden", "paper_exact",
        "wfr_hidden", "wfr_node_exact", "wfr_constrained"]
for r in rows:
    for c in cols:
        r[c] = float(r[c])
overall, by_type, _ = summarize(rows, cols)
out = {c: {"Ia": 100 * by_type["Ia"][c], "II": 100 * by_type["II"][c], "all": 100 * overall[c]} for c in cols}
for c in cols:
    print(f"{c:16s} " + "  ".join(f"{k} {v:6.2f}" for k, v in out[c].items()))
(Path(__file__).parent / "figures" / "table_258.json").write_text(json.dumps(out, indent=1) + "\n")
