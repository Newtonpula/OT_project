"""Numbers for the hybrid poster (brightness of the hidden spectrum GIVEN): the 2024 "OT" on the hybrid's test triplets.

    python Poster/hybrid_numbers.py [--data data/processed/model_spectra_ot.h5]

hybrid/run.py scores linear, the geometric mean (GM) and the hybrid on every model triplet (hybrid/results/tests.csv.gz,
scores.csv.gz), but not the paper's "OT" (Ramirez et al. 2024). This script computes "OT" on the paper's Fig. 3
triplets (T1, 1102 triplets, all 22 models) with otrep: solver 'paper' (10 Sinkhorn iterations, reg 5e-7) on the
unit-sum shapes, rescaled to the true brightness F. It checks the held-out scores against the archived ones
(wfr/results/brightness-test/scores.csv, column paper_exact, computed on Qi's copy of the data) and tabulates the four
methods. Scores: Eq. 4 over 3000-10000 A, type-balanced (mean per model -> per type -> types equally), every method on
the same triplets.

Writes Poster/figures/hybrid_numbers.json and prints everything. The other numbers on the poster (Delta/w bins,
observed SNe, the example) are in hybrid/results/numbers.json, written by hybrid/make_figures.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replicate_paper_results"))
from otrep import paths  # noqa: E402,F401  (puts the project's snprep reader on the path)
from otrep.barycenter import cost_matrix  # noqa: E402
from otrep.interpolate import interpolate  # noqa: E402
from otrep.metrics import eps  # noqa: E402
from snprep.load import ModelDataset  # noqa: E402

RES = ROOT / "hybrid" / "results"
ARCHIVE = ROOT / "wfr" / "results" / "brightness-test" / "scores.csv"
OUT = Path(__file__).resolve().parent / "figures" / "hybrid_numbers.json"
WINDOW = (3000, 10000)                          # as in hybrid/run.py (wlf/common.py)
METHODS = ["linear", "paper_ot", "geometric", "hybrid"]


def paper_ot(t1, data):
    """Eq. 4 of "OT", rescaled to the true F, on every T1 triplet. The indices a, i, b of tests.csv.gz point into the
    time-sorted series, as in hybrid/run.py."""
    reader = ModelDataset(str(data))
    rows = []
    for name, g in t1.groupby("model"):
        d = reader.ot_measures(name, window=WINDOW)
        order = np.argsort(d["t"])
        t, f = d["t"][order], d["mass"][order]
        a, i, b = g.a.to_numpy(), g.i.to_numpy(), g.b.to_numpy()
        alpha = (t[i] - t[a]) / (t[b] - t[a])
        assert np.allclose(alpha, g.alpha, atol=1e-4), name      # tests.csv.gz rounds alpha to 4 decimals
        left, right, truth = f[a], f[b], f[i]
        shape, _ = interpolate(left / left.sum(1, keepdims=True), right / right.sum(1, keepdims=True), alpha,
                               M=cost_matrix(d["wave"]), solver="paper", backend="numpy")
        pred = shape / shape.sum(1, keepdims=True) * truth.sum(1, keepdims=True)
        rows += [dict(test=test, paper_ot=eps(truth[k], pred[k])) for k, test in enumerate(g.test)]
    return pd.DataFrame(rows)


def check_archive(held):
    """Largest difference between our held-out "OT" scores and the archived ones; the triplets must match one to one."""
    arch = pd.read_csv(ARCHIVE)
    m = held.merge(arch[["model", "ph1", "ph2", "ph3", "paper_exact"]], on="model")
    m = m[((m.t_a - m.ph1).abs() < 0.01) & ((m.t - m.ph2).abs() < 0.01) & ((m.t_b - m.ph3).abs() < 0.01)]
    assert len(m) == len(held) == len(arch) and m.test.is_unique, (len(m), len(held), len(arch))
    diff = float((m.paper_ot - m.paper_exact).abs().max())
    assert diff < 1e-4, f"held-out \"OT\" differs from the archive by {diff}"
    return diff


def summarize(df, value):
    """Type-balanced mean Eq. 4 (%): over the triplets of a model, the models of a type, then the two types equally."""
    s = df.groupby(["type", "model"])[value].mean().groupby("type").mean()
    return {"II": round(100 * s["II"], 2), "Ia": round(100 * s["Ia"], 2), "all": round(50 * (s["II"] + s["Ia"]), 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "model_spectra_ot.h5"))
    args = p.parse_args()
    tests = pd.read_csv(RES / "tests.csv.gz")
    scores = pd.read_csv(RES / "scores.csv.gz")
    t1 = tests[tests.in_T1]
    wide = scores[scores.test.isin(t1.test)].pivot_table(index="test", columns="method", values="eps").reset_index()
    w = t1.merge(wide, on="test").merge(paper_ot(t1, args.data), on="test")
    assert len(w) == len(t1), (len(w), len(t1))
    res = {"tests": len(w), "archive": str(ARCHIVE.relative_to(ROOT)),
           "archive_max_abs_diff": check_archive(w[w.heldout])}
    for name, part in (("heldout", w[w.heldout]), ("dev", w[~w.heldout]), ("all", w)):
        res[name] = {"n": {k: int(v) for k, v in part.groupby("type").size().items()},
                     "models": int(part.model.nunique()),
                     "table": {m: summarize(part, m) for m in METHODS},
                     "hybrid_beats_geometric": round(float((part.hybrid < part.geometric).mean()), 3),
                     "hybrid_beats_ot": round(float((part.hybrid < part.paper_ot).mean()), 3),
                     "geometric_beats_ot": round(float((part.geometric < part.paper_ot).mean()), 3)}
        print(f"\n== {name}: {len(part)} triplets {res[name]['n']}, Eq. 4 %, type-balanced")
        print(pd.DataFrame(res[name]["table"]).T.to_string())
        print(f"hybrid beats GM on {100 * res[name]['hybrid_beats_geometric']:.0f}%, \"OT\" on "
              f"{100 * res[name]['hybrid_beats_ot']:.0f}% of triplets; GM beats \"OT\" on "
              f"{100 * res[name]['geometric_beats_ot']:.0f}%")
    per_model = w.groupby("model")[["paper_ot", "geometric", "hybrid"]].mean()
    res["models"] = len(per_model)
    res["models_hybrid_beats_geometric"] = int((per_model.hybrid < per_model.geometric).sum())
    res["models_hybrid_beats_ot"] = int((per_model.hybrid < per_model.paper_ot).sum())
    print(f"\nmodels where the hybrid beats GM on average: {res['models_hybrid_beats_geometric']} of {len(per_model)}; "
          f"\"OT\": {res['models_hybrid_beats_ot']} of {len(per_model)}")
    print(f"held-out \"OT\" vs the archive ({res['archive']}): max |difference| {res['archive_max_abs_diff']:.1e}")
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
