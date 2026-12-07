"""Tables of both error measures from the saved predictions (evaluate.py), without re-solving.

  eps      Eq. 4 of the paper: mean over bins of |f_pred - f_true| / f_true (relative error per bin)
  eps_abs  sum over bins of |f_pred - f_true| / F_t (absolute error, flux-weighted)
Both in %, 3000-10000 A, type-balanced (tests of a model, models of a type, both types equally), brightness given.

    python tables.py [--split heldout dev] [--version v1|v2]
writes results/table_<split><_v2>_metrics.csv and .tex. Version 2 reads predictions_<split>_v2.npz and adds "Ours v1"
from predictions_<split>.npz (same tests).
"""
import argparse

import numpy as np
import pandas as pd

import data
from evaluate import NAMES, ORDER, ORDER_V2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", nargs="+", default=["heldout", "dev"])
    p.add_argument("--version", default="v1", choices=["v1", "v2"])
    args = p.parse_args()
    sfx = "" if args.version == "v1" else "_" + args.version
    order = ORDER if args.version == "v1" else ORDER_V2
    for split in args.split:
        pred = dict(np.load(data.SCRATCH / f"predictions_{split}{sfx}.npz"))
        tests = pd.DataFrame(pred["tests"])
        if args.version != "v1":
            v1 = np.load(data.SCRATCH / f"predictions_{split}.npz")
            assert (pd.DataFrame(v1["tests"])[["model", "i", "j", "k"]].values == tests[["model", "i", "j", "k"]].values).all()
            pred["ours_v1"] = v1["ours"]
        models = data.load(split)
        rows = []
        for n, r in enumerate(data.records(tests)):
            truth = models[r.model]["mass"][r.j]
            for k in order:
                rows.append(dict(method=k, type=r.type, model=r.model, eps=data.eps(truth, pred[k][n]),
                                 eps_abs=data.eps_abs(truth, pred[k][n])))
        res = pd.DataFrame(rows)
        tab = pd.concat({"Relative (Eq. 4)": data.table(res, value="eps"),
                         "Absolute": data.table(res, value="eps_abs")}, axis=1).reindex(order)
        tab.index = [NAMES[k] for k in tab.index]
        tab.round(2).to_csv(data.RESULTS / f"table_{split}{sfx}_metrics.csv")
        tab.to_latex(data.RESULTS / f"table_{split}{sfx}_metrics.tex", float_format="%.2f", multicolumn_format="c")
        print(f"{split}: {len(tests)} tests, error in %, 3000-10000 A, type-balanced, brightness given")
        print(tab.round(2).to_string(), "\n")


if __name__ == "__main__":
    main()
