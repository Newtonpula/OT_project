"""E1: no transport. Which growth geometry, and does imposing the brightness at alpha beat rescaling afterwards?

Per bin, a growth-only least-action path between f_a and f_b is
  sqrt  (Fisher-Rao, action int rho_dot^2/rho):     sqrt(rho) linear in time, constraint at alpha == rescaling;
  log   (magnitudes, action int (d log rho/dt)^2):  log(rho) linear (geometric mean). With the total imposed at alpha
        the node values solve min sum_j (z_j - zhat_j)^2 s.t. sum_j exp(z_j) = F  ->  z_j = zhat_j + lam exp(z_j),
        i.e. the change in log flux is proportional to the flux of the bin (bright bins absorb the brightness change),
        unlike rescaling (same change in every bin).
Plus linear and the paper's OT, rescaled. Output: OUT/e1/scores.csv and the summary table.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import lambertw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, baselines, eps, models, summarize, tests  # noqa: E402


def log_constrained(left, right, alpha, total):
    zh = (1 - alpha) * np.log(left) + alpha * np.log(right)
    unit = np.exp(zh).sum()                                # work in units of the geometric mean's total
    zh, total = zh - np.log(unit), total / unit
    s = np.log(total)                                      # > 0: brighter than the geometric mean

    def mass(lam):
        return np.exp(zh - lambertw(-lam * np.exp(zh)).real).sum()

    if s < 0:
        lo, hi = -1.0 / np.exp(zh).max(), 0.0
        while mass(lo) > total:
            lo *= 4
    else:
        lo, hi = 0.0, (1 - 1e-12) / (np.e * np.exp(zh).max())
        if mass(hi) < total:
            return None                                      # not reachable on the principal branch
    lam = brentq(lambda x: mass(x) - total, lo, hi, xtol=1e-300, rtol=1e-13)
    return unit * np.exp(zh - lambertw(-lam * np.exp(zh)).real)


def main():
    rows = []
    for m in models().values():
        f, wave = m["mass"], m["wave"]
        for a, i, b, alpha in tests(m):
            F = f[i].sum()
            est = baselines(wave, f[a], f[b], alpha, F)
            lc = log_constrained(f[a], f[b], alpha, F)
            if lc is not None:
                est["log_constrained"] = lc
            for k, v in est.items():
                rows.append(dict(model=m["name"], type=m["type"], heldout=m["heldout"], gap=m["t"][b] - m["t"][a],
                                 alpha=alpha, method=k, eps=eps(f[i], v)))
    df = pd.DataFrame(rows)
    out = OUT / "e1"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores.csv", index=False)
    print("tests per method:", df.groupby("method").size().to_dict())
    for name, part in (("held-out", df[df.heldout]), ("dev", df[~df.heldout]), ("all 22", df)):
        print(f"\n== {name}, brightness given, Eq. 4 %, type-balanced")
        print((100 * summarize(part)).round(2).to_string())


if __name__ == "__main__":
    main()
