"""Evaluate the hybrid (hybrid.py) against the geometric mean (GM) and linear interpolation on all spectra.

**Brightness and score.**
- Every method is given the brightness F of the hidden spectrum. GM and linear interpolate the unit-sum shapes and are
  rescaled to F; the hybrid is rescaled to F as well.
- The score is Eq. 4 of Ramirez et al. (2024), computed with otrep.metrics.eps. Bins where the truth is <= 0 are
  skipped; model spectra have none.
- Averages are type-balanced: mean over the tests of a model (or SN), then over the models of a type, then SN Ia and
  SN II equally.

**Test sets.**
  T1        the paper's Fig. 3 triplets (otrep.pairs.triplets):
            - all three epochs inside the type's phase window (Ia -5..30 d, II -120..0 d);
            - alpha in [0.45, 0.55] and gap <= 45 d;
            - 1102 triplets, 6 held-out models.
  T2        the thinned-trajectory tests (wlf/common.split; delta = 5, 10, 20, 30 d, offsets 0, 1, 2). A triplet that T2
            repeats is counted once.
  whole     the Fig. 3 rule on each model's whole series, with no phase window.
  observed  the paper's Test 3 leave-one-out on the observed SNe (replicate_paper_results/fig6_observed.py, 'single'):
            - every interior OT-ready spectrum of every SN with at least three is rebuilt from the tightest
              bracketing pair of the others spanning less than 40 d;
            - the score is over the SN's own window;
            - pairs with a non-positive bin in one of the two given spectra are left out, because GM and the hybrid
              both take logs.

**Setting.** A grid over mu, nu and sign is run on T1. The setting with the lowest type-balanced mean of the hybrid on
the development models is chosen. The held-out models are reported only.

**Lines.** For every model spectrum, the deepest point and FWHM of the Si II 6355 (Ia) or H alpha (II) absorption are
measured (trough below). From them, Delta/w = |lambda_b - lambda_a| / (mean FWHM of the two given spectra).

    python hybrid/run.py [--data data/processed/model_spectra_ot.h5] [--workers 12] [--out hybrid/results]

**Output** (in --out; per-test files gzipped and rounded):
  - tests.csv.gz     one row per model triplet;
  - scores.csv.gz    one row per model triplet and method (chosen setting);
  - observed.csv.gz  one row per observed test and method;
  - settings.json    the grid's means per setting, the choice and the counts.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")    # one BLAS thread per process: many threaded workers thrash (set before numpy)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "replicate_paper_results"))
import hybrid  # noqa: E402  (hybrid/hybrid.py: the method)
from otrep import paths  # noqa: E402,F401  (puts the project's snprep reader on the path)
from otrep import data as obs_data  # noqa: E402
from otrep.metrics import eps  # noqa: E402
from otrep.pairs import bracketing, triplets  # noqa: E402
from snprep.load import ModelDataset  # noqa: E402

_spec = importlib.util.spec_from_file_location("wlf_common", ROOT / "wlf" / "common.py")
wlf_common = importlib.util.module_from_spec(_spec)    # the T2 benchmark and the held-out split live in wlf/common.py
_spec.loader.exec_module(wlf_common)

HELDOUT = set(wlf_common.HELDOUT)                      # split seed 42: DDC10, DDC25, PDDEL1, PDDEL11, m15mlt3, m15z2m3
PHASES, ALPHA, MAX_GAP, WINDOW = wlf_common.PHASE_RANGE, wlf_common.ALPHA_RANGE, wlf_common.MAX_GAP, wlf_common.WINDOW
DELTAS, OFFSETS = (5, 10, 20, 30), (0, 1, 2)           # the T2 grid of wlf/run.py
OBS_MAX_GAP = 40.0                                      # d, Test 3 (TEST3_MAX_GAP of otrep/config.py)
LINE = {"Ia": (5900, 6300), "II": (6050, 6500)}        # line windows of wfr/benchmark.trough
GRID = [dict(mu=mu, nu=nu, sign=sign) for mu in (0.01, 0.1) for nu in (1e-3, 1e-2, 1e-1) for sign in ("both", "red")]
TEST_COLS = ["test", "model", "type", "heldout", "in_T1", "n_T2", "in_whole", "a", "i", "b", "t_a", "t", "t_b",
             "texp_a", "gap", "alpha", "r_ab", "lam_a", "lam_t", "lam_b", "fwhm_a", "fwhm_b", "ratio", "between"]
SCORE_COLS = ["test", "method", "eps", "eps_line", "lam_pred", "s_line", "s_frac"]
OBS_COLS = ["test", "sn", "type", "k", "i", "j", "phase", "t_a", "t_b", "gap", "alpha", "truth_nonpositive", "method",
            "eps"]
DECIMALS = dict(t_a=3, t=3, t_b=3, texp_a=3, gap=3, phase=3, alpha=4, r_ab=4, lam_a=1, lam_t=1, lam_b=1, fwhm_a=1,
                fwhm_b=1, ratio=4, eps=6, eps_line=6, lam_pred=1, s_line=0, s_frac=3)


def label(setting):
    return f"mu{setting['mu']:g}_nu{setting['nu']:g}_{setting['sign']}"


def summarize(df, value="eps"):
    """Type-balanced mean: over the tests of a model, the models of a type, then the two types equally. df has columns
    method, type, model and `value`; returns a frame indexed by method with columns II, Ia, all."""
    m = df.groupby(["method", "type", "model"])[value].mean().groupby(["method", "type"]).mean().unstack()
    m["all"] = m[["II", "Ia"]].mean(axis=1)
    return m.sort_values("all")


def trough(wave, mass, kind):
    """Deepest point, depth and FWHM of the Si II 6355 (Ia) or H alpha (II) absorption.

    Same finder as wfr/benchmark.trough (straight-line continuum through the window edges), plus the full width at
    half depth. NaN if there is no trough of depth >= 0.05 away from the window edges.
    """
    lo, hi = LINE[kind]
    use = (wave >= lo) & (wave <= hi)
    w, f = wave[use], mass[use]
    pad = 3
    cont = np.interp(w, [w[:pad].mean(), w[-pad:].mean()], [f[:pad].mean(), f[-pad:].mean()])
    depth = 1 - f / cont
    k = int(np.argmax(depth))
    if k < pad or k >= len(w) - pad or depth[k] < 0.05:
        return np.nan, np.nan, np.nan
    half = depth[k] / 2
    left = k
    while left > 0 and depth[left] > half:
        left -= 1
    right = k
    while right < len(w) - 1 and depth[right] > half:
        right += 1
    return float(w[k]), float(depth[k]), float(w[right] - w[left])


def model_tests(data):
    """T1, T2 and whole-series triplets of every model, with line measurements; indices into the time-sorted series."""
    reader = ModelDataset(str(data))
    rows, series = [], {}
    for name in sorted(reader.names()):
        kind = reader.info(name)["type"]
        d = reader.ot_measures(name, window=WINDOW)
        order = np.argsort(d["t"])
        t, f, texp = d["t"][order], d["mass"][order], d["t_exp"][order]
        series[name] = dict(type=kind, wave=d["wave"], t=t, mass=f)
        found = {}
        lo, hi = PHASES[kind]
        win = np.flatnonzero((t >= lo) & (t <= hi))
        idx, alpha = triplets(t[win], ALPHA, MAX_GAP)
        for (a, i, b), al in zip(idx, alpha):
            found.setdefault((win[a], win[i], win[b]), dict(alpha=float(al), in_T1=True))
        for delta in DELTAS:
            for offset in OFFSETS:
                for a, i, b, al in wlf_common.split(t, kind, delta, offset)[1]:
                    entry = found.setdefault((a, i, b), dict(alpha=float(al)))
                    entry["n_T2"] = entry.get("n_T2", 0) + 1
        idx, alpha = triplets(t, ALPHA, MAX_GAP)
        for (a, i, b), al in zip(idx, alpha):
            found.setdefault((a, i, b), dict(alpha=float(al)))["in_whole"] = True
        for (a, i, b), info in sorted(found.items()):
            lam = [trough(d["wave"], f[k], kind) for k in (a, i, b)]
            rows.append(dict(model=name, type=kind, heldout=name in HELDOUT, in_T1=info.get("in_T1", False),
                             n_T2=info.get("n_T2", 0), in_whole=info.get("in_whole", False), a=int(a), i=int(i),
                             b=int(b), t_a=t[a], t=t[i], t_b=t[b], texp_a=texp[a], gap=t[b] - t[a],
                             alpha=info["alpha"], r_ab=np.log(f[b].sum() / f[a].sum()),
                             lam_a=lam[0][0], lam_t=lam[1][0], lam_b=lam[2][0], fwhm_a=lam[0][2], fwhm_b=lam[2][2]))
    tests = pd.DataFrame(rows)
    tests["ratio"] = (tests.lam_b - tests.lam_a).abs() / ((tests.fwhm_a + tests.fwhm_b) / 2)
    lo, hi = np.minimum(tests.lam_a, tests.lam_b), np.maximum(tests.lam_a, tests.lam_b)
    tests["between"] = (tests.lam_t >= lo - 5) & (tests.lam_t <= hi + 5)   # hidden trough between the given ones
    tests.insert(0, "test", np.arange(len(tests)))
    return tests, series


def observed_tests():
    """Test 3 leave-one-out: each interior OT-ready spectrum and its tightest bracketing pair (< 40 d)."""
    rows, spectra, skipped = [], {}, 0
    for name in obs_data.names("sn", min_ot_ready=3):
        m = obs_data.load("sn", name)
        t, mass = m["t"], m["mass"]
        spectra[name] = (m["wave"], mass)
        for k in range(1, len(t) - 1):
            pairs = bracketing(t, t[k], OBS_MAX_GAP, exclude=(k,))
            if not pairs:
                continue
            i, j = min(pairs, key=lambda p: t[p[1]] - t[p[0]])
            if (mass[i] <= 0).any() or (mass[j] <= 0).any():
                skipped += 1
                continue
            rows.append(dict(sn=name, type=obs_data.info("sn", name)["type"], k=k, i=i, j=j, phase=t[k],
                             t_a=t[i], t_b=t[j], gap=t[j] - t[i], alpha=(t[k] - t[i]) / (t[j] - t[i]),
                             truth_nonpositive=int((mass[k] <= 0).sum())))
    obs = pd.DataFrame(rows)
    obs.insert(0, "test", np.arange(len(obs)))
    return obs, spectra, skipped


def evaluate(job):
    """Linear and GM once, then the hybrid for every setting, on one test."""
    meta, wave, fa, fb, ft, settings = job
    alpha, kind, F = meta["alpha"], meta["type"], ft.sum()
    lo, hi = LINE[kind]
    use = (wave >= lo) & (wave <= hi)
    line_ok = wave[0] <= lo and wave[-1] >= hi
    mid = 0.5 * (meta.get("lam_a", np.nan) + meta.get("lam_b", np.nan))
    k_line = int(np.argmin(abs(wave - mid))) if np.isfinite(mid) else None

    def row(method, v, setting="", s=None):
        lam = trough(wave, v, kind)[0] if line_ok else np.nan
        out = dict(test=meta["test"], method=method, setting=setting, eps=eps(ft, v),
                   eps_line=eps(ft[use], v[use]) if line_ok else np.nan, lam_pred=lam)
        if s is not None:
            out.update(s_line=s[k_line] if k_line is not None else np.nan, s_frac=float((abs(s) > 500).mean()))
        return out

    ra, rb = fa / fa.sum(), fb / fb.sum()
    g = ra ** (1 - alpha) * rb ** alpha
    rows = [row("linear", ((1 - alpha) * ra + alpha * rb) * F), row("geometric", g * (F / g.sum()))]
    for setting in settings:
        h, s = hybrid.predict(wave, fa, fb, alpha, F, setting)
        rows.append(row("hybrid", h, label(setting), s))
    return rows


def model_jobs(tests, series, settings):
    jobs = []
    for _, t in tests.iterrows():
        f = series[t.model]["mass"]
        meta = dict(test=int(t.test), alpha=float(t.alpha), type=t.type, lam_a=t.lam_a, lam_b=t.lam_b)
        jobs.append((meta, series[t.model]["wave"], f[t.a], f[t.b], f[t.i], settings))
    return jobs


def run_jobs(tests, jobs, workers):
    with Pool(workers) as pool:
        rows = [r for rs in pool.imap_unordered(evaluate, jobs, chunksize=2) for r in rs]
    return tests.merge(pd.DataFrame(rows), on="test").sort_values(["test", "method", "setting"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "model_spectra_ot.h5"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(HERE / "results"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tests, series = model_tests(args.data)
    t1 = tests[tests.in_T1]
    counts = dict(T1=len(t1), T2=int((tests.n_T2 > 0).sum()), whole=int(tests.in_whole.sum()))
    print(f"{len(tests)} model triplets {counts}; grid of {len(GRID)} settings on T1", flush=True)

    grid = run_jobs(t1, model_jobs(t1, series, GRID), args.workers)
    hyb = grid[grid.method == "hybrid"]
    grid_means = {split: (100 * summarize(part.assign(method=part.setting))).round(3)
                  for split, part in (("dev", hyb[~hyb.heldout]), ("heldout", hyb[hyb.heldout]))}
    best = grid_means["dev"]["all"].idxmin()
    setting = next(s for s in GRID if label(s) == best)
    print(f"grid done, {time.time() - t0:.0f} s. Development means (hybrid, T1, %):\n"
          f"{grid_means['dev']['all'].to_string()}\nchosen: {best}", flush=True)

    scores = run_jobs(tests, model_jobs(tests, series, [setting]), args.workers)
    tests[TEST_COLS].round(DECIMALS).to_csv(out / "tests.csv.gz", index=False)
    scores[SCORE_COLS].round(DECIMALS).to_csv(out / "scores.csv.gz", index=False)
    obs, spectra, skipped = observed_tests()
    jobs = []
    for _, o in obs.iterrows():
        wave, mass = spectra[o.sn]
        jobs.append((dict(test=int(o.test), alpha=float(o.alpha), type=o.type), wave, mass[o.i], mass[o.j], mass[o.k],
                     [setting]))
    observed = run_jobs(obs, jobs, args.workers)
    observed[OBS_COLS].round(DECIMALS).to_csv(out / "observed.csv.gz", index=False)
    info = dict(data=str(args.data), sig_cont_kms=hybrid.SIG_CONT, knot_kms=hybrid.KNOT, s0_kms=hybrid.S0,
                smax_kms=hybrid.SMAX, levels_kms=hybrid.LEVELS, grid=[label(s) for s in GRID],
                rule="lowest type-balanced mean Eq. 4 of the hybrid on the T1 development triplets",
                grid_T1={split: t.to_dict(orient="index") for split, t in grid_means.items()}, chosen=setting,
                model_triplets=len(tests), sets=counts, observed_tests=len(obs),
                observed_skipped_nonpositive_endpoints=skipped, seconds=round(time.time() - t0), workers=args.workers)
    (out / "settings.json").write_text(json.dumps(info, indent=1))
    print(f"wrote tests.csv.gz, scores.csv.gz, observed.csv.gz ({len(obs)} observed tests, {skipped} left out), "
          f"settings.json; {info['seconds']} s")
    for name, part in (("T1", scores[scores.in_T1]), ("T2", scores[scores.n_T2 > 0]),
                       ("whole series", scores[scores.in_whole])):
        for split, sub in (("held-out", part[part.heldout]), ("development", part[~part.heldout])):
            print(f"\n== {name}, {split}, Eq. 4 %, type-balanced")
            print((100 * summarize(sub)).round(2).to_string())
    print("\n== observed SNe, leave-one-out, Eq. 4 %, type-balanced (mean per SN, per type, types equally)")
    print((100 * summarize(observed.rename(columns={"sn": "model"}))).round(2).to_string())


if __name__ == "__main__":
    main()
