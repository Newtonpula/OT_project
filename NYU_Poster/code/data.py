"""Test set of Ramirez et al. (2024, Test 1 / Fig. 3), the Eq. 4 error and the log-wavelength grid.

A test is a triplet of epochs t_a < t < t_b of one model, inside the type's phase window (Ia -5..30 d, II -120..0 d),
with alpha = (t - t_a) / (t_b - t_a) in [0.45, 0.55] and t_b - t_a <= 45 d. The spectrum at t is hidden; the two
others and its brightness F_t = sum_j M_t[j] (3000-10000 A) are given. Six models are held out (split seed 42);
the other 16 ("dev") are the only ones used to choose anything.

Spectra are bin masses M[j] = f(lambda_j) * dlambda_j (5 A bins). In x = log(lambda / lambda_0) the density is
rho = lambda f, so rho dx = f dlambda and the bin masses are the same in both coordinates (poster, Eq. 2).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]                                          # the Supernova repository
REPLICATION = REPO / "replicate_paper_results"                  # holds snprep/, otrep/ and data/
sys.path.insert(0, str(REPLICATION))
from snprep.load import ModelDataset  # noqa: E402

DATASET = REPLICATION / "data" / "processed" / "model_spectra_ot.h5"
RESULTS = CODE / "results"                                      # small tables, params (in git)
SCRATCH = Path("/scratch/ql2221/Claude/Supernova/method")       # per-test outputs (not in git)
WINDOW = (3000.0, 10000.0)
PHASES = {"Ia": (-5.0, 30.0), "II": (-120.0, 0.0)}
HELDOUT = ("DDC10", "DDC25", "PDDEL1", "PDDEL11", "m15mlt3", "m15z2m3")
ALPHA, MAX_GAP = (0.45, 0.55), 45.0
C_KMS = 299792.458


def load(split=None):
    """{model: dict(type, heldout, wave, edges, mass (epochs, bins), t)}, epochs sorted in time.

    split: None (all models), 'dev' or 'heldout'. fit.py and prior.py load only 'dev'.
    """
    reader = ModelDataset(DATASET)
    out = {}
    for name in reader.names():
        held = name in HELDOUT
        if split is not None and held != (split == "heldout"):
            continue
        kind = reader.info(name)["type"]
        d = reader.ot_measures(name, window=WINDOW, phase_range=PHASES[kind])
        cols = (reader.edges[:-1] >= WINDOW[0]) & (reader.edges[1:] <= WINDOW[1])
        edges = np.r_[reader.edges[:-1][cols], reader.edges[1:][cols][-1]]
        order = np.argsort(d["t"])
        out[name] = dict(type=kind, heldout=held, wave=d["wave"], edges=edges, mass=d["mass"][order], t=d["t"][order])
    return out


def grid(edges):
    """Log-wavelength grid: cell widths h (n,) and centre-to-centre distances d (n-1,), dimensionless."""
    xe = np.log(np.asarray(edges, float))
    xc = 0.5 * (xe[1:] + xe[:-1])
    return np.diff(xe), np.diff(xc)


def triplets(t):
    """All (i, j, k, alpha) with t_i < t_j < t_k, alpha in ALPHA and t_k - t_i <= MAX_GAP."""
    out = []
    for i in range(len(t)):
        for k in range(i + 2, len(t)):
            if t[k] - t[i] > MAX_GAP:
                break
            for j in range(i + 1, k):
                a = (t[j] - t[i]) / (t[k] - t[i])
                if ALPHA[0] <= a <= ALPHA[1]:
                    out.append((i, j, k, a))
    return out


def tests(models, split=None):
    """One row per test: model, type, i, j, k, alpha, gap (optionally only the 'dev' or 'heldout' models)."""
    rows = [dict(model=name, type=m["type"], i=i, j=j, k=k, alpha=a, gap=m["t"][k] - m["t"][i])
            for name, m in models.items() if split is None or m["heldout"] == (split == "heldout")
            for i, j, k, a in triplets(m["t"])]
    return pd.DataFrame(rows)


def records(df):
    """Rows of a tests frame as picklable objects with attribute access (for multiprocessing)."""
    return [SimpleNamespace(**r) for r in df.to_dict("records")]


def eps(truth, est):
    """Eq. 4 of the paper: mean relative error per bin, in %."""
    return 100 * float(np.mean(np.abs(est - truth) / truth))


def table(df, by="method", value="eps"):
    """Type-balanced mean: over the tests of a model, the models of a type, then both types equally.

    df has columns <by>, type, model, <value>; returns a frame indexed by <by> with columns II, Ia, all.
    """
    m = df.groupby([by, "type", "model"])[value].mean().groupby([by, "type"]).mean().unstack()
    m["all"] = m[["II", "Ia"]].mean(axis=1)
    return m


def eps_abs(truth, est):
    """Absolute spectral error: sum of |f_pred - f_true| over the bins divided by the brightness F_t, in %.

    Unlike Eq. 4 it weights bins by their flux (faint UV bins count little); both spectra sum to F_t, so it is the
    L1 distance of the unit-sum shapes (0-200%).
    """
    return 100 * float(np.sum(np.abs(est - truth)) / np.sum(truth))
