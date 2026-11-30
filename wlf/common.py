"""Shared pieces of the trajectory benchmark: data, train/test split, metric and baselines.

Every model trajectory is thinned to training epochs about `delta` days apart. Test epochs lie between two
consecutive training epochs with 0.45 <= alpha <= 0.55 (the Fig. 3 rule), inside the Fig. 3 phase range of the
type, with a bracketing gap of at most 45 d. Two-endpoint methods see only the bracketing pair; trajectory
methods (log-spline, WLF) see every training epoch of the model.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replicate_paper_results"))
sys.path.insert(0, str(ROOT / "wfr"))
from otrep import paths  # noqa: F401,E402  (puts snprep on sys.path)
from otrep.barycenter import cost_matrix  # noqa: E402
from otrep.interpolate import interpolate  # noqa: E402
from snprep.load import ModelDataset  # noqa: E402
from geodesic import geodesic  # noqa: E402

DATASET = "/scratch/ql2221/CodeX/SuperNova/outputs/figure3-25002397-LXnIm2/data/processed/model_spectra_ot.h5"
WINDOW = (3000, 10000)
PHASE_RANGE = {"Ia": (-5.0, 30.0), "II": (-120.0, 0.0)}
HELDOUT = ["DDC25", "DDC10", "PDDEL1", "PDDEL11", "m15mlt3", "m15z2m3"]   # split seed 42 (wfr/results)
ALPHA_RANGE, MAX_GAP = (0.45, 0.55), 45.0


def load(model, dataset=DATASET):
    reader = ModelDataset(dataset)
    data = reader.ot_measures(model, window=WINDOW)
    order = np.argsort(data["t"])
    kind = reader.info(model)["type"]
    return dict(wave=data["wave"], mass=data["mass"][order], t=data["t"][order], type=kind)


def split(t, kind, delta, offset=0):
    """Greedy thinning: keep epoch `offset`, then the first epoch at least `delta` days after the last kept."""
    train = [offset]
    for i in range(offset + 1, len(t)):
        if t[i] >= t[train[-1]] + delta:
            train.append(i)
    lo, hi = PHASE_RANGE[kind]
    tests = []
    for a, b in zip(train[:-1], train[1:]):
        gap = t[b] - t[a]
        if gap > MAX_GAP:
            continue
        for i in range(a + 1, b):
            alpha = (t[i] - t[a]) / gap
            if ALPHA_RANGE[0] <= alpha <= ALPHA_RANGE[1] and lo <= t[i] <= hi:
                tests.append((a, i, b, alpha))
    return np.array(train), tests


def eps(truth, estimate):
    """Eq. 4 of the paper: mean absolute relative residual per wavelength bin."""
    return float(np.mean(np.abs(estimate - truth) / truth))


def scores(truth, estimate):
    """Brightness hidden (prediction as is) and exact total (prediction rescaled to the true total)."""
    return eps(truth, estimate), eps(truth, estimate * truth.sum() / estimate.sum())


def endpoint_methods(wave, left, right, alpha, wfr_length=30.0, wfr_steps=8):
    """Two-endpoint baselines. Shape methods get the linearly interpolated total (brightness hidden)."""
    total = (1 - alpha) * left.sum() + alpha * right.sum()
    ra, rb = left / left.sum(), right / right.sum()
    out = {}
    out["linear"] = interpolate(ra, rb, alpha, method="linear")[0][0] * total
    out["geometric"] = interpolate(ra, rb, alpha, method="geometric")[0][0] * total
    out["paper_ot"] = interpolate(ra, rb, alpha, method="ot", M=cost_matrix(wave), solver="paper",
                                  backend="numpy")[0][0] * total
    edges = np.r_[wave - 2.5, wave[-1] + 2.5]
    out["exact_w2"] = interpolate(ra, rb, alpha, method="ot", solver="exact", edges=edges)[0][0] * total
    out["fisher_rao"] = ((1 - alpha) * np.sqrt(left) + alpha * np.sqrt(right)) ** 2
    path, _ = geodesic(left, right, float(wave[1] - wave[0]), wfr_length, wfr_steps)
    pos = alpha * wfr_steps
    k = min(int(pos), wfr_steps - 1)
    out["wfr_geodesic"] = (1 - (pos - k)) * path[k] + (pos - k) * path[k + 1]
    return out


def log_spline(t_train, mass_train, t_query):
    """Shape-preserving cubic (PCHIP) in time of log flux, per wavelength bin, through every training epoch."""
    spline = PchipInterpolator(t_train, np.log(mass_train), axis=0)
    return np.exp(spline(t_query))
