"""Shared pieces of the duot experiments: the paper's Fig. 3 test with the hidden spectrum's brightness given.

Test (Ramirez et al. 2024, Sect. 4.1): for every model, all triplets of epochs ph1 < ph2 < ph3 inside the type's phase
window (Ia -5..30 d, II -120..0 d) with alpha = (ph2 - ph1) / (ph3 - ph1) in [0.45, 0.55] and gap ph3 - ph1 <= 45 d.
The spectrum at ph2 is hidden and rebuilt from the two others. Brightness given: the true total flux F = sum_j f_ph2^j
(3000-10000 A) is known. Score: Eq. 4, eps = mean_j |f_hat - f| / f over 3000-10000 A; mean over the triplets of a
model, over the models of a type, then the two types equally. Six held-out models (split seed 42); the 16 others are
used to choose hyperparameters.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replicate_paper_results"))
from otrep import paths  # noqa: E402,F401  (puts the project's snprep reader on the path)
from otrep.barycenter import cost_matrix  # noqa: E402
from otrep.interpolate import interpolate  # noqa: E402
from otrep.pairs import triplets  # noqa: E402
from snprep.load import ModelDataset  # noqa: E402

DATASET = Path("/scratch/ql2221/CodeX/SuperNova/outputs/figure3-25002397-LXnIm2/data/processed/model_spectra_ot.h5")
OUT = Path("/scratch/ql2221/Claude/OT_project/duot")
WINDOW = (3000, 10000)
PHASES = {"Ia": (-5.0, 30.0), "II": (-120.0, 0.0)}
HELDOUT = ("DDC10", "DDC25", "PDDEL1", "PDDEL11", "m15mlt3", "m15z2m3")
MAX_GAP, ALPHA = 45.0, (0.45, 0.55)


def models():
    reader = ModelDataset(DATASET)
    out = {}
    for name in reader.names():
        kind = reader.info(name)["type"]
        d = reader.ot_measures(name, window=WINDOW, phase_range=PHASES[kind])
        order = np.argsort(d["t"])
        out[name] = dict(name=name, type=kind, heldout=name in HELDOUT, wave=d["wave"],
                         mass=d["mass"][order], t=d["t"][order])
    return out


def tests(model):
    idx, alpha = triplets(model["t"], ALPHA, MAX_GAP)
    return [(int(i), int(j), int(k), float(a)) for (i, j, k), a in zip(idx, alpha)]


def eps(truth, est):
    return float(np.mean(np.abs(est - truth) / truth))


def rescale(est, total):
    return est * (total / est.sum())


def baselines(wave, left, right, alpha, total, M=None):
    """Shape interpolants of the normalized spectra, rescaled to the given brightness."""
    ra, rb = left / left.sum(), right / right.sum()
    out = {
        "linear": (1 - alpha) * ra + alpha * rb,
        "geometric": ra ** (1 - alpha) * rb ** alpha,
        "sqrt": ((1 - alpha) * np.sqrt(ra) + alpha * np.sqrt(rb)) ** 2,
        "paper_ot": interpolate(ra, rb, alpha, method="ot", M=cost_matrix(wave) if M is None else M,
                                solver="paper", backend="numpy")[0][0],
    }
    return {k: rescale(v, total) for k, v in out.items()}


def summarize(df, value="eps"):
    """Type-balanced mean: mean over tests of a model, over models of a type, then types equally (pandas df with
    columns model, type, method, <value>). Returns a frame indexed by method with columns II, Ia, all."""
    m = df.groupby(["method", "type", "model"])[value].mean().groupby(["method", "type"]).mean().unstack()
    m["all"] = m[["II", "Ia"]].mean(axis=1)
    return m.sort_values("all")
