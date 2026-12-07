"""Baselines of the poster's table, each given f_a, f_b, alpha and the hidden brightness F_t.

  linear     (1 - alpha) fa~ + alpha fb~ of the unit-sum shapes, rescaled to F_t
  geometric  fa~^(1 - alpha) fb~^alpha (pixel-wise weighted geometric mean), rescaled to F_t
  ot         Ramirez et al. 2024 "OT": their W2 barycenter with 10 Sinkhorn iterations at reg 5e-7 (the authors'
             best_reg), via the replication's batched NumPy port, rescaled to F_t
"""
import numpy as np

import data  # noqa: F401  (puts replicate_paper_results on sys.path)
from otrep.barycenter import cost_matrix
from otrep.interpolate import interpolate

METHODS = ("linear", "ot", "geometric")


def predict(M_a, M_b, alpha, F_t, wave, methods=METHODS):
    """{method: (n,) predicted bin masses summing to F_t}."""
    a, b = M_a / M_a.sum(), M_b / M_b.sum()
    out = {}
    for m in methods:
        if m == "ot":
            shape = interpolate(a, b, alpha, method="ot", M=cost_matrix(wave), solver="paper", backend="numpy")[0][0]
        else:
            shape = interpolate(a, b, alpha, method=m)[0][0]
        out[m] = shape * F_t / shape.sum()
    return out
