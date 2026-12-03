"""Checks of lam/solver.py on a real triplet (DDC25, dev-free: uses only the solver, no learning).

1. c = 0 on a uniform grid reproduces wfr/geodesic.geodesic.
2. c = 0 on the alpha grid reproduces constrained_geodesic(total=None).
3. Increasing c: the potential at the optimum decreases monotonically and the path converges to the reference q
   (here q = the true intermediate spectra, interpolated in log flux between the dense epochs).
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wlf"))
sys.path.insert(0, str(ROOT / "lam"))
from common import load, geodesic  # noqa: E402
from geodesic import constrained_geodesic  # noqa: E402
from solver import least_action, grid  # noqa: E402

d = load("DDC25")
f, t = d["mass"], d["t"]
a = 20
b = int(np.searchsorted(t, t[a] + 15))
left, right = f[a], f[b]
gap = t[b] - t[a]
print(f"DDC25 epochs {t[a]:.1f} -> {t[b]:.1f} d (gap {gap:.1f})")

ref, _ = geodesic(left, right, 5.0, 30.0, 8)
tic = time.time()
path, info = least_action(left, right, np.linspace(0, 1, 9), 5.0, 30.0)
print(f"1. c=0 vs geodesic: max rel diff {np.max(abs(path - ref) / ref):.2e}  ({time.time() - tic:.2f} s, {info})")
assert np.max(abs(path - ref) / ref) < 1e-5

alpha = 0.47
times, k = grid(alpha)
ref2, times2, k2, _ = constrained_geodesic(left, right, None, alpha, 5.0, 30.0, 8)
path2, _ = least_action(left, right, times, 5.0, 30.0)
assert np.allclose(times, times2) and k == k2
print(f"2. c=0 vs constrained_geodesic(None): max rel diff {np.max(abs(path2 - ref2) / ref2):.2e}")
assert np.max(abs(path2 - ref2) / ref2) < 1e-5

# Reference: the true intermediate spectra interpolated linearly in log flux, a path with real features.
idx = np.interp(t[a] + times * gap, t, np.arange(len(t)))
lo = np.floor(idx).astype(int).clip(0, len(t) - 2)
wt = idx - lo
q = np.exp((1 - wt)[:, None] * np.log(f[lo]) + wt[:, None] * np.log(f[lo + 1]))
prev_pot = np.inf
for c in [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e3]:
    tic = time.time()
    p, info = least_action(left, right, times, 5.0, 30.0, gap=gap, q=q, c=c)
    dev = np.mean(abs(p[k] - q[k]) / q[k])
    print(f"3. c={c:7.0e}: mean|p-q|/q at alpha {dev:.4f}  kinetic {info['kinetic']:.3e}  potential "
          f"{info['potential']:.3e}  iters {info['iterations']}  ({time.time() - tic:.2f} s)")
    kl = np.sum(p[1:-1] * np.log(p[1:-1] / q[1:-1]) - p[1:-1] + q[1:-1])   # unweighted KL to q
    assert kl <= prev_pot * (1 + 1e-6) + 1e-12, (kl, prev_pot)
    prev_pot = kl
assert dev < 1e-2
print("all checks passed")

# 4. Brightness term only: with large cF the interior totals follow qF (here the true light curve, interpolated),
#    Newton still converges in a few iterations (exact Hessian through Woodbury), the shape stays near the geodesic.
qF = q.sum(1)
geo, _ = least_action(left, right, times, 5.0, 30.0)
for cF in [1e-2, 1.0, 1e2, 1e4]:
    tic = time.time()
    p, info = least_action(left, right, times, 5.0, 30.0, gap=gap, qF=qF, cF=cF)
    tot = np.max(abs(p[1:-1].sum(1) / qF[1:-1] - 1))
    shape = np.mean(abs(p[k] / p[k].sum() - geo[k] / geo[k].sum()) / (geo[k] / geo[k].sum()))
    print(f"4. cF={cF:7.0e}: max|F/qF-1| {tot:.2e}  shape change vs geodesic {shape:.4f}  iters "
          f"{info['iterations']}  ({time.time() - tic:.2f} s)")
    assert info["iterations"] < 30
assert tot < 1e-3
print("brightness checks passed")
