"""Checks of the solver (plan: Verification). Run from NYU_Poster/code:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import warnings

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blackbody as bb  # noqa: E402
from data import grid  # noqa: E402
from solver import solve, time_grid  # noqa: E402

RNG = np.random.default_rng(0)


def smooth_spectrum(n, rng):
    x = np.linspace(0, 1, n)
    out = 0.3 + 0.2 * x
    for _ in range(4):
        out += rng.uniform(0.2, 1.0) * np.exp(-((x - rng.uniform(0.1, 0.9)) / rng.uniform(0.03, 0.1)) ** 2)
    return out


def coarse_edges(n):
    return np.linspace(3000.0, 10000.0, n + 1)


def reference_cvxpy(M_a, M_b, alpha, F_t, edges, delta, g, K):
    """The same discrete problem written independently in CVXPY (Clarabel)."""
    cp = pytest.importorskip("cvxpy")
    n = M_a.size
    times, hk = time_grid(alpha, K)
    dt = np.diff(times)
    h, d = grid(edges)
    M = cp.Variable((K + 1, n))
    Q = cp.Variable((K, n - 1))
    cons = [M[0] == M_a, M[K] == M_b]
    if F_t is not None:
        cons.append(cp.sum(M[hk]) == F_t)
    terms = []
    for k in range(K):
        Mbar = 0.5 * (M[k] + M[k + 1])
        out = cp.hstack([Q[k], np.zeros(1)]) - cp.hstack([np.zeros(1), Q[k]])
        Z = M[k + 1] - M[k] + out
        for j in range(n):
            terms.append(delta ** 2 * cp.quad_over_lin(Z[j] - dt[k] * g[k, j] * Mbar[j], dt[k] * Mbar[j]))
        for j in range(n - 1):
            Mf = d[j] * 0.5 * (Mbar[j] / h[j] + Mbar[j + 1] / h[j + 1])
            terms.append(cp.quad_over_lin(Q[k, j] * d[j], dt[k] * Mf))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob = cp.Problem(cp.Minimize(cp.sum(cp.hstack(terms))), cons)
    prob.solve(solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    return M.value[hk], prob.value


@pytest.mark.parametrize("use_gphys", [False, True])
def test_matches_cvxpy(use_gphys):
    n, K, alpha, delta = 40, 4, 0.47, 0.05
    edges = coarse_edges(n)
    M_a, M_b = smooth_spectrum(n, RNG), 1.4 * smooth_spectrum(n, RNG)
    F_t = 0.9 * (M_a.sum() + M_b.sum()) / 2
    g = np.zeros((K, n))
    if use_gphys:
        times, _ = time_grid(alpha, K)
        g = bb.reference(M_a, M_b, alpha, F_t, edges, times, T_a=9000.0, T_b=6000.0)["g_phys"]
    ours, info = solve(M_a, M_b, alpha, F_t, edges, delta, g, K=K)
    ref, value = reference_cvxpy(M_a, M_b, alpha, F_t, edges, delta, g, K)
    assert info["converged"]
    assert info["action"] <= value * (1 + 1e-9)                      # at least as good as Clarabel's optimum
    assert np.max(abs(ours / ref - 1)) < 1e-5                          # flat optimum: masses agree to ~sqrt(gap)


def test_brightness_exact():
    n = 200
    edges = np.linspace(3000.0, 10000.0, n + 1)
    M_a, M_b = smooth_spectrum(n, RNG), 0.5 * smooth_spectrum(n, RNG)
    F_t = 0.6 * M_a.sum()
    rho, info = solve(M_a, M_b, 0.5, F_t, edges, 0.02)
    assert info["converged"]
    assert abs(rho.sum() / F_t - 1) < 1e-10


def test_blackbody_path_is_free():
    """f_a, f_b black bodies with consistent brightness: the solution is the black body at T(alpha), action 0."""
    edges = np.arange(3000.0, 10000.0 + 1, 5.0)
    alpha, K = 0.48, 16
    times, hk = time_grid(alpha, K)
    M_a, M_b = 3.0 * bb.bin_masses(edges, 11000.0), 0.5 * bb.bin_masses(edges, 7000.0)
    T_alpha = (1 - alpha) * 11000.0 + alpha * 7000.0
    target = bb.bin_masses(edges, T_alpha)
    target *= np.exp((1 - alpha) * np.log(M_a.sum()) + alpha * np.log(M_b.sum())) / target.sum()
    ref = bb.reference(M_a, M_b, alpha, target.sum(), edges, times)
    assert abs(ref["T_a"] / 11000 - 1) < 1e-6 and abs(ref["T_b"] / 7000 - 1) < 1e-6
    rho, info = solve(M_a, M_b, alpha, target.sum(), edges, 0.03, ref["g_phys"], R=None, K=K)
    assert info["converged"]
    assert np.max(abs(rho / target - 1)) < 1e-5
    assert info["action"] < 1e-8 * (M_a.sum() + M_b.sum())


def test_fisher_rao_limit():
    """g_phys = 0, delta -> 0: transport is unaffordable and the result tends to the rescaled sqrt-mean."""
    n, alpha = 120, 0.5
    edges = np.linspace(3000.0, 10000.0, n + 1)
    M_a, M_b = smooth_spectrum(n, RNG), smooth_spectrum(n, RNG)
    F_t = 1.1 * M_a.sum()
    fr = ((1 - alpha) * np.sqrt(M_a) + alpha * np.sqrt(M_b)) ** 2
    fr *= F_t / fr.sum()
    errs = [np.max(abs(solve(M_a, M_b, alpha, F_t, edges, 1e-6, K=K)[0] / fr - 1)) for K in (8, 32)]
    assert errs[1] < errs[0] and errs[1] < 2e-3


def test_large_delta_transports():
    """g_phys = 0, equal masses, large delta: a shifted line moves (W2-like) instead of fading in place."""
    n = 300
    edges = np.exp(np.linspace(np.log(3000.0), np.log(10000.0), n + 1))
    x = np.arange(n)
    M_a = 0.05 + np.exp(-((x - 120) / 6.0) ** 2)
    M_b = 0.05 + np.exp(-((x - 160) / 6.0) ** 2)
    rho, info = solve(M_a, M_b, 0.5, M_a.sum(), edges, 10.0, K=16)
    assert info["converged"]
    w2 = 0.05 + np.exp(-((x - 140) / 6.0) ** 2)                        # the line moved half way
    lin = 0.5 * (M_a + M_b)
    assert np.abs(rho - w2).sum() < 0.3 * np.abs(lin - w2).sum()
