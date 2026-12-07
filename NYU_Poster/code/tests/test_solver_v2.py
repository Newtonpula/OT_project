"""Checks of the version 2 solver. Run from NYU_Poster/code:  python -m pytest -q tests/test_solver_v2.py"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blackbody as bb  # noqa: E402
from data import grid  # noqa: E402
from solver import inv_log_mean, no_transport, solve_v2, time_grid  # noqa: E402

RNG = np.random.default_rng(1)


def smooth_spectrum(n, rng):
    x = np.linspace(0, 1, n)
    out = 0.3 + 0.2 * x
    for _ in range(4):
        out += rng.uniform(0.2, 1.0) * np.exp(-((x - rng.uniform(0.1, 0.9)) / rng.uniform(0.03, 0.1)) ** 2)
    return out


def setup(n, alpha, K, F_scale=0.95, seed=0):
    rng = np.random.default_rng(seed)
    edges = np.linspace(3000.0, 10000.0, n + 1)
    M_a, M_b = smooth_spectrum(n, rng), 1.3 * smooth_spectrum(n, rng)
    F_t = F_scale * np.exp((1 - alpha) * np.log(M_a.sum()) + alpha * np.log(M_b.sum()))
    times, hk = time_grid(alpha, K)
    R = bb.reference(M_a, M_b, alpha, F_t, edges, times, T_a=9000.0, T_b=6500.0)["R"]
    return edges, M_a, M_b, F_t, times, hk, R


def action_v2(path, Q, edges, delta, R, times):
    """The discrete version 2 action written out with loops (independent of the solver's sparse operators)."""
    K, n = path.shape[0] - 1, path.shape[1]
    h, d = grid(edges)
    X, F = h.sum(), R.sum(1)
    total = 0.0
    for k in range(K):
        dt = times[k + 1] - times[k]
        Fbar = 0.5 * (F[k] + F[k + 1])
        for j in range(n):
            a, b = path[k, j], path[k + 1, j]
            Z = b - a + (Q[k, j] if j < n - 1 else 0.0) - (Q[k, j - 1] if j > 0 else 0.0)
            lam = (b - a) / (np.log(b) - np.log(a)) if abs(b / a - 1) > 1e-12 else a
            total += delta ** 2 * h[j] / X * (Z / lam - np.log(R[k + 1, j] / R[k, j])) ** 2 / dt
        for j in range(n - 1):
            mbar = 0.5 * (path[k] + path[k + 1])
            Mf = d[j] * 0.5 * (mbar[j] / h[j] + mbar[j + 1] / h[j + 1])
            total += (Q[k, j] * d[j]) ** 2 / (dt * Mf * Fbar)
    return total


@pytest.mark.parametrize("r", [1.0, 1 + 1e-9, 1 + 3e-4, 0.97, 1.08, 1.12, 0.5, 3.0])
def test_log_mean_derivatives(r):
    a, b = 0.7, 0.7 * r
    v = np.array(inv_log_mean(np.array([a]), np.array([b])))[:, 0]
    phi_exact = 1 / a if r == 1 else np.log(b / a) / (b - a)
    assert abs(v[0] / phi_exact - 1) < 1e-11                          # the direct formula loses digits near r = 1
    eps = 1e-5
    f = lambda a_, b_: np.array(inv_log_mean(np.array([a_]), np.array([b_])))[:, 0]  # noqa: E731
    da = (f(a + eps, b) - f(a - eps, b)) / (2 * eps)
    db = (f(a, b + eps) - f(a, b - eps)) / (2 * eps)
    assert np.allclose([da[0], db[0]], v[1:3], rtol=1e-7, atol=1e-9)
    assert np.allclose([da[1], db[1], db[2]], [v[3], v[4], v[5]], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("F_scale", [0.9, 1.05])
def test_no_transport_closed_form(F_scale):
    """The Lambert-W closed form equals an independent SLSQP minimization of the no-transport problem, and the
    solver tends to it as delta -> 0."""
    n, alpha, K = 30, 0.47, 4
    edges, M_a, M_b, F_t, times, hk, R = setup(n, alpha, K, F_scale)
    h, _ = grid(edges)
    nt = no_transport(M_a, M_b, alpha, F_t, R, h, times)
    v_a, v_b = np.log(M_a / R[0]), np.log(M_b / R[-1])
    cost = lambda v: np.sum(h * ((v - v_a) ** 2 / alpha + (v_b - v) ** 2 / (1 - alpha)))  # noqa: E731
    con = dict(type="eq", fun=lambda v: np.log(np.sum(R[hk] * np.exp(v)) / F_t))
    res = minimize(cost, (1 - alpha) * v_a + alpha * v_b, constraints=[con], method="SLSQP",
                   options=dict(ftol=1e-15, maxiter=500))
    assert np.max(abs(nt[hk] / (R[hk] * np.exp(res.x)) - 1)) < 1e-6
    assert abs(nt[hk].sum() / F_t - 1) < 1e-12
    rho, info = solve_v2(M_a, M_b, alpha, F_t, edges, 1e-7, R, K=K)
    assert info["converged"]
    assert np.max(abs(rho / nt[hk] - 1)) < 1e-6


def test_blackbody_path_is_free():
    edges = np.arange(3000.0, 10000.0 + 1, 5.0)
    alpha, K = 0.48, 8
    times, hk = time_grid(alpha, K)
    M_a, M_b = 3.0 * bb.bin_masses(edges, 11000.0), 0.5 * bb.bin_masses(edges, 7000.0)
    target = bb.bin_masses(edges, (1 - alpha) * 11000.0 + alpha * 7000.0)
    target *= np.exp((1 - alpha) * np.log(M_a.sum()) + alpha * np.log(M_b.sum())) / target.sum()
    ref = bb.reference(M_a, M_b, alpha, target.sum(), edges, times)
    rho, info = solve_v2(M_a, M_b, alpha, target.sum(), edges, 0.03, ref["R"], K=K)
    assert info["converged"]
    assert np.max(abs(rho / target - 1)) < 1e-6
    assert info["objective"] < 1e-14


@pytest.mark.parametrize("delta", [0.003, 0.01, 0.02])
def test_optimum(delta):
    """Exact brightness, the solver's action equals the loop formula, and no feasible random direction descends."""
    n, alpha, K = 25, 0.52, 4
    edges, M_a, M_b, F_t, times, hk, R = setup(n, alpha, K, 1.02, seed=3)
    rho, info = solve_v2(M_a, M_b, alpha, F_t, edges, delta, R, K=K)
    assert info["converged"]
    assert abs(rho.sum() / F_t - 1) < 1e-12
    A0 = action_v2(info["path"], info["Q"], edges, delta, R, times)
    assert abs(A0 / info["action"] - 1) < 1e-10
    rng = np.random.default_rng(0)
    for _ in range(20):
        dP = rng.normal(size=info["path"].shape) * info["path"]
        dP[0] = dP[-1] = 0
        dP[hk] -= dP[hk].sum() / n
        dQ = rng.normal(size=info["Q"].shape) * (abs(info["Q"]).mean() + 1e-3 * M_a.mean())
        for t in (1e-3, 1e-4):
            A1 = action_v2(info["path"] + t * dP, info["Q"] + t * dQ, edges, delta, R, times)
            assert A1 >= A0 * (1 - 1e-10)


def test_random_starts():
    """Different starting points reach the same minimum (checks for local minima on a small case)."""
    n, alpha, K, delta = 40, 0.5, 4, 0.02
    edges, M_a, M_b, F_t, times, hk, R = setup(n, alpha, K, 0.97, seed=5)
    ref, info0 = solve_v2(M_a, M_b, alpha, F_t, edges, delta, R, K=K)
    rng = np.random.default_rng(2)
    for _ in range(4):
        start = dict(path=info0["notransport"] * np.exp(rng.normal(scale=0.5, size=info0["path"].shape)),
                     Q=rng.normal(scale=0.2 * M_a.mean(), size=info0["Q"].shape))
        rho, info = solve_v2(M_a, M_b, alpha, F_t, edges, delta, R, K=K, start=start)
        assert info["converged"]
        assert abs(info["action"] / info0["action"] - 1) < 1e-9
        assert np.max(abs(rho / ref - 1)) < 1e-5


def test_large_delta_empties_cells():
    """Known property (agent.md): version 2 has no minimizer once transport is cheap. With the growth cost unweighted
    and the transport cost weighted by rho, emptying a cell by transport and refilling it later avoids its growth
    cost, so masses go to 0 instead of the line moving. Here the line never moves: at small delta it fades in place,
    at large delta a cell empties."""
    n, K = 300, 16
    edges = np.exp(np.linspace(np.log(3000.0), np.log(10000.0), n + 1))
    x = np.arange(n)
    M_a = 0.05 + np.exp(-((x - 120) / 6.0) ** 2)
    M_b = 0.05 + np.exp(-((x - 160) / 6.0) ** 2)
    R = np.full((K + 1, n), M_a.sum() / n)
    rho, info = solve_v2(M_a, M_b, 0.5, M_a.sum(), edges, 1.0, R, K=K)
    assert not info["converged"]
    assert info["path"].min() < 1e-8 * info["path"].mean()
