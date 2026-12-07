"""The black-body reference path and the growth rate g_phys of the action (poster, Eq. 3; decision D2).

1. T_a, T_b: least-squares fit of S * B_lambda(T) to log f_a, log f_b over the window (S in closed form, T by a
   bounded 1D search in log T).
2. T(s) = (1 - s) T_a + s T_b on s in [0, 1].
3. S(s) such that the black body has the known brightness: sum_j S(s) Bbar_j(T(s)) dlambda_j = F(s), with log F
   piecewise linear in s through F_a (s = 0), F_t (s = alpha) and F_b (s = 1).
4. g_phys = d/ds log[S(s) B_lambda(T(s))]. On the time grid we use its discrete form at the middle of step k,
       g_phys[k, j] = (R[k+1, j] - R[k, j]) / (dt_k * (R[k+1, j] + R[k, j]) / 2),   R = reference path masses,
   which is a second-order approximation of the derivative and makes the discrete black-body path cost exactly 0
   (its created mass Z = R[k+1] - R[k] equals dt g_phys Rbar).

rho = lambda f differs from f by a time-independent factor, so g_phys is the same for rho and for f.
"""
import numpy as np
from scipy.optimize import minimize_scalar

import data  # noqa: F401  (puts replicate_paper_results on sys.path)
from snprep.blackbody import planck_bin_mean

T_BOUNDS = (1500.0, 60000.0)


def bin_masses(edges, T):
    """Black-body bin masses Bbar_j(T) * dlambda_j, shape T.shape + (n,)."""
    edges = np.asarray(edges, float)
    return planck_bin_mean(edges, np.asarray(T, float)) * np.diff(edges)


def fit_temperature(mass, edges):
    """Least-squares fit of log(mass) by log(S * B(T) * dlambda). Returns (T, S, rms residual in ln)."""
    y = np.log(np.asarray(mass, float))

    def resid(logT):
        r = y - np.log(bin_masses(edges, np.exp(logT)))
        return r - r.mean()

    res = minimize_scalar(lambda lt: float(np.sum(resid(lt) ** 2)), bounds=np.log(T_BOUNDS), method="bounded",
                          options=dict(xatol=1e-12))
    T = float(np.exp(res.x))
    S = float(np.exp(np.mean(y - np.log(bin_masses(edges, T)))))
    return T, S, float(np.sqrt(np.mean(resid(res.x) ** 2)))


def brightness_path(times, alpha, F_a, F_t, F_b):
    """F(s) with log F piecewise linear through (0, F_a), (alpha, F_t), (1, F_b)."""
    s = np.asarray(times, float)
    if F_t is None:                                                   # no hidden brightness: log-linear a -> b
        return np.exp((1 - s) * np.log(F_a) + s * np.log(F_b))
    return np.exp(np.interp(s, [0.0, alpha, 1.0], np.log([F_a, F_t, F_b])))


def reference(M_a, M_b, alpha, F_t, edges, times, T_a=None, T_b=None):
    """Black-body reference path and g_phys on the time grid.

    Returns dict(R (K+1, n) masses with sum R[k] = F(s_k), g_phys (K, n), T (K+1,), T_a, T_b).
    T_a, T_b are fitted to M_a, M_b unless given.
    """
    if T_a is None:
        T_a = fit_temperature(M_a, edges)[0]
    if T_b is None:
        T_b = fit_temperature(M_b, edges)[0]
    times = np.asarray(times, float)
    T = (1 - times) * T_a + times * T_b
    B = bin_masses(edges, T)                                          # (K+1, n)
    F = brightness_path(times, alpha, M_a.sum(), F_t, M_b.sum())
    R = B * (F / B.sum(1))[:, None]
    dt = np.diff(times)
    g = (R[1:] - R[:-1]) / (dt[:, None] * 0.5 * (R[1:] + R[:-1]))
    return dict(R=R, g_phys=g, T=T, T_a=T_a, T_b=T_b)


# --- Version 3 (physically informed unbalanced barycenter) -------------------------------------------------------

def normalized(edges, T):
    """Btilde: black-body bin masses divided by their sum over the window, shape T.shape + (n,)."""
    B = bin_masses(edges, T)
    return B / B.sum(-1, keepdims=True)


def dlog_normalized(edges, T, h=1e-4):
    """d log Btilde_j / d log T at T (central difference in log T; Btilde is smooth in T)."""
    T = float(T)
    return (np.log(normalized(edges, T * np.exp(h))) - np.log(normalized(edges, T * np.exp(-h)))) / (2 * h)


def correction(edges, T_r, T_t, F_r, F_t):
    """R_{r->t} = (F_t / F_r) Btilde(T_t) / Btilde(T_r), per bin."""
    return (F_t / F_r) * normalized(edges, T_t) / normalized(edges, T_r)
