"""Version 3: physically informed unbalanced barycenter (poster block "Physically Informed Unbalanced Barycenter").

    f_t = argmin_{f >= 0, sum f = F_t}  (1 - alpha) U_tau(R_{a->t} f_a, f) + alpha U_tau(R_{b->t} f_b, f)

    U_tau(p, q) = inf_{gamma >= 0} <C, gamma> + KL_tau(gamma 1 | p) + KL_tau(gamma^T 1 | q),
    C_ij = (ln lambda_i - ln lambda_j)^2,   KL_tau(p | q) = sum_j tau_j (p_j ln(p_j / q_j) - p_j + q_j),
    tau_j = sigma_omega^2 / (sigma_logT^2 |d ln Btilde_j / d ln T (T_t)|^2 + sigma_0^2),
    R_{r->t} = (F_t / F_r) Btilde(T_t) / Btilde(T_r),   T_t = (1 - alpha) T_a + alpha T_b.

Spectra are bin masses (5 A bins, 3000-10000 A), so the integrals are sums over bins. The scales sigma_* are per SN
type, from the dev models (prior.py --version v3, results/prior_v3.json).

Solver: entropic regularization eps * sum gamma (ln gamma - 1), annealed down to EPS_MIN, in the log domain on a
banded cost (|ln lambda_i - ln lambda_j| <= BAND_SIGMAS * sqrt(max tau)). Each sweep updates the potentials of both
couplings (unbalanced Sinkhorn, exponent tau / (tau + eps) per bin), then f in closed form:
    f_j = tau_j m_j / (tau_j + mu),   m = sum_k w_k (gamma_k^T 1),   mu such that sum f = F_t,
the exact minimizer over f of the objective at fixed couplings with the brightness constraint. The problem is
solved on masses divided by F_t (the objective without entropy is 1-homogeneous) and rescaled at the end.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

import blackbody as bb

EPS_MIN = 1e-7                 # entropic blur sqrt(eps) = 3e-4 in ln lambda, below one 5 A bin (5e-4 at 10000 A)
EPS_FACTOR = 3.0               # annealing: eps_k = EPS_MIN * EPS_FACTOR^k, starting near max(tau)
BAND_SIGMAS = 4.0
TOL, MAX_SWEEPS = 1e-7, 20000  # stop a stage when max |d ln f| < TOL (per sweep); cap per stage


class Band:
    """Banded log-kernel of C on a 1D grid x (sorted): row i holds columns i - B .. i + B."""

    def __init__(self, x, width):
        n = len(x)
        dx_min = np.min(np.diff(x))
        self.B = B = min(n - 1, int(np.ceil(width / dx_min)))
        off = np.arange(-B, B + 1)
        j = np.arange(n)[:, None] + off[None, :]
        self.valid = (j >= 0) & (j < n)
        self.j = np.clip(j, 0, n - 1)
        C = (x[:, None] - x[self.j]) ** 2
        self.C = np.where(self.valid & (np.abs(x[:, None] - x[self.j]) <= width), C, np.inf)

    def lse(self, logv, eps):
        """ln sum_j exp(-C_ij / eps + logv_j) for each row i; logv (..., n). C is symmetric, so this also gives the
        column sums ln sum_i exp(-C_ij / eps + logv_i)."""
        return logsumexp(-self.C / eps + logv[..., self.j], axis=-1)


def solve_mu(tau, m, F):
    """mu with sum tau m / (tau + mu) = F, mu > -min tau."""
    g = lambda mu: float(np.sum(tau * m / (tau + mu)) - F)
    lo = -tau.min() * (1 - 1e-12)
    if g(lo) <= 0:                                             # m nearly vanishes away from the smallest tau
        lo = -tau.min() + 1e-300
    hi = max(1.0, tau.max()) * m.sum() / F + 1.0
    while g(hi) > 0:
        hi *= 10
    return brentq(g, lo, hi, xtol=1e-15 * max(1.0, abs(hi)), rtol=1e-14, maxiter=500)


def barycenter(p, w, tau, x, F, eps_min=EPS_MIN, band=None, tol=TOL, max_sweeps=MAX_SWEEPS, return_info=False):
    """Brightness-constrained unbalanced barycenter of the rows of p (k, n) with weights w (k,), per-bin tau (n,),
    grid x = ln lambda (n,) and brightness F. Returns f (n,) with sum f = F (and an info dict)."""
    p, w, tau, x = (np.asarray(v, float) for v in (p, w, tau, x))
    scale = F
    p = p / scale
    if band is None:
        band = Band(x, BAND_SIGMAS * np.sqrt(tau.max()))
    logp = np.log(p)
    f = np.exp(w @ np.log(p))                                  # start: geometric mean, unit brightness
    f /= f.sum()
    phi = np.zeros_like(p)                                     # phi / eps and psi / eps are the scalings' logs
    psi = np.zeros_like(p)
    n_stage = max(1, int(np.ceil(np.log(max(tau.max(), eps_min) / eps_min) / np.log(EPS_FACTOR))) + 1)
    epss = eps_min * EPS_FACTOR ** np.arange(n_stage)[::-1]
    sweeps, converged, mu = 0, True, 0.0
    for eps in epss:
        lam = tau / (tau + eps)                                # exponent of the unbalanced Sinkhorn updates
        ok = False
        for it in range(max_sweeps):
            a = lam * (logp - band.lse(psi / eps, eps))        # a = phi / eps
            phi = eps * a
            S2 = band.lse(phi / eps, eps)
            b = lam * (np.log(f) - S2)                         # b = psi / eps
            psi = eps * b
            m = w @ np.exp(b + S2)                             # weighted second marginals
            mu = solve_mu(tau, m, 1.0)
            f_new = tau * m / (tau + mu)
            change = np.max(np.abs(np.log(f_new) - np.log(f)))
            f = f_new
            sweeps += 1
            if change < tol:
                ok = True
                break
        converged = ok
    f = f * scale
    if not return_info:
        return f
    S1 = band.lse(psi / epss[-1], epss[-1])
    g1 = np.exp(phi / epss[-1] + S1)                           # first marginals
    S2 = band.lse(phi / epss[-1], epss[-1])
    g2 = np.exp(psi / epss[-1] + S2)
    return f, dict(converged=converged, sweeps=sweeps, mu=mu, band=band.B, last_change=change,
                   marg1=g1 * scale, marg2=g2 * scale, eps=epss[-1])


def tau_of(edges, T_t, sig):
    """Per-bin reaction weight tau_j for the scales sig = dict(sigma_omega, sigma_logT, sigma_0)."""
    D = bb.dlog_normalized(edges, T_t)
    return sig["sigma_omega"] ** 2 / (sig["sigma_logT"] ** 2 * D ** 2 + sig["sigma_0"] ** 2)


def predict(M_a, M_b, alpha, F_t, edges, sig, T_a=None, T_b=None, return_info=False, **kw):
    """Version 3 prediction of the hidden spectrum (bin masses summing to F_t)."""
    if T_a is None:
        T_a = bb.fit_temperature(M_a, edges)[0]
    if T_b is None:
        T_b = bb.fit_temperature(M_b, edges)[0]
    T_t = (1 - alpha) * T_a + alpha * T_b
    p = np.stack([bb.correction(edges, T_a, T_t, M_a.sum(), F_t) * M_a,
                  bb.correction(edges, T_b, T_t, M_b.sum(), F_t) * M_b])
    tau = tau_of(edges, T_t, sig)
    x = np.log(0.5 * (np.asarray(edges[1:]) + np.asarray(edges[:-1])))
    out = barycenter(p, np.array([1 - alpha, alpha]), tau, x, F_t, return_info=return_info, **kw)
    if return_info:
        f, info = out
        info.update(T_a=T_a, T_b=T_b, T_t=T_t, tau=tau, p=p)
        return f, info
    return out
