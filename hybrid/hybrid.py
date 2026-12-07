"""The hybrid interpolation of supernova spectra: the continuum by the geometric mean, the line pattern warped.

**Inputs.** Two given spectra f_a and f_b, the weight alpha of the hidden time, and the hidden spectrum's brightness F.

**Method.**
1. Each given spectrum is split as log f = log C + p.
   - C, the continuum, is log f smoothed by a Gaussian of SIG_CONT km/s in log lambda.
   - p, the line pattern, is what remains; a trough is a dip in p.
2. A smooth shift field s(x) is fitted so that the two line patterns line up. Here x = log lambda, s is in km/s, and s
   is defined at the hidden time:
       min_s  mean_u w [p_b(u + (1-a) s) - p_a(u - a s)]^2 + mu mean (diff s / s0)^2 + nu mean (s / s0)^2.
   - s is piecewise linear on knots every KNOT km/s, with s0 = S0.
   - The fit goes coarse to fine (p smoothed by LEVELS) and uses L-BFGS-B.
   - Sign 'both' allows |s| <= SMAX. Sign 'red' allows 0 <= s <= SMAX: the troughs move to longer wavelengths as
     the ejecta slow down.
3. The prediction is the geometric mean of the two warped spectra, rescaled to F:
       log f_t = (1-a) log C_a + a log C_b + (1-a) p_a(x - a s) + a p_b(x + (1-a) s).
With s = 0 this is exactly the geometric mean (in effect the paper's "OT"), whatever the continuum.

Only numpy and scipy are needed. run.py evaluates the method and chose DEFAULT.

    from hybrid import predict, DEFAULT
    f_hat, shift = predict(wave, f_a, f_b, alpha, F)       # wave in A; f_a, f_b > 0 on the same bins
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

C_KMS = 299792.458
SIG_CONT = 15000.0              # km/s, continuum smoothing
KNOT, S0, SMAX = 1500.0, 1000.0, 8000.0
LEVELS = (3000.0, 1500.0, 0.0)  # km/s, coarse to fine
DEFAULT = dict(mu=0.1, nu=1e-3, sign="red")   # chosen on the T1 development models (run.py, results/settings.json)


def split(x, u, logf):
    """log continuum and line pattern on the native grid x; u is a uniform grid in log lambda."""
    logc = np.interp(x, u, gaussian_filter1d(np.interp(u, x, logf), SIG_CONT / C_KMS / (u[1] - u[0]), mode="reflect"))
    return logc, logf - logc


def register(pa, pb, u, alpha, mu, nu, sign):
    """Shift field s (km/s) at the knots u_k that lines up the line patterns pa, pb (both sampled on uniform u)."""
    du = u[1] - u[0]
    step = max(1, int(round(KNOT / C_KMS / du)))
    kidx = np.r_[np.arange(0, len(u) - 1, step), len(u) - 1]
    hat = np.zeros((len(u), len(kidx)))                  # piecewise-linear interpolation from the knots
    for j in range(len(kidx) - 1):
        lo, hi = kidx[j], kidx[j + 1]
        t = (np.arange(lo, hi + 1) - lo) / (hi - lo)
        hat[lo:hi + 1, j] = 1 - t
        hat[lo:hi + 1, j + 1] = t
    edge = SMAX / C_KMS                                    # ignore points whose shifted position can leave the grid
    w = (((u - u[0]) > edge) & ((u[-1] - u) > edge)).astype(float)
    w /= w.sum()
    bounds = [(0.0 if sign == "red" else -SMAX / S0, SMAX / S0)] * len(kidx)
    z = np.zeros(len(kidx))                                # shift in units of S0, so the gradient is O(1)
    for sig in LEVELS:
        qa, qb = (gaussian_filter1d(q, sig / C_KMS / du, mode="reflect") if sig else q for q in (pa, pb))
        sa, sb = CubicSpline(u, qa), CubicSpline(u, qb)

        def objective(zk):
            s = S0 * (hat @ zk) / C_KMS
            xa, xb = np.clip(u - alpha * s, u[0], u[-1]), np.clip(u + (1 - alpha) * s, u[0], u[-1])
            r = sb(xb) - sa(xa)
            drdz = S0 * ((1 - alpha) * sb(xb, 1) + alpha * sa(xa, 1)) / C_KMS
            d = np.diff(zk)
            value = (w * r * r).sum() + mu * (d * d).mean() + nu * (zk * zk).mean()
            grad = hat.T @ (2 * w * r * drdz) + nu * 2 * zk / len(zk)
            grad[:-1] -= mu * 2 * d / len(d)
            grad[1:] += mu * 2 * d / len(d)
            return value, grad

        z = minimize(objective, z, jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=1000, ftol=1e-13, gtol=1e-11)).x
    return u[kidx], S0 * z


def warp(wave, fa, fb, alpha, mu, nu, sign):
    """The two given spectra, each warped to the hidden time (continuum kept in place), and the shift field (km/s)."""
    x = np.log(wave)
    u = np.linspace(x[0], x[-1], len(x))
    lca, pa = split(x, u, np.log(fa))
    lcb, pb = split(x, u, np.log(fb))
    uk, sk = register(np.interp(u, x, pa), np.interp(u, x, pb), u, alpha, mu, nu, sign)
    s = np.interp(x, uk, sk)
    left = np.exp(lca + np.interp(np.clip(x - alpha * s / C_KMS, x[0], x[-1]), x, pa))
    right = np.exp(lcb + np.interp(np.clip(x + (1 - alpha) * s / C_KMS, x[0], x[-1]), x, pb))
    return left, right, s


def predict(wave, fa, fb, alpha, F, setting=None):
    """The hybrid estimate of the hidden spectrum (rescaled to F) and the fitted shift field s (km/s, per bin)."""
    left, right, s = warp(wave, fa, fb, alpha, **(setting or DEFAULT))
    g = left ** (1 - alpha) * right ** alpha
    return g * (F / g.sum()), s
