"""Magnitude WFR: dynamic unbalanced OT in the log-flux (magnitude) geometry, brightness imposed at the hidden time.

A path of spectra rho_s, s in [0, 1], from f_a to f_b. Flux moves in wavelength with velocity v and grows or fades
with log-growth rate g:  d_s rho + d_x(rho v) = g rho.  Action (scale-invariant: every bin counts the same, as in
Eq. 4, whatever its flux):
    A = int_0^1 [ sum_bins 1/2 g^2  +  sum_faces 1/2 (v / ell)^2 ] ds,
with the total brightness at the hidden fraction alpha imposed: sum_j rho_alpha^j = F.
Without transport (ell -> 0) each bin's log flux is linear on [0, alpha] and [alpha, 1] and the path is the geometric
mean corrected for the brightness constraint (duot/e1_growth.log_constrained).

Discretization: K time steps (node K/2 exactly at alpha), unknowns y = log masses at interior nodes and transfers
phi[k, j] (mass moved from bin j to j+1 in step k; closed ends). Per step and bin
    g dt = (y[k+1] - y[k]) + (phi[k, j] - phi[k, j-1]) / mbar[k, j],     mbar = arithmetic step mean of the masses,
    v dt = phi[k, j] * dx_j / mface[k, j],                               mface = mean of the two adjacent mbar,
and the step action is (1/2dt) [sum (g dt)^2 + sum (v dt / ell)^2]. dx_j = distance between bin centres, either in
Angstrom ('wave') or in km/s of Doppler velocity ('doppler', c * ln(lambda_{j+1} / lambda_j)); ell in the same unit.
The constraint is built in: y at the alpha node = w + log F - logsumexp(w). Solved with L-BFGS (torch, float64) from
the no-transport solution; transport only lowers the action from there.
"""
import numpy as np
import torch

C_KMS = 299792.458


def node_grid(alpha, steps=8):
    m = steps // 2
    return np.r_[np.linspace(0, alpha, m + 1), np.linspace(alpha, 1, steps - m + 1)[1:]], m


def log_path(left, right, times, k_alpha, mid):
    """Piecewise log-linear path through log(mid) at node k_alpha (the no-transport optimum when mid solves E1)."""
    la, lb, lm = np.log(left), np.log(right), np.log(mid)
    ta = times[k_alpha]
    out = []
    for t in times:
        out.append(la + (lm - la) * t / ta if t <= ta else lm + (lb - lm) * (t - ta) / (1 - ta))
    return np.array(out)


def solve(left, right, alpha, total, wave, ell, *, ground="doppler", steps=8, mid=None, max_iter=500, tol=1e-10):
    """Return (spectrum at alpha, info). mid = starting alpha-node spectrum (default: geometric mean rescaled)."""
    times, k = node_grid(alpha, steps)
    dt = torch.tensor(np.diff(times))
    if mid is None:
        g = left ** (1 - alpha) * right ** alpha
        mid = g * total / g.sum()
    y0 = log_path(left, right, times, k, mid)
    dx = (C_KMS * np.diff(np.log(wave))) if ground == "doppler" else np.diff(wave)
    dx = torch.tensor(dx)
    n = left.size
    ya, yb = torch.tensor(y0[0]), torch.tensor(y0[-1])
    logF = float(np.log(total))
    interior = torch.tensor(np.delete(y0[1:-1], k - 1, axis=0), requires_grad=True)   # nodes except alpha
    w = torch.tensor(y0[k].copy(), requires_grad=True)
    phi = torch.zeros(steps, n - 1, dtype=torch.float64, requires_grad=True)
    params = [interior, w, phi] if ell > 0 else [interior, w]

    def action():
        ym = w + logF - torch.logsumexp(w, 0)
        rows = list(interior[: k - 1]) + [ym] + list(interior[k - 1:])
        y = torch.stack([ya] + rows + [yb])
        m = torch.exp(y)
        mbar = 0.5 * (m[1:] + m[:-1])
        dy = y[1:] - y[:-1]
        if ell > 0:
            pad = torch.nn.functional.pad(phi, (1, 1))
            div = pad[:, 1:] - pad[:, :-1]
            gdt = dy + div / mbar
            mface = 0.5 * (mbar[:, 1:] + mbar[:, :-1])
            vdt = phi * dx / mface
            return 0.5 * ((gdt ** 2).sum(1) / dt).sum() + 0.5 * (((vdt / ell) ** 2).sum(1) / dt).sum()
        return 0.5 * ((dy ** 2).sum(1) / dt).sum()

    opt = torch.optim.LBFGS(params, lr=1, max_iter=max_iter, tolerance_grad=tol, tolerance_change=1e-14,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        a = action()
        a.backward()
        return a

    start = float(action())
    opt.step(closure)
    with torch.no_grad():
        final = float(action())
        ym = w + logF - torch.logsumexp(w, 0)
        vmax = 0.0
        if ell > 0:
            m = torch.exp(torch.stack([ya] + list(interior[: k - 1]) + [ym] + list(interior[k - 1:]) + [yb]))
            mbar = 0.5 * (m[1:] + m[:-1])
            mface = 0.5 * (mbar[:, 1:] + mbar[:, :-1])
            vmax = float((phi * dx / mface / dt[:, None]).abs().max())
    state = opt.state[opt._params[0]]
    return torch.exp(ym).numpy(), dict(action0=start, action=final, n_iter=int(state.get("n_iter", 0)),
                                       max_velocity=vmax)
