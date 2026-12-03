"""Least action on the WFR manifold with a potential: the inner (path) problem.

Given the two bracketing spectra f_a, f_b (bin masses on a uniform wavelength grid) and a gap T (days), find the
path rho(s), s in [0, 1], that minimizes

    S[rho] = int_0^1 [ K(rho, rho') + T^2 V(rho, s) ] ds,      rho(0) = f_a,  rho(1) = f_b,

where K is the dynamic WFR kinetic energy of `wfr/geodesic.py` (continuity with reaction, transport cost scaled
by width/length, length = WFR length scale) and V is a KL potential towards a reference path q(s):

    V(rho, s) = sum_j c_j(s) [ rho_j log(rho_j / q_j(s)) - rho_j + q_j(s) ]
              + c_F(s) [ F log(F / Q_F(s)) - F + Q_F(s) ],      F = sum_j rho_j,        >= 0, convex in rho.

The second (brightness) term pulls only the total flux towards a reference light curve Q_F; its Hessian is rank
one per node and is handled with the Woodbury identity on top of the sparse factorization.

(Rescaling time from days to s multiplies the kinetic part by 1/T and the potential by T, hence the T^2.)
K is jointly convex in (rho, flux) and V is convex in rho, so S has a unique minimizer: this is a true
least-action path (a minimum, not a saddle). With c = 0 it is the WFR geodesic.

Discretization: masses at the nodes `times` (any sorted grid with times[0] = 0, times[-1] = 1), face transfers
and eliminated reaction per step as in `constrained_geodesic`, action per step 0.5 num^2 / (dt den); the
potential is integrated with the trapezoid rule over the nodes (endpoint terms are constant and dropped).
Solved by damped Newton with exact sparse Hessians and a vanishing log barrier on the masses.
"""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve, splu


def least_action(left, right, times, width, length, *, gap=1.0, q=None, c=0.0, qF=None, cF=0.0,
                 bands=None, continuation=False):
    """Return (masses at every node of `times`, diagnostics).

    left, right  (n,) positive endpoint masses
    times        (K+1,) sorted node fractions in [0, 1], first 0 and last 1
    width        bin width (A); length = WFR length scale (A)
    gap          T in days (only the product T^2 c matters)
    q            (K+1, n) positive reference masses at the nodes (rows 0 and K are ignored); None means no potential
    c            scalar, (K+1,) or (K+1, n) non-negative potential weights at the nodes (per day^2)
    qF           (K+1,) positive reference totals at the nodes (brightness term); None means no brightness term
    cF           scalar or (K+1,) non-negative brightness weights (per day^2)
    bands        optional (R, target, node, weight): band fluxes R @ rho_node pulled to `target` (photometry known
                 at one node) by weight * sum_b KL(R_b rho | target_b); a large weight makes it a constraint
    """
    left, right = np.asarray(left, float), np.asarray(right, float)
    times = np.asarray(times, float)
    steps = times.size - 1
    if (
        left.ndim != 1 or left.shape != right.shape or left.size < 2 or steps < 2
        or times[0] != 0 or times[-1] != 1 or np.any(np.diff(times) <= 0)
        or min(width, length) <= 0 or min(left.min(), right.min()) <= 0
        or not np.isfinite([*left, *right]).all()
    ):
        raise ValueError("Need positive finite endpoints, a strictly increasing grid from 0 to 1, >= 2 steps")
    n = left.size
    dt = np.diff(times)
    scale = max(left.mean(), right.mean())
    # Potential at the interior nodes, in scaled mass units; trapezoid weights.
    if q is None:
        cw = np.zeros((steps - 1, n))
        logq = np.zeros((steps - 1, n))
        qs = np.zeros((steps - 1, n))
    else:
        q = np.asarray(q, float)
        if q.shape != (steps + 1, n) or np.any(~(q[1:-1] > 0)):
            raise ValueError("q must be (len(times), n) and positive at interior nodes")
        c = np.asarray(c, float)
        cfull = np.broadcast_to(c[:, None] if c.ndim == 1 else c, (steps + 1, n))
        if np.any(cfull < 0):
            raise ValueError("c must be non-negative")
        trap = 0.5 * (dt[:-1] + dt[1:])
        cw = gap**2 * trap[:, None] * cfull[1:-1]
        qs = q[1:-1] / scale
        logq = np.log(qs)
    cw, qs, logq = cw.ravel(), qs.ravel(), logq.ravel()
    if qF is None:
        cwF, qFs = np.zeros(steps - 1), np.ones(steps - 1)
    else:
        qF = np.asarray(qF, float)
        cF = np.broadcast_to(np.asarray(cF, float), (steps + 1,))
        if qF.shape != (steps + 1,) or np.any(~(qF[1:-1] > 0)) or np.any(cF < 0):
            raise ValueError("qF must be (len(times),) positive, cF non-negative")
        cwF = gap**2 * 0.5 * (dt[:-1] + dt[1:]) * cF[1:-1]
        qFs = qF[1:-1] / scale
    # Linear-functional KL terms sum_r lw_r KL(L_r m | lt_r): node totals (brightness) and band fluxes.
    U = sp.kron(sp.eye(steps - 1), np.ones((n, 1)), format="csc")   # node totals: F = U.T @ m
    L, lw, lt = [U.T.toarray()], [cwF], [qFs]
    if bands is not None:
        R, target, node, weight = bands
        R, target = np.atleast_2d(np.asarray(R, float)), np.asarray(target, float)
        if not 0 < node < steps or R.shape != (target.size, n) or np.any(R < 0) or np.any(target <= 0):
            raise ValueError("bands: interior node, R (n_bands, n) non-negative, positive targets")
        rows = np.zeros((R.shape[0], (steps - 1) * n))
        rows[:, (node - 1) * n:node * n] = R
        L.append(rows), lw.append(np.full(R.shape[0], float(weight))), lt.append(target / scale)
    L, lw, lt = np.vstack(L), np.concatenate(lw), np.concatenate(lt)
    keep = lw > 0
    L, lw, lt = L[keep], lw[keep], lt[keep]
    has_F = L.shape[0] > 0

    # Initial path: linear in mass (feasible, positive).
    path = (left[None] * (1 - times)[:, None] + right[None] * times[:, None]) / scale
    eye = sp.eye(n)
    divergence = sp.diags([1.0, -1.0], [0, -1], shape=(n, n - 1))
    face_mean = sp.diags([0.5, 0.5], [0, 1], shape=(n - 1, n))
    avg = sp.diags([0.5, 0.5], [0, 1], shape=(steps, steps + 1))
    diff = sp.diags([-1.0, 1.0], [0, 1], shape=(steps, steps + 1))
    w = sp.diags(1 / np.sqrt(dt))          # rows weighted so that the step action is 0.5 num^2 / (dt den)
    A = sp.bmat(
        [
            [sp.kron(w @ diff, eye), sp.kron(w, divergence)],
            [None, sp.kron(w, sp.eye(n - 1)) * (width / length)],
        ],
        format="csr",
    )
    B = sp.vstack([sp.kron(avg, eye), sp.kron(avg, face_mean)], format="csr")
    B = sp.hstack([B, sp.csr_matrix((B.shape[0], steps * (n - 1)))], format="csr")
    full = np.r_[path.ravel(), np.zeros(steps * (n - 1))]
    fixed = np.r_[0:n, steps * n:(steps + 1) * n]
    free = np.setdiff1d(np.arange(full.size), fixed)
    a0, b0 = A[:, fixed] @ full[fixed], B[:, fixed] @ full[fixed]
    A, B, x = A[:, free], B[:, free], full[free]
    n_mass = (steps - 1) * n
    transfer = A[:, n_mass:]
    inv_density = 1 / (B @ x + b0)
    normal = transfer.T @ transfer.multiply(inv_density[:, None])
    x[n_mass:] = spsolve(normal.tocsc(), -transfer.T @ ((A @ x + a0) * inv_density))

    def potential(m):
        F = L @ m
        return float(np.dot(cw, m * (np.log(m) - logq) - m + qs) + np.dot(lw, F * np.log(F / lt) - F + lt))

    barrier = 1e-5 if continuation else 1e-10
    rate = 1.0
    for iteration in range(250 if continuation else 80):
        m = x[:n_mass]
        num, den = A @ x + a0, B @ x + b0
        ratio = num / den
        value = 0.5 * np.dot(num, ratio) + potential(m) - barrier * np.log(m).sum()
        grad = A.T @ ratio - 0.5 * (B.T @ (ratio**2))
        F = L @ m
        grad[:n_mass] += cw * (np.log(m) - logq) - barrier / m + L.T @ (lw * np.log(F / lt))
        J = A - B.multiply(ratio[:, None])
        hess = J.T @ J.multiply((1 / den)[:, None])
        hess += sp.diags(np.r_[cw / m + barrier / m**2, np.zeros(x.size - n_mass)])
        if has_F:   # (H + W D W^T) d = -g, W = [L^T; 0], D = diag(lw / F): Woodbury on a sparse LU of H,
            #           plus one step of iterative refinement against the full operator
            dd = lw / F
            ok = np.arange(dd.size)
            lu = splu(hess.tocsc())
            W = np.zeros((x.size, dd.size))
            W[:n_mass] = L.T
            HiW = lu.solve(W)
            small = np.diag(1 / dd) + W.T @ HiW

            def solve(r):
                y = lu.solve(r)
                return y - HiW @ np.linalg.solve(small, W.T @ y)

            def apply(v):
                return hess @ v + W @ (dd[ok] * (W.T @ v))

            direction = solve(-grad)
            direction += solve(-grad - apply(direction))
        else:
            direction = spsolve(hess.tocsc(), -grad)
        slope = np.dot(grad, direction)
        # stop on a relative Newton decrement of 1e-11 (1e-13 is below roundoff once the brightness term is stiff)
        if -slope < 1e-11 * max(abs(value), 1e-8) or (rate < 1e-6 and -slope < 1e-9 * max(abs(value), 1e-8)):
            if barrier > 1.01e-10:
                barrier = max(1e-10, barrier * 0.01)
                continue
            break
        rate = 1.0
        while rate > 1e-12:
            trial = x + rate * direction
            tm = trial[:n_mass]
            if np.all(tm > 0):
                u, d = A @ trial + a0, B @ trial + b0
                if 0.5 * np.dot(u, u / d) + potential(tm) - barrier * np.log(tm).sum() <= value + 0.01 * rate * slope:
                    break
            rate *= 0.5
        else:
            if -slope < 1e-10 * max(abs(value), 1e-8):   # converged to roundoff for this barrier
                if barrier > 1.01e-10:
                    barrier = max(1e-10, barrier * 0.01)
                    continue
                break
            if not continuation:
                return least_action(left, right, times, width, length, gap=gap, q=q, c=c, qF=qF, cF=cF,
                                    bands=bands, continuation=True)
            raise RuntimeError(f"Least-action line search stalled: {iteration=} {value=} {slope=}")
        x = trial
    else:
        if not continuation:
            return least_action(left, right, times, width, length, gap=gap, q=q, c=c, qF=qF, cF=cF,
                                bands=bands, continuation=True)
        raise RuntimeError("Least-action Newton solve did not converge")
    full[free] = x
    path = full[:(steps + 1) * n].reshape(steps + 1, n) * scale
    num, den = A @ x + a0, B @ x + b0
    reaction = num[:steps * n].reshape(steps, n) * np.sqrt(dt)[:, None] * scale
    residual = np.diff(path.sum(axis=1)) - reaction.sum(axis=1)
    return path, dict(
        iterations=iteration,
        kinetic=float(0.5 * np.dot(num, num / den)) * scale,
        potential=potential(x[:n_mass]) * scale,
        relative_balance_error=float(np.max(abs(residual)) / path.sum(axis=1).max()),
    )


def grid(alpha, steps=8):
    """Node fractions with a node exactly at alpha: steps//2 uniform steps on [0, alpha], the rest on [alpha, 1]."""
    m = steps // 2
    return np.r_[np.linspace(0, alpha, m + 1), np.linspace(alpha, 1, steps - m + 1)[1:]], m
