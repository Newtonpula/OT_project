"""Least-action path of the poster's method: unbalanced transport in x = log(lambda/lambda_0) with a black-body
growth term and the brightness imposed at the hidden time (poster, Eqs. 2-5; decisions D1, D4-D6).

Continuous problem (s in [0, 1] rescaled to the gap, rho = lambda f):
    min  int_0^1 int ( w^2 + delta^2 (g - g_phys)^2 ) rho dx ds
    s.t. d_s rho + d_x(w rho) = g rho,  rho_0 = f_a,  rho_1 = f_b,  zero flux at both window edges,
         int rho_alpha dx = F_t.
With momentum m = w rho and source z = g rho every term is (linear)^2 / rho, jointly convex, and the constraints are
linear, so the minimizer is unique for delta > 0.

Discretization (finite volume on the native bins). Cells j = 0..n-1 have widths h_j in x and centre distances d_j.
Time nodes s_0 = 0 < ... < s_K = 1 with K/2 equal steps on [0, alpha] and K/2 on [alpha, 1]. Unknowns: cell masses
M[k, j] at the interior nodes and the mass Q[k, j] moved from cell j to j+1 during step k (zero through the edges).
Exact mass balance in each step defines the created mass Z[k, j] = M[k+1, j] - M[k, j] + Q[k, j] - Q[k, j-1], and
    action = sum_k [ sum_faces (Q d)^2 / (dt Mf)  +  delta^2 sum_cells (Z - dt g_phys Mbar)^2 / (dt Mbar) ],
Mbar = (M[k] + M[k+1]) / 2, Mf = d_j (Mbar_j / h_j + Mbar_{j+1} / h_{j+1}) / 2 (the face density times d).
The solver minimizes action / delta^2 = sum (Q d / delta)^2 / (dt Mf) + sum (Z - dt g_phys Mbar)^2 / (dt Mbar)
(masses and transfers divided by a common scale).
Each term is u^2 / D with u, D linear in the unknowns. Newton's method with a log barrier on the masses (barrier
weight continuation); the brightness sum M[K/2] = F_t is an equality row of every Newton step, so every iterate
satisfies it exactly.
"""
import numpy as np
from scipy import sparse as sp
from scipy.linalg import cho_solve_banded, cholesky_banded


def time_grid(alpha, K=16):
    """Node times on [0, 1] with node K // 2 exactly at alpha."""
    h = K // 2
    return np.r_[np.linspace(0, alpha, h + 1), np.linspace(alpha, 1, K - h + 1)[1:]], h


def _operators(h, d, dt, delta, g_phys):
    """Sparse maps x_full = [M (K+1)n, Q K(n-1)] -> numerators u and denominators D of the action terms."""
    n, K = len(h), len(dt)
    eye = sp.identity(n, format="csr")
    rs = sp.diags(1 / np.sqrt(dt))
    diff = sp.diags([-1.0, 1.0], [0, 1], shape=(K, K + 1))
    avg = sp.diags([0.5, 0.5], [0, 1], shape=(K, K + 1))
    out = sp.diags([1.0, -1.0], [0, -1], shape=(n, n - 1))            # net outflow of each cell
    face = sp.diags(d) @ sp.diags([0.5, 0.5], [0, 1], shape=(n - 1, n)) @ sp.diags(1 / h)
    gm = sp.diags((g_phys * dt[:, None]).ravel())                       # dt g_phys, per (step, cell)
    Mbar = sp.kron(avg, eye)
    # growth: (Z - dt g Mbar) / sqrt(dt), Z = diff M + out Q;  transport: Q (d / delta) / sqrt(dt)
    u_grow_M = sp.kron(rs, eye) @ (sp.kron(diff, eye) - gm @ Mbar)
    u_grow_W = sp.kron(rs, out)
    u_kin_W = sp.kron(rs, sp.diags(d / delta))
    A = sp.bmat([[u_grow_M, u_grow_W], [None, u_kin_W]], format="csr")
    zeros = sp.csr_matrix((Mbar.shape[0] + K * (n - 1), K * (n - 1)))
    B = sp.hstack([sp.vstack([Mbar, sp.kron(avg, face)]), zeros], format="csr")
    return A, B


def _cell_major(n, K):
    """Permutation of the free unknowns [M (K-1)n, W K(n-1)] that groups them by cell: the Hessian becomes banded."""
    n_M = (K - 1) * n
    out = []
    for j in range(n):
        out.extend((k - 1) * n + j for k in range(1, K))
        if j < n - 1:
            out.extend(n_M + k * (n - 1) + j for k in range(K))
    return np.array(out)


class BandedSPD:
    """Cholesky factorization of a sparse SPD matrix that is banded after the permutation `perm`."""

    def __init__(self, H, perm):
        Hp = H.tocsr()[perm][:, perm].todia()
        bw = int(Hp.offsets.max())
        ab = np.zeros((bw + 1, Hp.shape[0]))
        for off, row in zip(Hp.offsets, Hp.data):
            if off >= 0:
                ab[bw - off] += row                       # dia: data[k, j] = H[j - off, j]
        self.perm, self.shift = perm, 0.0
        diag = ab[bw].copy()
        for rel in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):       # H is PSD but can be near-singular: tiny diagonal shift
            try:
                ab[bw] = diag * (1 + rel)
                self.cb, self.shift = cholesky_banded(ab, lower=False), rel
                return
            except np.linalg.LinAlgError:
                continue
        raise np.linalg.LinAlgError("Hessian not positive definite even with a 1e-6 diagonal shift")

    def solve(self, b):
        out = np.empty_like(b)
        out[self.perm] = cho_solve_banded((self.cb, False), b[self.perm])
        return out


def initial_path(M_a, M_b, alpha, F_t, times, R=None):
    """R times the geometric path of M / R (R = 1 if None), rescaled smoothly to have brightness F_t at alpha."""
    if R is None:
        R = np.ones((len(times), M_a.size))
    s = times[:, None]
    path = R * (M_a / R[0]) ** (1 - s) * (M_b / R[-1]) ** s
    if F_t is not None:
        h = int(np.argmin(abs(times - alpha)))
        c = np.log(F_t / path[h].sum())
        path *= np.exp(c * np.interp(times, [0, alpha, 1], [0, 1, 0]))[:, None]
    return path


def solve(M_a, M_b, alpha, F_t, edges, delta, g_phys=None, R=None, K=16, tol=1e-10, max_iter=300, start=None, mu_start=0.0,
          verbose=False):
    """Least-action path from M_a to M_b with sum M_alpha = F_t (F_t=None: no brightness constraint).

    M_a, M_b   (n,) positive bin masses on the cells with wavelength `edges` (n+1,)
    delta      transport-vs-growth coefficient (> 0), in units of x = ln(lambda)
    g_phys     (K, n) growth rate per step and cell (None: 0)
    R          (K+1, n) reference path used only for the starting point (None: plain geometric path)
    start      warm start: the info of an earlier solve of the same triplet (its path and Q), e.g. at another delta
    mu_start   log10 of the first barrier weight relative to the start's action per mass (0 cold; ~-4 warm)
    Returns (M_alpha, info): info = action, iterations, converged, path (K+1, n), Q (K, n-1), times, decrement.
    """
    from data import grid
    M_a, M_b = np.asarray(M_a, float), np.asarray(M_b, float)
    n = M_a.size
    times, hk = time_grid(alpha, K)
    dt = np.diff(times)
    h, d = grid(edges)
    g = np.zeros((K, n)) if g_phys is None else np.asarray(g_phys, float)
    scale = 0.5 * (M_a.mean() + M_b.mean())
    A, B = _operators(h, d, dt, delta, g)
    n_W = K * (n - 1)
    if start is None:
        full = np.r_[initial_path(M_a, M_b, alpha, F_t, times, R).ravel() / scale, np.zeros(n_W)]
    else:
        full = np.r_[start["path"].ravel(), start["Q"].ravel()] / scale
        full[:n], full[K * n:(K + 1) * n] = M_a / scale, M_b / scale
    fixed = np.r_[0:n, K * n:(K + 1) * n]
    free = np.setdiff1d(np.arange(full.size), fixed)
    a0, b0 = A[:, fixed] @ full[fixed], B[:, fixed] @ full[fixed]
    A, B, x = A[:, free].tocsr(), B[:, free].tocsr(), full[free]
    BT = B.T.tocsr()
    n_M = (K - 1) * n
    perm = _cell_major(n, K)
    c = np.zeros(x.size)
    if F_t is not None:
        c[(hk - 1) * n:hk * n] = 1.0

    def parts(x):
        u, D = A @ x + a0, B @ x + b0
        return u, D, u / D

    def merit(x, mu):
        if np.any(x[:n_M] <= 0):
            return np.inf
        u, D, r = parts(x)
        if np.any(D <= 0):
            return np.inf
        return float(u @ r) - mu * np.log(x[:n_M]).sum()

    it, converged, decrement = 0, False, np.nan
    obj0 = float(parts(x)[0] @ parts(x)[2])
    for mu in obj0 * 10.0 ** np.arange(mu_start, -15.0, -1.0) / n_M:  # barrier continuation (central path)
        converged = False
        for _ in range(max_iter):
            it += 1
            u, D, r = parts(x)
            grad = 2 * (A.T @ r) - BT @ (r * r)
            grad[:n_M] -= mu / x[:n_M]
            J = (A - sp.diags(r) @ B).tocsr()
            H = 2 * (J.T @ sp.diags(1 / D) @ J)
            H = (H + sp.diags(np.r_[mu / x[:n_M] ** 2, np.zeros(n_W)])).tocsc()
            lu = BandedSPD(H, perm)
            step = -lu.solve(grad)
            if F_t is not None:                                          # project on {c . step = 0}
                y = lu.solve(c)
                step -= y * (c @ step) / (c @ y)
            decrement = float(-grad @ step)
            f0 = merit(x, mu)
            if decrement <= tol * max(abs(f0), 1.0):
                converged = True
                break
            t = 1.0
            neg = step[:n_M] < 0
            if neg.any():
                t = min(1.0, 0.99 * float(np.min(-x[:n_M][neg] / step[:n_M][neg])))
            while merit(x + t * step, mu) > f0 - 0.25 * t * decrement and t > 1e-14:
                t *= 0.5
            x = x + t * step
            if verbose:
                print(f"mu {mu:.1e} it {it} t {t:.2e} dec {decrement:.2e} f {f0:.6e} shift {lu.shift:g}")

    full[free] = x
    path = full[:(K + 1) * n].reshape(K + 1, n) * scale
    Q = full[(K + 1) * n:].reshape(K, n - 1)
    u, D, r = parts(x)
    info = dict(action=float(u @ r) * scale * delta ** 2, iterations=it, converged=converged, path=path,
                Q=Q * scale, times=times, decrement=decrement)
    return path[hk], info


# ---------------------------------------------------------------------------------------------------------------
# Version 2: unweighted growth cost, transport cost weighted by the shape rho / F(s).
#
# Continuous problem:
#     min  int int w^2 rho / F(s) dx ds  +  delta^2 (1 / |X|) int int (g - g_phys)^2 dx ds
#     s.t. the same continuity equation, end points and brightness as version 1,
# F(s) the known brightness path (log-linear through F_a, F_t, F_b; F(s_k) = sum R[k]), |X| = ln(10000 / 3000).
# Discretely the growth rate of step k in cell j is the created mass over the logarithmic mean of the masses,
#     g[k, j] dt_k = Z[k, j] / Lambda(M[k, j], M[k+1, j]),   Lambda(a, b) = (b - a) / (ln b - ln a),
# and dt_k g_phys[k, j] = ln(R[k+1, j] / R[k, j]). With no transport Z / Lambda = ln(M[k+1] / M[k]) exactly, so the
# delta -> 0 limit is the closed form of `no_transport` for every K, and a black-body path costs exactly 0.
# Objective solved (= action / delta^2):
#     sum_{k, faces} (Q d)^2 / (delta^2 dt Mf Fbar_k)  +  sum_{k, j} h_j / (|X| dt_k) (Z phi(M_k, M_k+1) - ell)^2,
# phi = 1 / Lambda, ell = ln(R[k+1] / R[k]), Fbar_k = (F(s_k) + F(s_k+1)) / 2. Not convex: Newton with the exact
# Hessian when it is positive definite, Gauss-Newton otherwise, projected on the brightness row; started from the
# no-transport optimum (or a warm start), with a fraction-to-boundary rule keeping the masses positive.
# ---------------------------------------------------------------------------------------------------------------

def _series(e, coef):
    out = np.zeros_like(e)
    for c in coef[::-1]:
        out = out * e + c
    return out


_NS = 18
_L0 = np.array([(-1.0) ** n / (n + 1) for n in range(_NS)])                       # L(1 + e)   = sum L0[n] e^n
_L1 = np.array([(-1.0) ** (n + 1) * (n + 1) / (n + 2) for n in range(_NS)])       # L'(1 + e)
_L2 = np.array([(-1.0) ** n * (n + 2) * (n + 1) / (n + 3) for n in range(_NS)])   # L''(1 + e)


def log_ratio_fn(r):
    """L(r) = ln r / (r - 1) and its first two derivatives (series near r = 1)."""
    r = np.asarray(r, float)
    e = r - 1
    small = np.abs(e) < 0.1
    es = np.where(small, e, 0.0)
    eb = np.where(small, 1.0, e)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):   # r -> 0 or inf: the line search rejects
        lr = np.log1p(np.where(small, 0.0, e))
        L = np.where(small, _series(es, _L0), lr / eb)
        N = eb / (1 + eb) - lr                                        # (r - 1) / r - ln r
        L1 = np.where(small, _series(es, _L1), N / eb ** 2)
        L2 = np.where(small, _series(es, _L2), -1 / ((1 + eb) ** 2 * eb) - 2 * N / eb ** 3)
    return L, L1, L2


def inv_log_mean(a, b):
    """phi(a, b) = 1 / Lambda(a, b) = (ln b - ln a) / (b - a) and its derivatives phi_a, phi_b, phi_aa, phi_ab,
    phi_bb (a, b > 0)."""
    r = b / a
    L, L1, L2 = log_ratio_fn(r)
    phi = L / a
    pa = -(L + r * L1) / a ** 2
    pb = L1 / a ** 2
    paa = (2 * L + 4 * r * L1 + r * r * L2) / a ** 3
    pab = -(r * L2 + 2 * L1) / a ** 3
    pbb = L2 / a ** 3
    return phi, pa, pb, paa, pab, pbb


def no_transport(M_a, M_b, alpha, F_t, R, h, times):
    """Exact delta -> 0 limit of version 2 (Q = 0) on the time grid: v = ln(M / R) is linear on [0, alpha] and on
    [alpha, 1]; at alpha, v = vhat + w with vhat = (1 - alpha) v_a + alpha v_b and w_j = c M_alpha_j / h_j (the
    Lagrange condition of the unweighted cost with sum M_alpha = F_t), i.e. w = -W(-c q), q = R_alpha e^vhat / h,
    c fixed by the brightness (principal branch of Lambert's W). Returns the path (K+1, n)."""
    from scipy.optimize import brentq
    from scipy.special import lambertw
    times = np.asarray(times, float)
    hk = int(np.argmin(abs(times - alpha)))
    v_a, v_b = np.log(M_a / R[0]), np.log(M_b / R[-1])
    vhat = (1 - alpha) * v_a + alpha * v_b
    P = R[hk] * np.exp(vhat)                                         # unconstrained prediction at alpha
    w = np.zeros_like(P)
    if F_t is not None and abs(P.sum() / F_t - 1) > 1e-15:
        q = P / h
        q = q / q.max()                                              # c in units of 1 / max(q)

        def wof(c):
            return -lambertw(np.maximum(-c * q, np.nextafter(-np.exp(-1.0), 0)), 0).real

        def gap(c):
            return np.log(np.sum(P * np.exp(wof(c))) / F_t)

        if P.sum() < F_t:
            hi = np.exp(-1.0)
            if gap(hi) < 0:
                raise ValueError("brightness out of reach of the principal branch")
            c = brentq(gap, 0.0, hi, xtol=1e-16, rtol=1e-15)
        else:
            lo = -1.0
            while gap(lo) > 0:
                lo *= 2
            c = brentq(gap, lo, 0.0, xtol=1e-16, rtol=1e-15)
        w = wof(c)
    v_al = vhat + w
    v = np.array([np.interp(s, [0.0, alpha, 1.0], [0, 1, 0]) for s in times])[:, None] * v_al + \
        np.where(times[:, None] <= alpha, (1 - times[:, None] / alpha) * v_a,
                 (times[:, None] - alpha) / (1 - alpha) * v_b)
    return R * np.exp(v)


def solve_v2(M_a, M_b, alpha, F_t, edges, delta, R, K=16, tol=1e-12, max_iter=200, start=None, verbose=False):
    """Version 2 least-action path from M_a to M_b with sum M_alpha = F_t (F_t=None: no brightness constraint).

    R      (K+1, n) black-body reference path on time_grid(alpha, K) (blackbody.reference); it gives ell and F(s)
    start  warm start: the info of an earlier solve of the same triplet (its path and Q), e.g. at another delta
    Returns (M_alpha, info): info = action, objective (= action / delta^2), iterations, converged, path, Q, times,
    decrement, newton (number of exact-Hessian steps), notransport (the delta -> 0 path).
    """
    from data import grid
    M_a, M_b, R = np.asarray(M_a, float), np.asarray(M_b, float), np.asarray(R, float)
    n = M_a.size
    times, hk = time_grid(alpha, K)
    dt = np.diff(times)
    h, d = grid(edges)
    X = h.sum()
    scale = 0.5 * (M_a.mean() + M_b.mean())
    Fs = R.sum(1) / scale
    Fbar = 0.5 * (Fs[1:] + Fs[:-1])
    ell = np.log(R[1:] / R[:-1]).ravel()                              # (K n,)
    c2 = (h[None, :] / (X * dt[:, None])).ravel()                     # growth weights h / (|X| dt)

    eye = sp.identity(n, format="csr")
    n_M, n_W = (K + 1) * n, K * (n - 1)
    zW = sp.csr_matrix((K * n, n_W))
    Pa = sp.hstack([sp.kron(sp.eye(K, K + 1), eye), zW], format="csr")          # M[k]
    Pb = sp.hstack([sp.kron(sp.eye(K, K + 1, k=1), eye), zW], format="csr")     # M[k+1]
    out = sp.diags([1.0, -1.0], [0, -1], shape=(n, n - 1))
    Zop = (Pb - Pa + sp.hstack([sp.csr_matrix((K * n, n_M)), sp.kron(sp.identity(K), out)])).tocsr()
    face = sp.diags(d) @ sp.diags([0.5, 0.5], [0, 1], shape=(n - 1, n)) @ sp.diags(1 / h)
    avg = sp.diags([0.5, 0.5], [0, 1], shape=(K, K + 1))
    At = sp.hstack([sp.csr_matrix((n_W, n_M)), sp.diags(np.tile(d, K))], format="csr")       # u = Q d
    Bt = sp.hstack([sp.diags(np.repeat(delta ** 2 * dt * Fbar, n - 1)) @ sp.kron(avg, face),
                    sp.csr_matrix((n_W, n_W))], format="csr")                                 # D = delta^2 dt F Mf

    nt = no_transport(M_a, M_b, alpha, F_t, R, h, times)
    if start is None:
        full = np.r_[nt.ravel() / scale, np.zeros(n_W)]
    else:
        full = np.r_[start["path"].ravel(), start["Q"].ravel()] / scale
    full[:n], full[K * n:(K + 1) * n] = M_a / scale, M_b / scale
    fixed = np.r_[0:n, K * n:(K + 1) * n]
    free = np.setdiff1d(np.arange(full.size), fixed)
    n_Mf = (K - 1) * n
    perm = _cell_major(n, K)
    cvec = np.zeros(free.size)
    if F_t is not None:
        cvec[(hk - 1) * n:hk * n] = 1.0
        full[hk * n:(hk + 1) * n] *= F_t / scale / full[hk * n:(hk + 1) * n].sum()

    def terms(fx):
        a, b = Pa @ fx, Pb @ fx
        if np.any(a <= 0) or np.any(b <= 0):
            return None
        Z = Zop @ fx
        u, D = At @ fx, Bt @ fx
        if np.any(D <= 0):
            return None
        ph = inv_log_mean(a, b)
        e = Z * ph[0] - ell
        return dict(Z=Z, u=u, D=D, ph=ph, e=e, f=float(u @ (u / D) + c2 @ (e * e)))

    def objective(x):
        fx = full.copy()
        fx[free] = x
        t = terms(fx)
        return np.inf if t is None else t["f"]

    x = full[free].copy()
    it, newton, converged, decrement = 0, 0, False, np.nan
    for _ in range(max_iter):
        it += 1
        full[free] = x
        t = terms(full)
        Z, u, D, e = t["Z"], t["u"], t["D"], t["e"]
        phi, pa, pb, paa, pab, pbb = t["ph"]
        r = u / D
        Jt = (At - sp.diags(r) @ Bt)
        Jg = (sp.diags(phi) @ Zop + sp.diags(Z * pa) @ Pa + sp.diags(Z * pb) @ Pb)
        grad = (2 * (At.T @ r) - Bt.T @ (r * r) + 2 * (Jg.T @ (c2 * e)))[free]
        H_gn = 2 * (Jt.T @ sp.diags(1 / D) @ Jt) + 2 * (Jg.T @ sp.diags(c2) @ Jg)
        w = 2 * c2 * e
        Phi = sp.diags(pa) @ Pa + sp.diags(pb) @ Pb
        H2 = (Zop.T @ sp.diags(w) @ Phi + Phi.T @ sp.diags(w) @ Zop + Pa.T @ sp.diags(w * Z * paa) @ Pa
              + Pa.T @ sp.diags(w * Z * pab) @ Pb + Pb.T @ sp.diags(w * Z * pab) @ Pa + Pb.T @ sp.diags(w * Z * pbb) @ Pb)
        exact = True
        try:
            lu = BandedSPD((H_gn + H2).tocsr()[free][:, free], perm)
            if lu.shift > 0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            exact = False
            lu = BandedSPD(H_gn.tocsr()[free][:, free], perm)
        step = -lu.solve(grad)
        if F_t is not None:
            y = lu.solve(cvec)
            step -= y * (cvec @ step) / (cvec @ y)
        decrement = float(-grad @ step)
        f0 = t["f"]
        if decrement <= tol * max(f0, 1e-300):
            converged = True
            break
        newton += exact
        s = 1.0
        neg = step[:n_Mf] < 0
        if neg.any():
            s = min(1.0, 0.95 * float(np.min(-x[:n_Mf][neg] / step[:n_Mf][neg])))
        while objective(x + s * step) > f0 - 0.25 * s * decrement and s > 1e-14:
            s *= 0.5
        if s <= 1e-14:
            break
        x = x + s * step
        if verbose:
            print(f"it {it} {'N ' if exact else 'GN'} s {s:.2e} dec {decrement:.2e} f {f0:.10e}")

    full[free] = x
    path = full[:n_M].reshape(K + 1, n) * scale
    Q = full[n_M:].reshape(K, n - 1) * scale
    f = terms(full)["f"]
    info = dict(action=f * delta ** 2, objective=f, iterations=it, newton=newton, converged=converged, path=path,
                Q=Q, times=times, decrement=decrement, notransport=nt)
    return path[hk], info
