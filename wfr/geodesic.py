"""Dynamic WFR on a uniform wavelength grid with positive bin masses and closed boundaries."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve


def geodesic(left, right, width, length, steps, *, continuation=False):
    """Return masses at steps+1 uniform fractions, and solver diagnostics.

    Time is scaled to the endpoint interval. Variables are interior bin masses
    and internal face transfers per time step. The reaction is eliminated by
    finite-volume continuity. Midpoint densities weight the quadratic action.
    """
    left, right = np.asarray(left, float), np.asarray(right, float)
    if (
        left.ndim != 1
        or left.shape != right.shape
        or left.size < 2
        or steps < 2
        or min(width, length) <= 0
        or not np.isfinite([*left, *right, width, length]).all()
        or min(left.min(), right.min()) <= 0
    ):
        raise ValueError(
            "Need positive finite endpoints and scales and at least two steps/bins"
        )
    n = left.size
    scale = max(left.mean(), right.mean())
    path = np.linspace(left, right, steps + 1) / scale
    eye = sp.eye(n)
    # Maps interior face transfers to net outward transfer per cell.
    divergence = sp.diags([1.0, -1.0], [0, -1], shape=(n, n - 1))
    face_mean = sp.diags([0.5, 0.5], [0, 1], shape=(n - 1, n))
    avg = sp.diags([0.5, 0.5], [0, 1], shape=(steps, steps + 1))
    diff = sp.diags([-1.0, 1.0], [0, 1], shape=(steps, steps + 1))
    # Numerators: reaction and transport, in units of length.
    A = sp.bmat(
        [
            [sp.kron(diff, eye), sp.kron(sp.eye(steps), divergence)],
            [None, sp.eye(steps * (n - 1)) * (width / length)],
        ],
        format="csr",
    )
    B = sp.vstack([sp.kron(avg, eye), sp.kron(avg, face_mean)], format="csr")
    B = sp.hstack([B, sp.csr_matrix((B.shape[0], steps * (n - 1)))], format="csr")
    full = np.r_[path.ravel(), np.zeros(steps * (n - 1))]
    fixed = np.r_[0:n, steps * n : (steps + 1) * n]
    free = np.setdiff1d(np.arange(full.size), fixed)
    a0, b0 = A[:, fixed] @ full[fixed], B[:, fixed] @ full[fixed]
    A, B, x = A[:, free], B[:, free], full[free]
    n_mass = (steps - 1) * n
    # For the initial linear mass path, solve exactly for the best face transfers.
    transfer = A[:, n_mass:]
    inv_density = 1 / (B @ x + b0)
    normal = transfer.T @ transfer.multiply(inv_density[:, None])
    x[n_mass:] = spsolve(normal.tocsc(), -transfer.T @ ((A @ x + a0) * inv_density))
    barrier = 1e-5 if continuation else 1e-10
    for iteration in range(220 if continuation else 60):
        num, den = A @ x + a0, B @ x + b0
        ratio = num / den
        value = 0.5 * np.dot(num, ratio) - barrier * np.log(x[:n_mass]).sum()
        grad = A.T @ ratio - 0.5 * (B.T @ (ratio**2))
        grad[:n_mass] -= barrier / x[:n_mass]
        J = A - B.multiply(ratio[:, None])
        hess = J.T @ J.multiply((1 / den)[:, None])
        hess += sp.diags(np.r_[barrier / x[:n_mass] ** 2, np.zeros(x.size - n_mass)])
        direction = spsolve(hess.tocsc(), -grad)
        slope = np.dot(grad, direction)
        if -slope < 1e-13 * max(abs(value), 1e-8):
            if barrier > 1.01e-10:
                barrier = max(1e-10, barrier * 0.01)
                continue
            break
        rate = 1.0
        while rate > 1e-12:
            trial = x + rate * direction
            if np.all(trial[:n_mass] > 0):
                u, d = A @ trial + a0, B @ trial + b0
                if (
                    0.5 * np.dot(u, u / d) - barrier * np.log(trial[:n_mass]).sum()
                    <= value + 0.01 * rate * slope
                ):
                    break
            rate *= 0.5
        else:
            if not continuation:
                return geodesic(left, right, width, length, steps, continuation=True)
            raise RuntimeError(
                f"WFR line search stalled: {iteration=} {value=} {slope=} min_mass={x[:n_mass].min()}"
            )
        x = trial
    else:
        if not continuation:
            return geodesic(left, right, width, length, steps, continuation=True)
        raise RuntimeError("WFR Newton solve did not converge")
    full[free] = x
    path = full[: path.size].reshape(path.shape) * scale
    reaction = num[: steps * n].reshape(steps, n) * scale
    residual = np.diff(path.sum(axis=1)) - reaction.sum(axis=1)
    return path, dict(
        iterations=iteration,
        relative_balance_error=float(np.max(abs(residual)) / path.sum(axis=1).max()),
    )
