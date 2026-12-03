"""Small deterministic checks of the brightness-constrained WFR geodesic."""

import numpy as np
from geodesic import constrained_geodesic, geodesic


def check():
    x = np.arange(40.0)
    a = 0.2 + np.exp(-(((x - 15) / 4) ** 2))
    b = 0.3 + 1.5 * np.exp(-(((x - 21) / 4) ** 2))
    # 1. Unconstrained, alpha = 0.5: same grid as the uniform solver.
    p0, _ = geodesic(a, b, 1.0, 20.0, 8)
    p1, t, m, _ = constrained_geodesic(a, b, None, 0.5, 1.0, 20.0, 8)
    np.testing.assert_allclose(p1, p0, rtol=1e-6)
    # 2. Pinning the slice to its unconstrained mass reproduces the unconstrained path.
    for alpha in (0.3, 0.5, 0.62):
        free, _, m, _ = constrained_geodesic(a, b, None, alpha, 1.0, 20.0, 8)
        pinned, _, _, info = constrained_geodesic(a, b, free[m].sum(), alpha, 1.0, 20.0, 8)
        np.testing.assert_allclose(pinned, free, rtol=1e-6)
    # 3. Slice mass equals the target; other targets change the path.
    for target in (0.7, 1.3):
        F = target * free[m].sum()
        p, _, m, info = constrained_geodesic(a, b, F, 0.62, 1.0, 20.0, 8)
        np.testing.assert_allclose(p[m].sum(), F, rtol=1e-12)
        np.testing.assert_allclose(p[[0, -1]], [a, b])
        assert np.all(p > 0) and info["relative_balance_error"] < 1e-12
    # 4. Fisher-Rao limit (tiny length): FR interpolant rescaled to F.
    alpha, errs = 0.4, []
    fr = ((1 - alpha) * np.sqrt(a) + alpha * np.sqrt(b)) ** 2
    F = 1.2 * fr.sum()
    for steps in (4, 8, 16):
        p, _, m, _ = constrained_geodesic(a, b, F, alpha, 1.0, 1e-3, steps)
        errs.append(float(np.max(abs(p[m] / (fr * F / fr.sum()) - 1))))
    assert errs[2] < errs[0] and errs[2] < 2e-3, errs
    print("FR-limit max relative errors (4, 8, 16 steps):", errs)
    print("all constrained checks passed")


if __name__ == "__main__":
    check()
