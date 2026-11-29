"""Small deterministic checks of the positive-density finite-volume formulation."""

import numpy as np
from geodesic import geodesic


def check():
    x = np.arange(40.0)
    a = 0.2 + np.exp(-(((x - 15) / 4) ** 2))
    same, _ = geodesic(a, a, 1.0, 8.0, 8)
    np.testing.assert_allclose(same, np.broadcast_to(a, same.shape))
    errors = []
    for steps in (4, 8, 16):
        p, info = geodesic(a, 4 * a, 1.0, 8.0, steps)
        exact = (1 + np.linspace(0.0, 1.0, steps + 1)[:, None]) ** 2 * a
        errors.append(float(np.max(abs(p / exact - 1))))
        assert info["relative_balance_error"] < 1e-12
    assert errors[2] < errors[1] < errors[0] and errors[2] < 1e-3
    b = 0.2 + np.exp(-(((x - 21) / 4) ** 2))
    p, info = geodesic(a, b, 1.0, 20.0, 8)
    np.testing.assert_allclose(p[[0, -1]], [a, b])
    assert np.all(p > 0) and 15 < np.argmax(p[4]) < 21
    assert info["relative_balance_error"] < 1e-12
    print("Pure growth maximum relative errors (4, 8, 16 time steps):", errors)


if __name__ == "__main__":
    check()
