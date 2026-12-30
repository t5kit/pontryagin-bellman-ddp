"""Trust-region quadratic subproblem of Eq. (24).

    min g.d + d.H.d / 2   subject to   |D d| <= radius,   D diagonal and positive.

The paper uses Alg. 7.3.6 of Conn, Gould and Toint, which iterates on the shift gamma of the
Hessian. The problems here have at most 7 variables, so we diagonalize the scaled Hessian
instead and solve the secular equation for the same gamma.
"""

import numpy as np


def solve_trqp(g, h, scale, radius, min_curvature=1e-13):
    """Return (d, inverse): the step and the inverse of the shifted Hessian H + gamma D^2.

    The inverse defines the feedback gains (Eq. (25)). Directions in which the shifted Hessian is
    numerically zero carry no information and are left out of both.
    """
    w, q = np.linalg.eigh((h + h.T) / 2 / np.outer(scale, scale))
    c = q.T @ (g / scale)
    # |c| / radius is the shift that a problem without curvature needs
    floor = min_curvature * max(np.abs(w).max(), np.linalg.norm(c) / radius)
    floor = max(floor, 1e-16)  # below rounding of a cost of order one: a stage without effect

    def coefficients(gamma):
        s = w + gamma
        ok = s > floor
        return np.where(ok, 1 / np.where(ok, s, 1.0), 0.0)

    def norm(gamma):
        return np.linalg.norm(coefficients(gamma) * c)

    # Smallest shift that keeps every curvature above the floor, also in the hard case
    gamma = low = max(0.0, 2 * floor - w[0])
    if norm(gamma) > radius:
        high = low + np.linalg.norm(c) / radius  # here the step is inside the region
        for _ in range(200):
            gamma = np.sqrt(low * high) if low > 0 else (low + high) / 2
            if gamma in (low, high):
                break
            low, high = (gamma, high) if norm(gamma) > radius else (low, gamma)
            if high - low <= 1e-14 * high:
                break
        gamma = high
    k = coefficients(gamma)
    inverse = (q * k) @ q.T / np.outer(scale, scale)
    return -(q @ (k * c)) / scale, inverse
