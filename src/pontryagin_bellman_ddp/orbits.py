"""Periodic orbits: published end states of the paper's cases and differential correction.

Sources of the published states (rounded as printed there):

- DRO and halo orbits: J. D. Aziz, "Low-Thrust Many-Revolution Trajectory Optimization",
  Ph.D. dissertation, University of Colorado Boulder, Tables 7.1 and 7.5. The paper only
  refers to the matching journal article (its Ref. 19, doi:10.2514/1.G003617). We assume
  that the article uses the same states as the dissertation; this is not checked.
- 9:2 NRHO and 2:1 retrograde resonant orbit: the paper itself, Sec. 5.3.

The dissertation uses other Earth-Moon constants (its Table 2.1) than the paper. Its states are
periodic only with its own mass parameter; with the paper's `MU` they are off by about 1e-3.
The transfers are fixed-endpoint problems, so they can still use the printed states as they are.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import DAY_S, MU, natural_dynamics

MU_AZIZ = 0.012004715741012  # dissertation, Table 2.1
# Characteristic time of the dissertation [s]. The periods in days printed in the paper for the
# NRHO and the resonant orbit also match this value, not the paper's own t* (0.4 % larger).
TU_SOURCE_S = 375_727.551633535


@dataclass(frozen=True)
class PublishedOrbit:
    state: tuple[float, ...]  # [r, v], nondimensional, on a perpendicular crossing of y = 0
    period_days: float  # as printed
    jacobi: float | None = None
    mu: float = MU  # mass parameter used by the source

    @property
    def x0(self) -> np.ndarray:
        return np.array(self.state)

    @property
    def period(self) -> float:
        """Nondimensional period, accurate only to the printed digits."""
        return self.period_days * DAY_S / TU_SOURCE_S


DRO_INITIAL = PublishedOrbit((1.171359, 0.0, 0.0, 0.0, -0.489458, 0.0), 13.4, mu=MU_AZIZ)
DRO_TARGET = PublishedOrbit((1.301844, 0.0, 0.0, 0.0, -0.642177, 0.0), 21.6, mu=MU_AZIZ)
HALO_L2 = PublishedOrbit((1.16, 0.0, -0.122697, 0.0, -0.207128, 0.0), 14.2, 3.0931, mu=MU_AZIZ)
HALO_L1 = PublishedOrbit((0.85, 0.0, 0.173890, 0.0, 0.262114, 0.0), 11.2, 3.0090, mu=MU_AZIZ)
NRHO_9_2 = PublishedOrbit((1.0188262, 0.0, -0.17979826, 0.0, -0.09618936, 0.0), 6.39, 3.0497942)
RESONANT_2_1 = PublishedOrbit((-1.0280902, 0.0, 0.0, 0.0, 1.4548866, 0.0), 25.96, 0.89703010)

_f = jax.jit(natural_dynamics)


@jax.jit
def _f_stm(z, mu):
    x, phi = z[:6], z[6:].reshape(6, 6)
    a = jax.jacfwd(natural_dynamics)(x, mu)
    return jnp.concatenate([natural_dynamics(x, mu), (a @ phi).ravel()])


def _integrate(f, z0, t, mu, tol):
    sol = solve_ivp(
        lambda _, z: np.asarray(f(z, mu)), (0.0, t), z0, method="DOP853", rtol=tol, atol=tol
    )
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    return sol.y[:, -1]


def propagate(x0, t, mu=MU, tol=1e-12):
    """Ballistic state after time t."""
    return _integrate(_f, np.asarray(x0, dtype=float), t, mu, tol)


def propagate_stm(x0, t, mu=MU, tol=1e-12):
    """Ballistic state and state transition matrix after time t."""
    z = _integrate(_f_stm, np.concatenate([x0, np.eye(6).ravel()]), t, mu, tol)
    return z[:6], z[6:].reshape(6, 6)


def correct_symmetric_orbit(x0, period, mu=MU, tol=1e-11, max_iter=20):
    """Make a rounded state periodic; returns (state, period).

    Uses the mirror symmetry of the CR3BP: an orbit that crosses the y = 0 plane
    perpendicularly twice is periodic. Newton's method acts on the half period and on the
    initial y-velocity (and z for a spatial orbit). The initial x stays fixed, which picks one
    member of the family.
    """
    x = np.array(x0, dtype=float)
    if np.any(x[[1, 3, 5]] != 0):
        raise ValueError("the state must be a perpendicular crossing of the y = 0 plane")
    spatial = x[2] != 0
    free = [2, 4] if spatial else [4]
    zero = [1, 3, 5] if spatial else [1, 3]
    half = period / 2
    for _ in range(max_iter):
        xf, phi = propagate_stm(x, half, mu)
        residual = xf[zero]
        if np.max(np.abs(residual)) < tol:
            return x, 2 * half
        jac = np.column_stack([phi[np.ix_(zero, free)], np.asarray(_f(xf, mu))[zero]])
        step = np.linalg.solve(jac, -residual)
        x[free] += step[:-1]
        half += step[-1]
    raise RuntimeError(f"no convergence, residual {np.max(np.abs(residual)):.1e}")
