"""Periodic orbits: published end states of the paper's cases and differential correction.

Source: the paper. Its second arXiv version and the journal article only cite their Ref. 19 for the
DRO and halo end states, but the first arXiv version (arXiv:2502.20291v1, Sec. V) prints them.
Those states are periodic with the paper's own mass parameter. We assume that the later versions
kept them. The dissertation behind Ref. 19 (J. D. Aziz, University of Colorado Boulder, Tables 7.1
and 7.5) lists the same orbits for another mass parameter, so its velocities differ by about 1e-3:
do not mix them with the paper's constants.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import DAY_S, MU, TU_S, natural_dynamics


@dataclass(frozen=True)
class PublishedOrbit:
    state: tuple[float, ...]  # [r, v], nondimensional, on a perpendicular crossing of y = 0
    # As printed. The DRO periods match the paper's t*, the others a t* that is 0.4 % smaller
    period_days: float
    jacobi: float | None = None

    @property
    def x0(self) -> np.ndarray:
        return np.array(self.state)

    @property
    def period(self) -> float:
        """Nondimensional period, only a starting value for the correction."""
        return self.period_days * DAY_S / TU_S


DRO_INITIAL = PublishedOrbit((1.171359, 0.0, 0.0, 0.0, -0.490885570748594, 0.0), 13.4)
DRO_TARGET = PublishedOrbit((1.301844, 0.0, 0.0, 0.0, -0.643017351154134, 0.0), 21.6)
HALO_L2 = PublishedOrbit(
    (1.16, 0.0, -0.124717974690841, 0.0, -0.208674361935424, 0.0), 14.21, 3.092443171773858
)
HALO_L1 = PublishedOrbit(
    (0.85, 0.0, 0.175465930494154, 0.0, 0.262898463480571, 0.0), 11.11, 3.007850050482039
)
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
