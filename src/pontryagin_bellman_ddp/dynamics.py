"""Earth-Moon CR3BP with mass and low thrust, and unit conversion.

Everything inside the package is nondimensional: lengths in LU, times in TU, masses in units
of the initial mass. Convert to km, s, kg and N only at input/output with `Units`.
"""

from dataclasses import dataclass

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

# Earth-Moon constants of the paper (Sec. 5)
MU = 0.012150586  # mass parameter
LU_KM = 385_692.5  # characteristic length [km]
TU_S = 377_084.1527  # characteristic time [s]
G0 = 9.80665e-3  # standard gravity [km/s^2]
DAY_S = 86_400.0


@dataclass(frozen=True)
class Units:
    """Conversions for a spacecraft of initial mass `m0_kg` and specific impulse `isp_s`."""

    m0_kg: float = 2000.0
    isp_s: float = 1950.0

    @property
    def exhaust_velocity(self) -> float:
        """Nondimensional exhaust velocity Isp * g0."""
        return self.isp_s * G0 * TU_S / LU_KM

    def thrust(self, newton: float) -> float:
        """Nondimensional thrust (acceleration of the initial mass)."""
        return newton / self.m0_kg * 1e-3 * TU_S**2 / LU_KM

    def mass_kg(self, mass: float) -> float:
        return mass * self.m0_kg


def days_to_tu(days: float) -> float:
    return days * DAY_S / TU_S


def tu_to_days(t: float) -> float:
    return t * TU_S / DAY_S


def _primary_distances(r, mu):
    """Distances from the Earth and from the Moon (r2 in Eq. (35))."""
    d1 = jnp.sqrt((r[0] + mu) ** 2 + r[1] ** 2 + r[2] ** 2)
    d2 = jnp.sqrt((r[0] - 1 + mu) ** 2 + r[1] ** 2 + r[2] ** 2)
    return d1, d2


def natural_dynamics(x, mu=MU):
    """Ballistic CR3BP, f0 in Eq. (2), for the orbital state [r, v] in the synodic frame."""
    r, v = x[:3], x[3:6]
    d1, d2 = _primary_distances(r, mu)
    g1, g2 = (1 - mu) / d1**3, mu / d2**3
    ax = 2 * v[1] + r[0] - g1 * (r[0] + mu) - g2 * (r[0] - 1 + mu)
    ay = -2 * v[0] + r[1] - (g1 + g2) * r[1]
    az = -(g1 + g2) * r[2]
    return jnp.array([v[0], v[1], v[2], ax, ay, az])


def jacobi_constant(x, mu=MU):
    """Jacobi constant of the orbital state, C = 2U - v^2."""
    r, v = x[:3], x[3:6]
    d1, d2 = _primary_distances(r, mu)
    return r[0] ** 2 + r[1] ** 2 + 2 * (1 - mu) / d1 + 2 * mu / d2 - v @ v


def powered_dynamics(x, thrust, exhaust_velocity):
    """Dynamics of [r, v, m] under a thrust vector (Eqs. (1)-(2)), all nondimensional.

    The thrust magnitude must be differentiable at zero, hence the guarded square root.
    """
    t2 = thrust @ thrust
    magnitude = jnp.where(t2 > 0, jnp.sqrt(jnp.where(t2 > 0, t2, 1.0)), 0.0)
    dx = natural_dynamics(x[:6])
    return jnp.concatenate(
        [dx[:3], dx[3:] + thrust / x[6], jnp.array([-magnitude / exhaust_velocity])]
    )
