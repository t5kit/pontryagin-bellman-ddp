import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pontryagin_bellman_ddp.dynamics import (
    MU,
    Units,
    days_to_tu,
    jacobi_constant,
    natural_dynamics,
    powered_dynamics,
    tu_to_days,
)
from pontryagin_bellman_ddp.orbits import propagate

X = jnp.array([0.8, 0.1, 0.05, 0.02, 0.5, -0.03])


def test_jacobi_constant_is_conserved():
    c0, c1 = jacobi_constant(X), jacobi_constant(propagate(X, 3.0))
    assert abs(c1 - c0) < 1e-10


def test_triangular_point_is_an_equilibrium():
    l4 = jnp.array([0.5 - MU, np.sqrt(3) / 2, 0.0, 0.0, 0.0, 0.0])
    assert jnp.max(jnp.abs(natural_dynamics(l4))) < 1e-14


def test_units():
    u = Units()
    assert tu_to_days(days_to_tu(17.5)) == pytest.approx(17.5, rel=1e-14)
    # 0.25 N on 2000 kg is 1.25e-4 m/s^2
    assert u.thrust(0.25) * 385_692.5e3 / 377_084.1527**2 == pytest.approx(1.25e-4, rel=1e-12)


def test_mass_flow_under_constant_thrust():
    u = Units()
    thrust = jnp.array([0.0, u.thrust(0.25), 0.0])
    f = jax.jit(lambda x: powered_dynamics(x, thrust, u.exhaust_velocity))
    days = 5.0
    sol = solve_ivp(
        lambda _, x: np.asarray(f(x)),
        (0, days_to_tu(days)),
        np.append(np.asarray(X), 1.0),
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
    )
    used = 0.25 / (1950.0 * 9.80665) * days * 86_400  # kg, in SI
    assert u.mass_kg(sol.y[6, -1]) == pytest.approx(2000.0 - used, abs=1e-8)


def test_powered_dynamics_without_thrust():
    x = jnp.append(X, 0.9)
    f = lambda t: powered_dynamics(x, t, 2.0)  # noqa: E731
    assert jnp.allclose(f(jnp.zeros(3))[:6], natural_dynamics(X), atol=0, rtol=0)
    assert jnp.all(jnp.isfinite(jax.jacfwd(f)(jnp.zeros(3))))
