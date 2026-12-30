import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pontryagin_bellman_ddp.control import (
    canonical_dynamics,
    hamiltonian,
    propagate_bang_bang,
    switching_function,
    throttle,
)
from pontryagin_bellman_ddp.dynamics import Units, days_to_tu, powered_dynamics
from pontryagin_bellman_ddp.orbits import DRO_INITIAL

UNITS = Units()
C = UNITS.exhaust_velocity
TMAX = UNITS.thrust(0.25)
RNG = np.random.default_rng(0)
# Costates for which the bang-bang control switches three times (off, on, off, on) in 17.5 days
LAM = np.array([-0.06, -0.04, 0.02, 0.02, -0.02, -0.1, 0.0])
Y0 = np.concatenate([DRO_INITIAL.x0, [1.0], LAM])
Y0[13] = 1.0 - 1.3 * C * np.linalg.norm(LAM[3:6])
J = np.block([[np.zeros((7, 7)), np.eye(7)], [-np.eye(7), np.zeros((7, 7))]])


def random_y():
    return jnp.asarray(np.concatenate([Y0[:7] + RNG.normal(0, 0.05, 7), RNG.normal(0, 1, 7)]))


def propagate(y0, t, rho):
    f = jax.jit(lambda y: canonical_dynamics(y, rho, TMAX, C))
    sol = solve_ivp(
        lambda _, y: np.asarray(f(y)), (0, t), y0, method="DOP853", rtol=1e-13, atol=1e-13
    )
    assert sol.success
    return sol.y


@pytest.mark.parametrize("rho", [1.0, 0.1, 0.01])
def test_dynamics_are_the_canonical_equations_of_the_hamiltonian(rho):
    for _ in range(5):
        y = random_y()
        grad = jax.grad(hamiltonian)(y, rho, TMAX, C)
        np.testing.assert_allclose(canonical_dynamics(y, rho, TMAX, C), J @ grad, atol=1e-12)


def test_jacobian_matches_finite_differences():
    f = jax.jit(lambda y: canonical_dynamics(y, 1.0, TMAX, C))
    y, h = random_y(), 1e-6
    fd = np.column_stack([(f(y + h * e) - f(y - h * e)) / (2 * h) for e in np.eye(14)])
    np.testing.assert_allclose(jax.jacfwd(f)(y), fd, atol=1e-7, rtol=1e-7)


def test_state_part_agrees_with_powered_dynamics():
    y = random_y()
    p = y[10:13]
    u = throttle(switching_function(y, C), 0.1)
    thrust = -TMAX * u * p / jnp.linalg.norm(p)
    np.testing.assert_allclose(
        canonical_dynamics(y, 0.1, TMAX, C)[:7], powered_dynamics(y[:7], thrust, C), atol=1e-13
    )


def test_control_minimizes_the_hamiltonian():
    y = random_y()
    p, m, lam_m = y[10:13], y[6], y[13]

    def h_control(u, alpha):  # part of H that depends on the control
        return TMAX / m * u * (p @ alpha) + (1 - lam_m) * TMAX / C * u

    best = h_control(float(switching_function(y, C) > 0), -p / jnp.linalg.norm(p))
    for _ in range(200):
        a = RNG.normal(size=3)
        assert best <= h_control(RNG.uniform(), a / np.linalg.norm(a)) + 1e-14


def test_throttle_limits():
    assert throttle(0.0, 0.1) == 0.5
    assert throttle(0.3, 0.5) == pytest.approx(0.5 * (1 + np.tanh(0.6)), rel=1e-14)
    assert throttle(1.0, 1e-4) == 1.0 and throttle(-1.0, 1e-4) == 0.0


@pytest.mark.parametrize("rho", [1.0, 0.01])
def test_hamiltonian_is_conserved(rho):
    ys = propagate(Y0, days_to_tu(17.5), rho)
    h = np.array([hamiltonian(jnp.asarray(ys[:, i]), rho, TMAX, C) for i in (0, -1)])
    assert abs(h[1] - h[0]) < 1e-10


def test_smoothed_solution_converges_to_bang_bang():
    t = days_to_tu(17.5)
    y_ref, switches = propagate_bang_bang(Y0, t, TMAX, C)
    assert len(switches) == 3
    errors = [np.max(np.abs(propagate(Y0, t, rho)[:, -1] - y_ref)) for rho in (1e-1, 1e-2, 1e-3)]
    assert errors[0] > 10 * errors[1] > 100 * errors[2]
    assert errors[2] < 1e-6
    # H (rho -> 0) is continuous across the switches
    h = [float(hamiltonian(jnp.asarray(y), 1e-9, TMAX, C)) for y in (Y0, y_ref)]
    assert abs(h[1] - h[0]) < 1e-9


def test_primer_smoothing_is_canonical_and_regular_at_zero():
    y, eps = random_y(), 1e-2
    grad = jax.grad(hamiltonian)(y, 1.0, TMAX, C, eps=eps)
    np.testing.assert_allclose(canonical_dynamics(y, 1.0, TMAX, C, eps=eps), J @ grad, atol=1e-12)
    zero_primer = y.at[10:13].set(0.0)
    hess = jax.hessian(lambda y: canonical_dynamics(y, 1.0, TMAX, C, eps=eps))(zero_primer)
    assert np.all(np.isfinite(hess))
