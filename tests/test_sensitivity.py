import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pontryagin_bellman_ddp.control import canonical_dynamics
from pontryagin_bellman_ddp.dynamics import Units, days_to_tu
from pontryagin_bellman_ddp.orbits import DRO_INITIAL
from pontryagin_bellman_ddp.sensitivity import flow, flow_sensitivities

UNITS = Units()
C = UNITS.exhaust_velocity
TMAX = UNITS.thrust(0.05)
T = days_to_tu(8.75)  # one of 10 stages of the five-revolution transfer
N_STEPS = 60
RHO = 0.1
LAM = np.array([-0.06, -0.04, 0.02, 0.02, -0.02, -0.1])
Y0 = np.concatenate([DRO_INITIAL.x0, [1.0], LAM, [1 - C * np.linalg.norm(LAM[3:])]])


def f(y):
    return canonical_dynamics(y, RHO, TMAX, C)


@pytest.fixture(scope="module")
def sensitivities():
    out = jax.jit(lambda y: flow_sensitivities(f, y, T, N_STEPS))(jnp.asarray(Y0))
    return [np.asarray(a) for a in out]


def test_scheme_has_order_eight():
    def error(n):
        y = flow(lambda y: jnp.array([y[1], -y[0]]), jnp.array([1.0, 0.0]), 2.0, n)
        return np.max(np.abs(y - np.array([np.cos(2.0), -np.sin(2.0)])))

    assert np.log2(error(2) / error(4)) > 7.5


def test_sensitivities_match_the_variational_equations(sensitivities):
    """First- and second-order variational equations, integrated by SciPy's DOP853."""

    @jax.jit
    def rhs(z):
        y, p, s = z[:14], z[14:210].reshape(14, 14), z[210:].reshape(14, 14, 14)
        a, h = jax.jacfwd(f)(y), jax.hessian(f)(y)
        ds = jnp.einsum("ij,jab->iab", a, s) + jnp.einsum("ijk,ja,kb->iab", h, p, p)
        return jnp.concatenate([f(y), (a @ p).ravel(), ds.ravel()])

    z0 = np.concatenate([Y0, np.eye(14).ravel(), np.zeros(14**3)])
    sol = solve_ivp(
        lambda _, z: np.asarray(rhs(z)), (0, T), z0, method="DOP853", rtol=1e-11, atol=1e-11
    )
    y, stm, stt = sensitivities
    z = sol.y[:, -1]
    np.testing.assert_allclose(y, z[:14], atol=1e-9)
    np.testing.assert_allclose(stm, z[14:210].reshape(14, 14), atol=1e-8 * np.abs(stm).max())
    np.testing.assert_allclose(stt, z[210:].reshape(14, 14, 14), atol=1e-7 * np.abs(stt).max())


def test_sensitivities_match_finite_differences(sensitivities):
    y, stm, stt = sensitivities
    phi = jax.jit(jax.vmap(lambda y: flow(f, y, T, N_STEPS)))
    # Fourth-order central differences for the STM
    h, eye = 1e-4, np.eye(14)
    d = [np.asarray(phi(Y0 + k * h * eye)).T for k in (-2, -1, 1, 2)]
    fd = (d[0] - 8 * d[1] + 8 * d[2] - d[3]) / (12 * h)
    np.testing.assert_allclose(stm, fd, atol=1e-6 * np.abs(stm).max())
    # Second directional derivatives for the STT
    v = np.random.default_rng(0).normal(size=(5, 14))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    d = [np.asarray(phi(Y0 + k * h * v)) for k in (-2, -1, 1, 2)]
    fd2 = (-d[0] + 16 * d[1] - 30 * y + 16 * d[2] - d[3]) / (12 * h**2)
    exact = np.einsum("iab,na,nb->ni", stt, v, v)
    np.testing.assert_allclose(exact, fd2, atol=1e-4 * np.abs(exact).max())


def test_stm_is_symplectic_and_stt_symmetric(sensitivities):
    _, stm, stt = sensitivities
    zero, eye = np.zeros((7, 7)), np.eye(7)
    j = np.block([[zero, eye], [-eye, zero]])
    np.testing.assert_allclose(stm.T @ j @ stm, j, atol=1e-9 * np.abs(stm).max() ** 2)
    np.testing.assert_allclose(stt, stt.transpose(0, 2, 1), atol=1e-11 * np.abs(stt).max())
