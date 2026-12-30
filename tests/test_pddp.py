import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pontryagin_bellman_ddp import pddp
from pontryagin_bellman_ddp.control import canonical_dynamics
from pontryagin_bellman_ddp.dynamics import Units, days_to_tu
from pontryagin_bellman_ddp.orbits import DRO_INITIAL, DRO_TARGET
from pontryagin_bellman_ddp.sensitivity import flow

UNITS = Units()
PROBLEM = pddp.Problem(
    x0=np.append(DRO_INITIAL.x0, 1.0),
    target=DRO_TARGET.x0,
    duration=days_to_tu(17.5),
    tmax=UNITS.thrust(0.25),
    exhaust_velocity=UNITS.exhaust_velocity,
    n_stages=10,
)
SCALE = np.asarray(pddp.Options().scale)


def test_expected_reduction_matches_the_actual_one():
    """The quadratic model of the whole trajectory is exact to second order in the step."""
    rho, sigma, n, h = 1.0, 100.0, 10, PROBLEM.duration / 10
    nu = np.linspace(-0.5, 0.5, 6)
    steps = 8
    args = (h, rho, PROBLEM.tmax, PROBLEM.exhaust_velocity, PROBLEM.mu, 0.0)
    lam = np.random.default_rng(0).uniform(-0.1, 0.1, (n, 7))
    x0 = jnp.asarray(PROBLEM.x0)
    y = pddp._forward(
        x0, np.zeros((n, 7)), lam, np.zeros((n, 7)), np.zeros((n, 7, 7)), *args, steps
    )
    y = np.asarray(y)
    stm, stt = map(np.asarray, pddp._stage_sensitivities(y[:-1], *args, steps))
    cost = pddp._cost(y[-1, :7], nu, sigma, PROBLEM.target)

    def model_error(radius):
        a, b, c, dnu, er = pddp._backward(
            y[-1, :7], stm, stt, nu, sigma, PROBLEM.target, radius, SCALE, 1e-9
        )
        new = pddp._forward(x0, y[:-1, :7], lam, a + c @ dnu, b, *args, steps)
        new_cost = pddp._cost(np.asarray(new)[-1, :7], nu + dnu, sigma, PROBLEM.target)
        return abs((new_cost - cost) / er - 1)

    # Relative error of a second-order model: O(radius^2)
    e1, e2 = model_error(1e-2), model_error(1e-3)
    assert e1 < 1e-2
    assert e2 < e1 / 30


@pytest.fixture(scope="module")
def solution():
    lam0 = np.random.default_rng(0).uniform(-0.1, 0.1, (10, 7))
    options = pddp.Options(rho_min=1.0, max_iter=600)
    return pddp.solve(PROBLEM, lam0, options)


def test_smooth_transfer_converges(solution):
    assert solution.converged
    assert solution.violation < 1e-7
    # Table 1 gives 1990.86 kg for the bang-bang solution; other local minima exist
    assert 1988 < UNITS.mass_kg(solution.y[-1, 6]) < 1993


def test_solution_holds_with_a_finer_integration(solution):
    def f(y):
        return canonical_dynamics(y, 1.0, PROBLEM.tmax, PROBLEM.exhaust_velocity)

    step = jax.jit(lambda y: flow(f, y, PROBLEM.duration / 10, 64))
    x = PROBLEM.x0
    for lam in solution.lam:
        x = np.asarray(step(np.append(x, lam)))[:7]
    assert np.linalg.norm(x[:6] - PROBLEM.target) < 1e-4
