import numpy as np
import pytest

from pontryagin_bellman_ddp import batch, pddp, trust_region
from pontryagin_bellman_ddp.dynamics import Units, days_to_tu
from pontryagin_bellman_ddp.orbits import DRO_INITIAL, DRO_TARGET

UNITS = Units()
PROBLEM = pddp.Problem(
    x0=np.append(DRO_INITIAL.x0, 1.0),
    target=DRO_TARGET.x0,
    duration=days_to_tu(17.5),
    tmax=UNITS.thrust(0.25),
    exhaust_velocity=UNITS.exhaust_velocity,
    n_stages=5,
)
GUESSES = np.random.default_rng(1).uniform(-0.05, 0.05, (3, 5, 7))


@pytest.mark.parametrize("radius", [1e-3, 1.0, 1e3])
def test_trqp_matches_the_numpy_version(radius):
    rng = np.random.default_rng(0)
    scale = np.array([20.0] * 6 + [1.0])
    for _ in range(20):
        g, h = rng.normal(size=7), rng.normal(size=(7, 7))
        d, inverse = trust_region.solve_trqp(g, h + h.T, scale, radius, 1e-9)
        d2, inverse2 = batch.solve_trqp(g, h + h.T, scale, radius, 1e-9)
        np.testing.assert_allclose(d2, d, atol=1e-8 * np.abs(d).max())
        np.testing.assert_allclose(inverse2, inverse, atol=1e-8 * np.abs(inverse).max())


def test_first_iterations_match_the_single_solver():
    """Later iterations differ in the end, because rounding errors grow along the way."""
    options = pddp.Options(rho_min=1.0, max_iter=15)
    states = batch.solve_batch(PROBLEM, GUESSES, options, chunk=5)
    for i, guess in enumerate(GUESSES):
        single = pddp.solve(PROBLEM, guess, options)
        np.testing.assert_allclose(states.y[i], single.y, atol=1e-7)
        np.testing.assert_allclose(states.nu[i], single.nu, atol=1e-7)
        assert states.iterations[i] == single.iterations


def test_finished_samples_are_reported():
    options = pddp.Options(rho_min=1.0, max_iter=600)
    states = batch.solve_batch(PROBLEM, GUESSES, options)
    ok = states.status == batch.CONVERGED
    assert ok.any()
    assert np.all(states.violation[ok] <= options.eps_feas)
