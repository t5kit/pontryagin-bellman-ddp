import numpy as np
import pytest

from pontryagin_bellman_ddp.trust_region import solve_trqp

SCALE = np.array([20.0] * 6 + [1.0])
RNG = np.random.default_rng(0)


def random_problem(kind):
    q, _ = np.linalg.qr(RNG.normal(size=(7, 7)))
    w = RNG.uniform(0.5, 5, 7)
    if kind == "indefinite":
        w[:3] *= -1
    return RNG.normal(size=7), (q * w) @ q.T


def model(g, h, d):
    return g @ d + d @ h @ d / 2


@pytest.mark.parametrize("kind", ["convex", "indefinite"])
@pytest.mark.parametrize("radius", [1e-3, 1.0, 1e3])
def test_optimality_conditions(kind, radius):
    for _ in range(20):
        g, h = random_problem(kind)
        d, inverse = solve_trqp(g, h, SCALE, radius)
        length = np.linalg.norm(SCALE * d)
        assert length <= radius * (1 + 1e-9)
        np.testing.assert_allclose(d, -inverse @ g, atol=1e-9 * np.abs(d).max())
        # (H + gamma D^2) d = -g with gamma >= 0, H + gamma D^2 >= 0 and complementarity
        shift = np.linalg.inv(inverse) - h
        gamma = shift[6, 6]
        np.testing.assert_allclose(shift, gamma * np.diag(SCALE**2), atol=1e-6 * (1 + 400 * gamma))
        assert gamma > -1e-8
        assert gamma < 1e-8 or length == pytest.approx(radius, rel=1e-6)


def test_interior_step_is_the_newton_step():
    g, h = random_problem("convex")
    d, _ = solve_trqp(g, h, SCALE, 1e3)
    np.testing.assert_allclose(d, -np.linalg.solve(h, g), rtol=1e-10)


def test_no_random_point_does_better():
    g, h = random_problem("indefinite")
    d, _ = solve_trqp(g, h, SCALE, 1.0)
    for _ in range(2000):
        z = RNG.normal(size=7)
        z *= RNG.uniform() ** (1 / 7) / np.linalg.norm(z) / SCALE
        assert model(g, h, d) <= model(g, h, z) + 1e-12


def test_flat_and_hard_cases_stay_finite():
    h = np.diag([0.0, 1, 1, 1, 1, 1, 1])
    for h_ in (h, h - np.diag([1.0, 0, 0, 0, 0, 0, 0]), np.zeros((7, 7))):
        g = np.array([0.0, 1, 0, 0, 0, 0, 0])
        d, inverse = solve_trqp(g, h_, np.ones(7), 0.5, 1e-9)
        assert np.all(np.isfinite(inverse))
        assert np.linalg.norm(d) <= 0.5 * (1 + 1e-9)
        assert model(g, h_, d) < 0


def test_stage_without_effect_gets_no_step():
    tiny = 1e-200
    d, inverse = solve_trqp(np.full(7, tiny), tiny * np.eye(7), np.ones(7), 1.0, 1e-9)
    assert np.all(np.isfinite(inverse))
    assert np.linalg.norm(d) < 1e-100
