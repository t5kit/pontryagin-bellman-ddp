import numpy as np
import pytest

from pontryagin_bellman_ddp import orbits
from pontryagin_bellman_ddp.dynamics import DAY_S, jacobi_constant

NAMES = ["DRO_INITIAL", "DRO_TARGET", "HALO_L2", "HALO_L1", "NRHO_9_2", "RESONANT_2_1"]


@pytest.mark.parametrize("name", NAMES)
def test_published_orbit_is_periodic_with_the_constants_of_its_source(name):
    ref = getattr(orbits, name)
    x0, period = orbits.correct_symmetric_orbit(ref.x0, ref.period, ref.mu)
    assert np.max(np.abs(orbits.propagate(x0, period, ref.mu) - x0)) < 1e-8
    # The correction only repairs rounding: same orbit, same period as printed.
    assert np.max(np.abs(x0 - ref.x0)) < 2e-6
    assert period * orbits.TU_SOURCE_S / DAY_S == pytest.approx(ref.period_days, abs=0.051)
    if ref.jacobi is not None:
        assert float(jacobi_constant(x0, ref.mu)) == pytest.approx(ref.jacobi, abs=1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_orbit_can_be_corrected_with_the_paper_constants(name):
    ref = getattr(orbits, name)
    x0, period = orbits.correct_symmetric_orbit(ref.x0, ref.period)
    assert np.max(np.abs(orbits.propagate(x0, period) - x0)) < 1e-8
    assert np.max(np.abs(x0 - ref.x0)) < 3e-3


def test_stm_matches_finite_differences():
    x0, t, h = orbits.HALO_L2.x0, 1.0, 1e-5
    _, phi = orbits.propagate_stm(x0, t)
    fd = np.column_stack(
        [
            (orbits.propagate(x0 + h * e, t) - orbits.propagate(x0 - h * e, t)) / (2 * h)
            for e in np.eye(6)
        ]
    )
    assert np.max(np.abs(phi - fd)) < 1e-6 * np.max(np.abs(phi))
