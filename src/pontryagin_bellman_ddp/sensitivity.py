"""Stage transition map and its first- and second-order sensitivities (STM and STT).

The transition function of Eq. (6b) is a fixed-step explicit Runge-Kutta scheme of order 8
(the 12-stage formula behind DOP853, coefficients from SciPy). Differentiating the scheme
gives the exact derivatives of the discrete map, so the quadratic model of the optimizer is
consistent with the trajectory it propagates.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import DOP853

_N = DOP853.n_stages
_A = np.asarray(DOP853.A)[:_N, :_N]
_B = np.asarray(DOP853.B)


def rk8_step(f, y, h):
    """One step of size h for the autonomous system y' = f(y)."""
    k = []
    for i in range(_N):
        dy = sum((a * kj for a, kj in zip(_A[i], k, strict=False) if a != 0), jnp.zeros_like(y))
        k.append(f(y + h * dy))
    return y + h * sum(b * kj for b, kj in zip(_B, k, strict=True) if b != 0)


def flow(f, y0, duration, n_steps):
    """State after `duration`, using `n_steps` equal steps."""
    h = duration / n_steps
    return jax.lax.scan(lambda y, _: (rk8_step(f, y, h), None), y0, None, length=n_steps)[0]


def flow_sensitivities(f, y0, duration, n_steps):
    """Final state, STM d y_i / d y0_a and STT d^2 y_i / d y0_a d y0_b."""

    def phi(y):
        return flow(f, y, duration, n_steps)

    return phi(y0), jax.jacfwd(phi)(y0), jax.jacfwd(jax.jacfwd(phi))(y0)
