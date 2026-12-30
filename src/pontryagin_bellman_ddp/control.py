"""Pontryagin control law with tanh smoothing, and the state-costate dynamics F of Eq. (5).

The paper does not print the switching function (it cites its Ref. 36), so it is derived here.
With the running cost L = mdot_max * u, the Hamiltonian of Sec. 2.3 is

    H = lam_r . v + lam_v . (g(r, v) + Tmax / m * u * alpha) - lam_m * mdot_max * u + L

Its minimum over alpha is alpha = -p / |p| with the primer vector p = lam_v, which leaves
H = lam . f0 - mdot_max * u * S with

    S = c |p| / m + lam_m - 1,    c = Isp * g0

so the thrust is on when S > 0, as in Eq. (4). The stage cost of the DDP problem is zero and the
final mass is the terminal cost (Eq. (34)); dropping L only shifts lam_m by 1, and lam_m
appears nowhere else in the dynamics.

Smoothing (Sec. 3.5) replaces the step by u = (1 + tanh(S / rho)) / 2, our reading of the paper's
Ref. 37; the scaling of S inside the tanh is not stated in the paper. The smoothed system is
still Hamiltonian, see `hamiltonian`.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import MU, natural_dynamics


def primer_norm(p, eps=0.0):
    """sqrt(|p|^2 + eps^2). With eps > 0 the thrust direction -p / norm stays smooth at p = 0."""
    return jnp.sqrt(p @ p + eps**2)


def switching_function(y, exhaust_velocity, eps=0.0):
    """S(y) for y = [r, v, m, lam_r, lam_v, lam_m]."""
    return exhaust_velocity * primer_norm(y[10:13], eps) / y[6] + y[13] - 1


def throttle(s, rho):
    """Smoothed throttle (1 + tanh(s / rho)) / 2, in (0, 1)."""
    return jax.nn.sigmoid(2 * s / rho)


def _dynamics_given_throttle(y, u, tmax, exhaust_velocity, mu, eps=0.0):
    x, m, lam, p = y[:6], y[6], y[7:13], y[10:13]
    p_norm = primer_norm(p, eps)  # the thrust direction is undefined for p = 0 and eps = 0
    f0, vjp = jax.vjp(lambda x: natural_dynamics(x, mu), x)
    dv = f0[3:] - tmax * u / m * p / p_norm
    dm = -tmax * u / exhaust_velocity
    dlam = -vjp(lam)[0]
    dlam_m = -tmax * u * p_norm / m**2
    return jnp.concatenate([f0[:3], dv, jnp.array([dm]), dlam, jnp.array([dlam_m])])


def canonical_dynamics(y, rho, tmax, exhaust_velocity, mu=MU, eps=0.0):
    """F(y) of Eq. (5) with the smoothed control; `tmax` is the nondimensional thrust."""
    u = throttle(switching_function(y, exhaust_velocity, eps), rho)
    return _dynamics_given_throttle(y, u, tmax, exhaust_velocity, mu, eps)


def hamiltonian(y, rho, tmax, exhaust_velocity, mu=MU, eps=0.0):
    """Conserved Hamiltonian whose canonical equations are `canonical_dynamics`.

    It is min_u H plus a regularization that vanishes as rho -> 0.
    """
    s = switching_function(y, exhaust_velocity, eps)
    thrust_term = tmax / exhaust_velocity * rho / 2 * jax.nn.softplus(2 * s / rho)
    return y[7:13] @ natural_dynamics(y[:6], mu) - thrust_term


_f_given_throttle = jax.jit(_dynamics_given_throttle)
_s = jax.jit(switching_function)


def propagate_bang_bang(y0, t, tmax, exhaust_velocity, mu=MU, tol=1e-12, max_switches=1000):
    """Exact bang-bang propagation, integrated piecewise between detected switching times.

    Reference for checking converged smoothed solutions; not used inside the optimizer.
    Returns the final y and the list of switching times.
    """
    y, t0, switches = np.asarray(y0, dtype=float), 0.0, []
    on = float(_s(y, exhaust_velocity)) > 0

    def event(_, y):
        return float(_s(y, exhaust_velocity))

    event.terminal = True
    while True:
        event.direction = -1 if on else 1
        u = float(on)
        sol = solve_ivp(
            lambda _, y, u=u: np.asarray(_f_given_throttle(y, u, tmax, exhaust_velocity, mu)),
            (t0, t),
            y,
            method="DOP853",
            rtol=tol,
            atol=tol,
            events=event,
        )
        if sol.status < 0:
            raise RuntimeError(f"integration failed: {sol.message}")
        y, t0 = sol.y[:, -1], sol.t[-1]
        if sol.status == 0:
            return y, switches
        switches.append(t0)
        if len(switches) > max_switches:
            raise RuntimeError("too many switches")
        on = not on
