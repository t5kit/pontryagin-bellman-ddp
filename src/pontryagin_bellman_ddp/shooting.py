"""Indirect multiple shooting, the baseline of the convergence study (Table 2).

Unknowns: the initial costate and y = [x, lam] at the interior nodes. Equations: continuity of y
at the interior nodes, the target orbital state, and lam_m(tf) = 0 (free final mass; `control`
explains why it is 0 and not -1).

The paper uses MATLAB's fsolve. SciPy's hybrid method converges less often here than the rates the
paper reports, so a comparison with PDDP must not be read as a verdict on indirect shooting.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import root

from .control import canonical_dynamics
from .pddp import Problem, default_steps
from .sensitivity import flow


@dataclass
class ShootingResult:
    converged: bool
    evaluations: int
    y: np.ndarray  # y at the start of each segment, and the final y
    residual: float


@partial(jax.jit, static_argnames="n_steps")
def _segments(ys, h, rho, tmax, c, mu, n_steps):
    def phi(y):
        return flow(lambda y: canonical_dynamics(y, rho, tmax, c, mu), y, h, n_steps)

    return jax.vmap(phi)(ys), jax.vmap(jax.jacfwd(phi))(ys)


def solve_shooting(problem: Problem, lam0, rho=1.0, max_evaluations=800, tol=1e-6, steps=None):
    """Powell's hybrid method from the node costates `lam0` (nodes x 7).

    The interior states start from the trajectory that `lam0` generates, as in PDDP; the paper
    does not say how it initializes them. Converged means a residual norm of at most `tol`.
    """
    pb, n = problem, len(lam0)
    h = pb.duration / n
    args = (h, rho, pb.tmax, pb.exhaust_velocity, pb.mu, steps or default_steps(rho, h))

    def unpack(z):
        return np.concatenate([pb.x0, z]).reshape(n, 14)

    cache = {}

    def segments(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            cache[key] = tuple(map(np.asarray, _segments(jnp.asarray(unpack(z)), *args)))
        return cache[key]

    def residual(z):
        ys, (yf, _) = unpack(z), segments(z)
        end = np.append(yf[-1, :6] - pb.target, yf[-1, 13])
        r = np.concatenate([(yf[:-1] - ys[1:]).ravel(), end])
        return np.where(np.isfinite(r), r, 1e10)

    def jacobian(z):
        stm = segments(z)[1]
        j = np.zeros((14 * n - 7, 14 * n))
        for k in range(n - 1):
            j[14 * k : 14 * k + 14, 14 * k : 14 * k + 14] = stm[k]
            j[14 * k : 14 * k + 14, 14 * k + 14 : 14 * k + 28] = -np.eye(14)
        j[-7:, -14:] = stm[-1][[0, 1, 2, 3, 4, 5, 13]]
        return np.nan_to_num(j[:, 7:], nan=0.0, posinf=1e10, neginf=-1e10)

    x, nodes = pb.x0, []
    for lam in np.asarray(lam0, dtype=float):
        nodes.append(np.append(x, lam))
        x = np.asarray(_segments(jnp.asarray(nodes[-1][None]), *args)[0])[0, :7]
    z0 = np.concatenate(nodes)[7:]
    if not np.all(np.isfinite(z0)):
        return ShootingResult(False, 0, unpack(z0), np.inf)
    options = {"maxfev": max_evaluations, "xtol": 1e-12}
    sol = root(residual, z0, jac=jacobian, method="hybr", options=options)
    r = float(np.linalg.norm(residual(sol.x)))
    y = np.concatenate([unpack(sol.x), segments(sol.x)[0][-1:]])
    return ShootingResult(r <= tol, int(sol.nfev), y, r)
