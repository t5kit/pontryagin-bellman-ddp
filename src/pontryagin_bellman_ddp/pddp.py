"""Pontryagin-Bellman DDP (Sec. 4 of the paper), without path constraints for now.

Stage k propagates y = [x, lam]; the decision variables are the costates lam_k at the start of
each stage. The stage cost is zero, so all cost enters through the terminal function (Eq. (14)).
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .control import canonical_dynamics
from .dynamics import MU
from .sensitivity import flow, flow_sensitivities
from .trust_region import solve_trqp

NL = 7  # number of costates


@dataclass(frozen=True)
class Problem:
    """Fixed-time transfer between two orbital states; everything nondimensional."""

    x0: np.ndarray  # [r, v, m]
    target: np.ndarray  # [r, v]
    duration: float
    tmax: float
    exhaust_velocity: float
    n_stages: int
    mu: float = MU


def default_steps(rho, duration):
    """RK8 steps for a stage: a steeper throttle needs a finer grid (our choice)."""
    per_tu = 12 if rho > 0.5 else 30 if rho > 0.05 else 100
    return max(8, int(np.ceil(per_tu * duration)))


@dataclass(frozen=True)
class Options:
    """Defaults are the paper's (Sec. 5) unless a comment says otherwise."""

    eps1: float = 0.1
    eps2: float = 0.5
    kappa: float = 0.25
    radius0: float = 1.0  # not given in the paper
    radius_max: float = 1e3
    radius_min: float = 1e-7
    # Diagonal of D. The paper's diag(1, 100, 0.01) depends on its costate units, which it does not
    # state. With the mass in units of m0, S is of order one for lam_v ~ 1/c ~ 0.05 and lam_m ~ 1,
    # so we scale by these sizes; the printed weights let lam_m grow until the throttle saturates.
    scale: tuple[float, ...] = (20.0,) * 6 + (1.0,)
    # Relative floor of the shifted Hessian (our choice). The radius bounds the feed-forward step
    # but not the feedback gains, so rejected steps also raise the floor, accepted ones lower it.
    min_curvature: float = 1e-9
    max_curvature: float = 1e-2
    curvature_factor: float = 4.0
    # Smoothing of the primer vector norm, not in the paper. Iterates can stall where the primer
    # passes near zero inside a stage, because the thrust direction flips there and the STT
    # diverges; a small value (about 1e-3) removes the singularity. 0 is the paper's control law.
    primer_eps: float = 0.0
    radius_restart: float = 1e-3  # lower bound of the radius after a change of rho (our choice)
    sigma0: float = 1e2
    sigma_max: float = 1e10
    k_sigma: float = 1.1
    delta_sigma: float = 1e-5
    rho0: float = 1.0
    k_rho: float = 0.5  # the paper uses 0.1, and 0.5 for sensitive cases; 0.5 gave better optima
    rho_min: float = 1e-2
    eps_opt: float = 1e-7
    eps_feas: float = 1e-7
    max_iter: int = 2000
    steps: Callable[[float, float], int] = default_steps


@dataclass
class Result:
    converged: bool
    iterations: int
    lam: np.ndarray  # costates at the start of each stage
    y: np.ndarray  # y at the start of each stage, and the final y
    nu: np.ndarray
    rho: float
    violation: float
    history: list


@partial(jax.jit, static_argnames="n_steps")
def _stage_sensitivities(ys, h, rho, tmax, c, mu, eps, n_steps):
    def f(y):
        return canonical_dynamics(y, rho, tmax, c, mu, eps)

    return jax.vmap(lambda y: flow_sensitivities(f, y, h, n_steps)[1:])(ys)


@partial(jax.jit, static_argnames="n_steps")
def _forward(x0, x_ref, lam_ref, a, b, h, rho, tmax, c, mu, eps, n_steps):
    """Forward sweep with the update law of Eq. (25); `a` includes the multiplier term."""

    def f(y):
        return canonical_dynamics(y, rho, tmax, c, mu, eps)

    def stage(x, ref):
        xr, lr, ak, bk = ref
        y = jnp.concatenate([x, lr + ak + bk @ (x - xr)])
        yf = flow(f, y, h, n_steps)
        return yf[:-NL], (y, yf)

    _, (y, yf) = jax.lax.scan(stage, x0, (x_ref, lam_ref, a, b))
    return jnp.concatenate([y, yf[-1:]])


def _constraint(x, target):
    return x[:6] - target  # Psi in Eq. (34)


def _cost(x, nu, sigma, target):
    psi = _constraint(x, target)
    return -x[6] + nu @ psi + sigma * psi @ psi  # Eq. (10) with phi = -m


def _backward(xf, stm, stt, nu, sigma, target, radius, scale, min_curvature):
    """Backward sweep, Eqs. (22)-(29). Returns A, B, C per stage, d nu and ER_0."""
    n, nx = len(stm), len(xf)
    psi = _constraint(xf, target)
    psi_x = np.eye(6, nx)
    jx = 2 * sigma * psi_x.T @ psi + psi_x.T @ nu
    jx[6] -= 1
    jxx = 2 * sigma * psi_x.T @ psi_x
    jxn, jn, jnn, er = psi_x.T, psi, np.zeros((6, 6)), 0.0
    a, b, c = np.empty((n, NL)), np.empty((n, NL, nx)), np.empty((n, NL, 6))
    for k in reversed(range(n)):
        p = stm[k][:nx]  # only the state part of y enters the next stage
        g = jx @ p  # Eq. (22a)
        h = p.T @ jxx @ p + np.tensordot(jx, stt[k][:nx], 1)  # Eq. (22b)
        hn = p.T @ jxn  # Eq. (23)
        gx, gl = g[:nx], g[nx:]
        hxx, hlx, hll = h[:nx, :nx], h[nx:, :nx], h[nx:, nx:]
        hxn, hln = hn[:nx], hn[nx:]
        a[k], inv = solve_trqp(gl, hll, scale, radius, min_curvature)
        b[k], c[k] = -inv @ hlx, -inv @ hln
        ak, bk, ck = a[k], b[k], c[k]
        # Eq. (26)
        er += gl @ ak + ak @ hll @ ak / 2
        jx = gx + bk.T @ (gl + hll @ ak) + hlx.T @ ak
        jn = jn + ck.T @ (gl + hll @ ak) + hln.T @ ak
        jxx = hxx + bk.T @ hll @ bk + bk.T @ hlx + hlx.T @ bk
        jnn = jnn + ck.T @ hll @ ck + ck.T @ hln + hln.T @ ck
        jxn = hxn + bk.T @ hll @ ck + bk.T @ hln + hlx.T @ ck
        jxx = (jxx + jxx.T) / 2
    # Eqs. (28)-(29): the multipliers maximize
    dnu, _ = solve_trqp(-jn, -jnn, np.ones(6), radius, min_curvature)
    er += jn @ dnu + dnu @ jnn @ dnu / 2
    return a, b, c, dnu, er


def solve(problem: Problem, lam0, options: Options | None = None, callback=None) -> Result:
    """Run PDDP from the stage costates `lam0` (n_stages x 7)."""
    opt = options or Options()
    pb = problem
    h = pb.duration / pb.n_stages
    x0 = jnp.asarray(pb.x0)
    scale = np.asarray(opt.scale)
    rho, sigma, radius, nu = opt.rho0, opt.sigma0, opt.radius0, np.zeros(6)
    floor = opt.min_curvature

    def forward(x_ref, lam, a, b):
        args = (h, rho, pb.tmax, pb.exhaust_velocity, pb.mu, opt.primer_eps)
        return np.asarray(_forward(x0, x_ref, lam, a, b, *args, opt.steps(rho, h)))

    def rollout(lam):
        n = pb.n_stages
        return forward(np.zeros((n, 7)), lam, np.zeros((n, NL)), np.zeros((n, NL, 7)))

    y = rollout(np.asarray(lam0, dtype=float))
    history, fresh, converged = [], True, False
    for it in range(1, opt.max_iter + 1):
        if fresh:  # rejected iterates reuse the sensitivities
            args = (h, rho, pb.tmax, pb.exhaust_velocity, pb.mu, opt.primer_eps)
            stm, stt = map(np.asarray, _stage_sensitivities(y[:-1], *args, opt.steps(rho, h)))
            fresh = False
            if not (np.all(np.isfinite(stm)) and np.all(np.isfinite(stt))):
                break
        xf = y[-1, :7]
        cost = _cost(xf, nu, sigma, pb.target)
        violation = np.linalg.norm(_constraint(xf, pb.target))
        a, b, c, dnu, er = _backward(xf, stm, stt, nu, sigma, pb.target, radius, scale, floor)

        if violation <= opt.eps_feas and abs(er) <= opt.eps_opt:
            if rho <= opt.rho_min * (1 + 1e-9):
                converged = True
                break
            rho = max(opt.k_rho * rho, opt.rho_min)  # Eq. (33)
            # The paper resets sigma only. The radius is tiny by now, but a large one lets the
            # iterates leave the solution, so we only lift it to a moderate value
            sigma, radius, fresh = opt.sigma0, max(radius, opt.radius_restart), True
            y = rollout(y[:-1, 7:])
            continue

        y_new = forward(y[:-1, :7], y[:-1, 7:], a + c @ dnu, b)
        ok = np.all(np.isfinite(y_new))
        cost_new = _cost(y_new[-1, :7], nu + dnu, sigma, pb.target) if ok else np.inf
        chi = (cost_new - cost) / er if ok and er != 0 else np.inf  # Eq. (30)
        history.append((it, rho, sigma, radius, violation, er, chi, xf[6]))
        if callback:
            callback(*history[-1])
        if abs(chi - 1) <= opt.eps2:  # accept
            if abs(chi - 1) <= opt.eps1:  # Eq. (31)
                radius = min((1 + opt.kappa) * radius, opt.radius_max)
            floor = max(floor / opt.curvature_factor, opt.min_curvature)
            y, nu, fresh = y_new, nu + dnu, True
            new_violation = np.linalg.norm(_constraint(y[-1, :7], pb.target))
            # Eq. (32). As printed, the first condition reads c_new - c <= delta, which also holds
            # when the violation drops; we follow the paper's text ("fail to decrease").
            if violation - new_violation <= opt.delta_sigma and new_violation >= opt.eps_feas:
                sigma = min(opt.k_sigma * sigma, opt.sigma_max)
        else:
            if radius <= opt.radius_min:
                break
            floor = min(floor * opt.curvature_factor, opt.max_curvature)
            radius = max((1 - opt.kappa) * radius, opt.radius_min)
    return Result(converged, it, y[:-1, 7:], y, nu, rho, violation, history)
