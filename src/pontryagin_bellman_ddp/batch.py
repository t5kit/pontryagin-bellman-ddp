"""PDDP at a fixed rho1 for many initial guesses at once (for the convergence study, Table 2).

Same algorithm as `pddp.solve` without the reduction of rho1, written in JAX from end to end so
that a GPU can run a whole batch in lockstep. Samples that have finished are dropped in between.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .control import canonical_dynamics
from .pddp import NL, Options, Problem, _forward
from .sensitivity import flow_sensitivities

ACTIVE, CONVERGED, FAILED = 0, 1, 2


class State(NamedTuple):
    y: jax.Array
    nu: jax.Array
    sigma: jax.Array
    radius: jax.Array
    floor: jax.Array
    iterations: jax.Array
    status: jax.Array
    violation: jax.Array


def solve_trqp(g, h, scale, radius, min_curvature):
    """`trust_region.solve_trqp` with a fixed number of bisections."""
    w, q = jnp.linalg.eigh((h + h.T) / 2 / jnp.outer(scale, scale))
    c = q.T @ (g / scale)
    c_norm = jnp.linalg.norm(c)
    floor = jnp.maximum(min_curvature * jnp.maximum(jnp.abs(w).max(), c_norm / radius), 1e-16)

    def coefficients(gamma):
        s = w + gamma
        ok = s > floor
        return jnp.where(ok, 1 / jnp.where(ok, s, 1.0), 0.0)

    def bisect(_, bounds):
        low, high = bounds
        mid = jnp.where(low > 0, jnp.sqrt(low * high), (low + high) / 2)
        outside = jnp.linalg.norm(coefficients(mid) * c) > radius
        return jnp.where(outside, mid, low), jnp.where(outside, high, mid)

    low = jnp.maximum(0.0, 2 * floor - w[0])
    _, high = jax.lax.fori_loop(0, 100, bisect, (low, low + c_norm / radius))
    k = coefficients(jnp.where(jnp.linalg.norm(coefficients(low) * c) > radius, high, low))
    return -(q @ (k * c)) / scale, (q * k) @ q.T / jnp.outer(scale, scale)


def _backward(xf, stm, stt, nu, sigma, target, radius, scale, min_curvature):
    """Backward sweep, Eqs. (22)-(29); see `pddp._backward`."""
    nx = len(xf)
    psi = xf[:6] - target
    psi_x = jnp.eye(6, nx)
    jx = (2 * sigma * psi_x.T @ psi + psi_x.T @ nu).at[6].add(-1.0)
    start = (jx, 2 * sigma * psi_x.T @ psi_x, psi_x.T, psi, jnp.zeros((6, 6)), 0.0)

    def stage(carry, sens):
        jx, jxx, jxn, jn, jnn, er = carry
        p, t = sens[0][:nx], sens[1][:nx]
        g = jx @ p
        h = p.T @ jxx @ p + jnp.tensordot(jx, t, 1)
        hn = p.T @ jxn
        gx, gl = g[:nx], g[nx:]
        hxx, hlx, hll = h[:nx, :nx], h[nx:, :nx], h[nx:, nx:]
        hxn, hln = hn[:nx], hn[nx:]
        a, inv = solve_trqp(gl, hll, scale, radius, min_curvature)
        b, c = -inv @ hlx, -inv @ hln
        er = er + gl @ a + a @ hll @ a / 2
        jx = gx + b.T @ (gl + hll @ a) + hlx.T @ a
        jn = jn + c.T @ (gl + hll @ a) + hln.T @ a
        jxx = hxx + b.T @ hll @ b + b.T @ hlx + hlx.T @ b
        jnn = jnn + c.T @ hll @ c + c.T @ hln + hln.T @ c
        jxn = hxn + b.T @ hll @ c + b.T @ hln + hlx.T @ c
        return (jx, (jxx + jxx.T) / 2, jxn, jn, jnn, er), (a, b, c)

    (_, _, _, jn, jnn, er), (a, b, c) = jax.lax.scan(stage, start, (stm, stt), reverse=True)
    dnu, _ = solve_trqp(-jn, -jnn, jnp.ones(6), radius, min_curvature)
    return a, b, c, dnu, er + jn @ dnu + dnu @ jnn @ dnu / 2


def _iterate(s: State, x0, target, args, scale, n_steps, opt: Options) -> State:
    """One iteration of `pddp.solve` for one sample."""

    def f(y):
        h, rho, tmax, c, mu, eps = args
        return canonical_dynamics(y, rho, tmax, c, mu, eps)

    ref, xf = s.y[:-1], s.y[-1, :7]
    _, stm, stt = jax.vmap(lambda y: flow_sensitivities(f, y, args[0], n_steps))(ref)

    def cost(x, nu):
        psi = x[:6] - target
        return -x[6] + nu @ psi + s.sigma * psi @ psi

    violation = jnp.linalg.norm(xf[:6] - target)
    a, b, c, dnu, er = _backward(xf, stm, stt, s.nu, s.sigma, target, s.radius, scale, s.floor)
    converged = (violation <= opt.eps_feas) & (jnp.abs(er) <= opt.eps_opt)
    broken = ~(jnp.isfinite(stm).all() & jnp.isfinite(stt).all() & jnp.isfinite(er))

    y = _forward(x0, ref[:, :7], ref[:, 7:], a + c @ dnu, b, *args, n_steps)
    chi = (cost(y[-1, :7], s.nu + dnu) - cost(xf, s.nu)) / er
    chi = jnp.where(jnp.isfinite(y).all() & jnp.isfinite(chi), chi, jnp.inf)
    accept = jnp.abs(chi - 1) <= opt.eps2
    larger = jnp.minimum((1 + opt.kappa) * s.radius, opt.radius_max)
    smaller = jnp.maximum((1 - opt.kappa) * s.radius, opt.radius_min)
    new_violation = jnp.linalg.norm(y[-1, :6] - target)
    raise_sigma = (violation - new_violation <= opt.delta_sigma) & (new_violation >= opt.eps_feas)

    new = State(
        y=jnp.where(accept, y, s.y),
        nu=jnp.where(accept, s.nu + dnu, s.nu),
        sigma=jnp.where(
            accept & raise_sigma, jnp.minimum(opt.k_sigma * s.sigma, opt.sigma_max), s.sigma
        ),
        radius=jnp.where(
            accept, jnp.where(jnp.abs(chi - 1) <= opt.eps1, larger, s.radius), smaller
        ),
        floor=jnp.where(
            accept,
            jnp.maximum(s.floor / opt.curvature_factor, opt.min_curvature),
            jnp.minimum(s.floor * opt.curvature_factor, opt.max_curvature),
        ),
        iterations=s.iterations + 1,
        status=jnp.where(~accept & (s.radius <= opt.radius_min), FAILED, ACTIVE),
        violation=violation,
    )
    done = converged | broken
    stopped = s._replace(
        iterations=s.iterations + 1,
        status=jnp.where(broken, FAILED, CONVERGED),
        violation=violation,
    )
    new = jax.tree.map(lambda p, q: jnp.where(done, p, q), stopped, new)
    return jax.tree.map(lambda p, q: jnp.where(s.status == ACTIVE, q, p), s, new)


@partial(jax.jit, static_argnames=("n_steps", "n_iter", "opt"))
def _advance(states, x0, target, args, scale, n_steps, n_iter, opt):
    step = jax.vmap(lambda s: _iterate(s, x0, target, args, scale, n_steps, opt))
    return jax.lax.fori_loop(0, n_iter, lambda _, s: step(s), states)


def solve_batch(problem: Problem, lam0, options: Options, chunk=25, callback=None) -> State:
    """Solve from every guess in `lam0` (samples x stages x 7) at rho1 = options.rho0.

    Returns the final `State` as NumPy arrays, one row per sample. Samples that reach
    options.max_iter keep the status ACTIVE.
    """
    pb, opt = problem, options
    n, stages = lam0.shape[:2]
    h = pb.duration / stages
    n_steps = opt.steps(opt.rho0, h)
    args = (h, opt.rho0, pb.tmax, pb.exhaust_velocity, pb.mu, opt.primer_eps)
    x0, target, scale = map(jnp.asarray, (pb.x0, pb.target, opt.scale))
    zeros = jnp.zeros((stages, 7)), jnp.zeros((stages, NL)), jnp.zeros((stages, NL, 7))
    y = jax.jit(
        jax.vmap(lambda lam: _forward(x0, zeros[0], lam, zeros[1], zeros[2], *args, n_steps))
    )(jnp.asarray(lam0))

    def full(value, dtype=float):
        return np.full(n, value, dtype=dtype)

    result = State(
        y=np.array(y),
        nu=np.zeros((n, 6)),
        sigma=full(opt.sigma0),
        radius=full(opt.radius0),
        floor=full(opt.min_curvature),
        iterations=full(0, int),
        status=full(ACTIVE, int),
        violation=full(np.inf),
    )
    for done in range(0, opt.max_iter, chunk):
        active = np.flatnonzero(result.status == ACTIVE)
        if len(active) == 0:
            break
        # Pad to a power of two (at least 8), so that only a few batch sizes are compiled
        size = min(n, max(8, 2 ** int(np.ceil(np.log2(len(active))))))
        rows = np.resize(active, size)
        n_iter = min(chunk, opt.max_iter - done)
        part = jax.tree.map(lambda v, rows=rows: jnp.asarray(v[rows]), result)
        part = _advance(part, x0, target, args, scale, n_steps, n_iter, opt)
        for v, p in zip(result, part, strict=True):
            v[active] = np.asarray(p)[: len(active)]
        if callback:
            callback(done + n_iter, result)
    return result
