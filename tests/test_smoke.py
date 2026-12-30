import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import pontryagin_bellman_ddp  # noqa: E402

MU = 0.012150586  # Earth-Moon CR3BP mass ratio used in the paper


def cr3bp(x):
    r, v = x[:3], x[3:]
    d1 = jnp.linalg.norm(r - jnp.array([-MU, 0.0, 0.0]))
    d2 = jnp.linalg.norm(r - jnp.array([1.0 - MU, 0.0, 0.0]))
    ax = 2 * v[1] + r[0] - (1 - MU) * (r[0] + MU) / d1**3 - MU * (r[0] - 1 + MU) / d2**3
    ay = -2 * v[0] + r[1] - (1 - MU) * r[1] / d1**3 - MU * r[1] / d2**3
    az = -(1 - MU) * r[2] / d1**3 - MU * r[2] / d2**3
    return jnp.concatenate([v, jnp.array([ax, ay, az])])


def jacobi(x):
    r, v = x[:3], x[3:]
    d1 = jnp.linalg.norm(r - jnp.array([-MU, 0.0, 0.0]))
    d2 = jnp.linalg.norm(r - jnp.array([1.0 - MU, 0.0, 0.0]))
    u = 0.5 * (r[0] ** 2 + r[1] ** 2) + (1 - MU) / d1 + MU / d2
    return 2 * u - jnp.dot(v, v)


def test_version():
    assert pontryagin_bellman_ddp.__version__ == "0.1.0"


def test_float64_jacobian_and_jacobi_constant():
    # Second-order sensitivities need float64 and autodiff through the dynamics.
    import numpy as np
    from scipy.integrate import solve_ivp

    x0 = jnp.array([0.8, 0.0, 0.0, 0.0, 0.5, 0.0])
    a = jax.jacfwd(cr3bp)(x0)
    h = jax.hessian(lambda x: cr3bp(x)[3])(x0)
    assert a.dtype == jnp.float64 and a.shape == (6, 6)
    assert h.shape == (6, 6)

    sol = solve_ivp(
        lambda t, x: np.asarray(cr3bp(jnp.asarray(x))),
        (0.0, 1.0),
        np.asarray(x0),
        rtol=1e-12,
        atol=1e-12,
    )
    c = [float(jacobi(jnp.asarray(sol.y[:, i]))) for i in (0, -1)]
    assert abs(c[1] - c[0]) < 1e-9
