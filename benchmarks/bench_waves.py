"""E3 benchmarks (#36 [3.7]): VSW field evaluation and translation matrices.

* ``waves.field_vsw``: the scattered field ``E(r) = sum_lm a_lm N_lm(k r) + b_lm M_lm``
  of one particle at ``P`` points for ``K`` wave numbers, from ``vsw_{M,N}_table``,
  contracted with coefficients ``(K, lmax + 1, 2 lmax + 1)``. The points are processed
  in chunks of ``chunk`` points (``lax.map``), because the full table
  ``(K, P, lmax + 1, 2 lmax + 1, 3)`` does not fit in memory for large ``P``.
  One evaluation is one field point per wave number.
* ``waves.tl_vsw_pairs``: the ``A`` and ``B`` translation matrices ``(N, N)`` for
  ``P`` particle pairs and ``K`` wave numbers (2 particles: 1 pair, 100 particles:
  4950 pairs). One evaluation is one matrix element of ``A`` or ``B``.

The treams baselines evaluate the same quantities with its ufuncs.
"""

import jax
import jax.numpy as jnp
import numpy as np

from run import Case
from treax import special

# ------------------------------------------------------------ field evaluation


def _field(lmax, chunk, kr, theta, phi, a, b):
    """E (K, P, 3) in spherical components; kr (K, P), angles (P,), a, b (K, L, M)."""
    k, p = kr.shape
    n = p // chunk
    krc = kr.reshape(k, n, chunk).transpose(1, 0, 2)
    tc, pc = theta.reshape(n, chunk), phi.reshape(n, chunk)

    def one(args):
        r, t, f = args
        mm = special.vsw_M_table(lmax, r, t, f)  # (K, c, L, M, 3)
        nn = special.vsw_N_table(lmax, r, t, f)
        return jnp.einsum("kclmx,klm->kcx", nn, a) + jnp.einsum("kclmx,klm->kcx", mm, b)

    out = jax.lax.map(one, (krc, tc, pc))  # (n, K, c, 3)
    return out.transpose(1, 0, 2, 3).reshape(k, p, 3)


def _field_args(k, p, lmax, chunk):
    rng = np.random.default_rng(0)
    kr = rng.uniform(2, 30, (k, p)) + 0.01j
    theta = rng.uniform(0, np.pi, p)
    phi = rng.uniform(-np.pi, np.pi, p)
    shape = (k, lmax + 1, 2 * lmax + 1)
    a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    b = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return (lmax, chunk, kr, theta, phi, a, b)


def _field_treams(lmax, chunk, kr, theta, phi, a, b):
    import treams.special as ts

    l = np.arange(1, lmax + 1)[:, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :]
    ok = np.abs(m) <= l
    bb = (..., None, None)
    with np.errstate(all="ignore"):
        nn = ts.vsw_N(
            l, m, kr[bb], theta[None, :, None, None], phi[None, :, None, None]
        )
        mm = ts.vsw_M(
            l, m, kr[bb], theta[None, :, None, None], phi[None, :, None, None]
        )
    nn = np.where(ok[..., None], nn, 0)
    mm = np.where(ok[..., None], mm, 0)
    return np.einsum("kplmx,klm->kpx", nn, a[:, 1:]) + np.einsum(
        "kplmx,klm->kpx", mm, b[:, 1:]
    )


# ----------------------------------------------------------- translation pairs


def _pairs(k, p, lmax):
    rng = np.random.default_rng(1)
    kr = rng.uniform(1, 30, (k, p)) + 0.01j
    return (lmax, kr, rng.uniform(0, np.pi, p), rng.uniform(-np.pi, np.pi, p))


def _tl_pairs(lmax, kr, theta, phi):
    return (
        special.tl_vsw_A_table(lmax, kr, theta, phi),
        special.tl_vsw_B_table(lmax, kr, theta, phi),
    )


def _tl_treams(lmax, kr, theta, phi):
    import treams.special as ts

    lv, mv = special.vsw_modes(lmax)
    b = (..., None, None)
    args = (lv[:, None], mv[:, None], lv[None, :], mv[None, :])
    return (
        ts.tl_vsw_A(*args, kr[b], theta[b], phi[b]),
        ts.tl_vsw_B(*args, kr[b], theta[b], phi[b]),
    )


CASES = [
    Case(
        name="waves.field_vsw",
        make_inputs=_field_args,
        treax_fn=_field,
        treams_fn=_field_treams,
        grid=dict(k=[1, 16], p=[10_000, 100_000], lmax=[5, 10, 20], chunk=[1_000]),
        quick_grid=dict(k=[1], p=[10_000], lmax=[5], chunk=[1_000]),
        static_argnums=(0, 1),
        evals=lambda k, p, lmax, chunk: k * p,
        treams_max_evals=20_000,
    ),
    Case(
        name="waves.tl_vsw_pairs",
        make_inputs=_pairs,
        treax_fn=_tl_pairs,
        treams_fn=_tl_treams,
        grid=dict(k=[1, 16], p=[1, 4950], lmax=[3, 6, 10]),
        quick_grid=dict(k=[1], p=[1], lmax=[3]),
        static_argnums=(0,),
        evals=lambda k, p, lmax: 2 * k * p * (lmax * (lmax + 2)) ** 2,
        # A and B outputs above 2 GB (complex128) do not fit the benchmark machines;
        # K = 16 with all 4950 pairs at lmax = 10 would be 2 x 18 GB (chunk over K)
        skip=lambda k, p, lmax: 2 * 16 * k * p * (lmax * (lmax + 2)) ** 2 > 2e9,
        treams_max_evals=3_000_000,
    ),
]
