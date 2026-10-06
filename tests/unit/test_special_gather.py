"""Tests for treax.special._gather (static gathers without XLA gathers).

``take_static`` must agree with ``jnp.take_along_axis`` in values and gradients,
keep scalars scalar, keep unselected ``inf``/``nan`` out of the result and its
gradient, and keep batch-sized host constants out of the compiled program.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import special
from treax.special._gather import MAX_ONEHOT, compact, take_static

CASES = [  # (shape of t, shape of idx, axis)
    ((3, 4, 5, 9), (1, 4, 5, 1), -1),
    ((3, 4, 5, 9), (3, 4, 5, 9), -1),
    ((2, 3, 7, 2), (2, 3, 1, 1), -2),
    ((5, 3, 2, 2), (5, 1, 1, 1), -3),
    ((4, 6), (4, 6), -1),
    ((6,), (1,), 0),
    ((3, 4, 9), (1, 1, 9), -1),  # same entries everywhere: plain take
    ((3, 4, 9), (1, 1, 2), -1),
    ((2, 5, 3), (2, 1, 3), 1),
    ((2, MAX_ONEHOT + 3), (2, 1), -1),  # long axis: take_along_axis
]


def _random(rng, shape):
    return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))


@pytest.mark.parametrize(("tshape", "ishape", "axis"), CASES)
def test_matches_take_along_axis(tshape, ishape, axis):
    rng = np.random.default_rng(0)
    t = _random(rng, tshape)
    idx = rng.integers(0, tshape[axis], size=ishape)
    want = jnp.take_along_axis(t, jnp.asarray(idx), axis=axis)
    got = take_static(t, idx, axis)
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)

    def loss(t, take):
        return jnp.sum(jnp.abs(take(t)) ** 2)

    g_want = jax.grad(loss)(t, lambda t: jnp.take_along_axis(t, jnp.asarray(idx), axis))
    g_got = jax.grad(loss)(t, lambda t: take_static(t, idx, axis))
    np.testing.assert_allclose(g_got, g_want, rtol=1e-14, atol=0)


def test_broadcast_indices_and_jit():
    rng = np.random.default_rng(1)
    t = _random(rng, (4, 5, 5, 3))
    idx = np.broadcast_to(rng.integers(0, 3, size=(1, 5, 5, 1)), (4, 5, 5, 1))
    want = jnp.take_along_axis(t, jnp.asarray(idx), axis=-1)
    got = jax.jit(lambda t: take_static(t, idx, -1))(t)
    np.testing.assert_array_equal(got, want)


def test_scalar_stays_scalar():
    t = jnp.arange(5.0)
    out = take_static(t, np.array([3]), 0)[0]
    assert out.shape == ()
    assert float(out) == 3.0
    assert compact(np.array(True)).shape == ()


def test_unselected_nonfinite_entries():
    t = jnp.array([[1.0, jnp.inf, jnp.nan]])
    idx = np.array([[0]])
    assert float(take_static(t, idx, -1)[0, 0]) == 1.0
    grad = jax.grad(lambda t: take_static(t, idx, -1).sum())(t)
    np.testing.assert_array_equal(grad, [[1.0, 0.0, 0.0]])


def test_compact():
    a = np.broadcast_to(np.arange(3)[None, :, None], (4, 3, 5))
    assert compact(a).shape == (1, 3, 1)
    b = np.tile(np.arange(3)[None, :], (4, 1))  # constant along axis 0, not a view
    assert compact(b).shape == (1, 3)
    c = np.arange(12).reshape(3, 4)
    assert compact(c).shape == (3, 4)


def test_rejects_float_indices():
    with pytest.raises(TypeError):
        take_static(jnp.ones(3), np.array([0.0]), 0)


def test_translation_has_no_batch_sized_constants():
    """Regression: cluster coupling at many energies compiled for minutes because the
    order gather of ``tl_vcw`` embedded (and XLA folded) index arrays of the full
    energy x mode x mode shape."""
    k, n = 64, 40
    rng = np.random.default_rng(2)
    mu = rng.integers(-2, 3, size=(1, n, 1))
    m = rng.integers(-2, 3, size=(1, 1, n))
    krr = jnp.asarray(rng.uniform(1, 5, size=(k, n, n)))
    phi = jnp.asarray(rng.uniform(0, 6, size=(1, n, n)))

    def f(krr, phi):
        return special.tl_vcw(0.0, mu, 0.0, m, krr, phi, 0.0)

    text = jax.jit(f).lower(krr, phi).as_text()
    # any constant spanning the energy axis would be >= k * n * n entries
    assert f"tensor<{k}x{n}x{n}" not in "".join(
        line for line in text.splitlines() if "stablehlo.constant" in line
    )
    assert len(text) < 2_000_000
