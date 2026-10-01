"""Tests for treax.map_k (#65)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import treax


def _xs(k0, radius, eps):
    tm = treax.TMatrix.sphere(2, k0, radius, [treax.Material(eps), 1.0])
    return {"ext": tm.xs_ext_avg, "sca": tm.xs_sca_avg}


K0 = jnp.linspace(0.5, 2.0, 7)
EPS = jnp.linspace(4.0, 6.0, 7) + 0.1j


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("batch_size", [1, 3, 7, 10])
def test_matches_unchunked(scan, batch_size):
    ref = _xs(K0, 0.4, EPS)
    out = treax.map_k(_xs, K0, 0.4, EPS, batch_size=batch_size, scan=scan)
    for key in ref:
        assert out[key].shape == (7,)
        np.testing.assert_allclose(out[key], ref[key], rtol=1e-13)


def test_under_jit_and_grad():
    def f(radius):
        out = treax.map_k(_xs, K0, radius, EPS, batch_size=3)  # traced: lax.map
        return jnp.sum(out["ext"])

    ref = jnp.sum(_xs(K0, 0.4, EPS)["ext"])
    np.testing.assert_allclose(jax.jit(f)(0.4), ref, rtol=1e-13)
    g = jax.grad(f)(0.4)
    h = 1e-6
    np.testing.assert_allclose(g, (f(0.4 + h) - f(0.4 - h)) / (2 * h), rtol=1e-6)


def test_invalid():
    with pytest.raises(ValueError):
        treax.map_k(_xs, K0, 0.4, EPS, batch_size=0)
