"""The three large examples (#63) at reduced size against treams (oracle)."""

import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = [pytest.mark.oracle, pytest.mark.filterwarnings("ignore")]


def test_large_cluster_spectrum(example):
    pytest.importorskip("treams")
    ex = example("large_cluster_spectrum")
    wl = np.linspace(400, 800, 3)
    ours = ex.compute(wl, n=8, chunk=2)["xs"]
    ref = ex.treams_reference(wl, n=8)["xs"]
    np.testing.assert_allclose(ours, ref, rtol=1e-11)


def test_inverse_design(example):
    pytest.importorskip("treams")
    ex = example("inverse_design")
    p = ex.initial(n=3)
    wl = ex.WAVELENGTHS[:2]
    val, g = ex.value_and_grad(p, jnp.asarray(2 * np.pi / wl))
    pos, radii = np.asarray(p["pos"]), np.asarray(p["radii"])
    rv, rg = ex.treams_fd_gradient(pos, radii, wavelengths=wl)
    np.testing.assert_allclose(float(val), rv, rtol=1e-12)
    ours = np.concatenate([np.ravel(g["pos"]), np.asarray(g["radii"])])
    np.testing.assert_allclose(ours, rg, rtol=1e-5, atol=1e-6 * np.abs(rg).max())
    hist = ex.compute(steps=3, wavelengths=wl)["history"]
    assert hist[-1] > hist[0]  # the ascent increases the objective


def test_metasurface_map(example):
    pytest.importorskip("treams")
    ex = example("metasurface_map")
    wl, ang = np.linspace(350, 600, 2), np.linspace(0, 0.5, 2)
    ours = ex.compute(wl, ang)["t"]
    np.testing.assert_allclose(ours, ex.treams_reference(wl, ang)["t"], rtol=1e-10)
