"""Tests for treax.special._waves: vector spherical harmonics (#30).

References: treams golden data (``vsh``), live treams (oracle), closed forms and
treams' own unit tests (tests/unit/test_special.py: TestVshX, TestVshY, TestVshZ).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import special
from treax.testing import assert_allclose_c, check_transformations, load_golden, tol

TOL = tol("special.waves")
TABLES = {"X": special.vsh_X_table, "Y": special.vsh_Y_table, "Z": special.vsh_Z_table}
SCALARS = {"X": special.vsh_X, "Y": special.vsh_Y, "Z": special.vsh_Z}
EPS = 2e-7  # treams' test tolerance (sum of absolute errors)


def lm(lmax):
    return np.arange(lmax + 1)[:, None], np.arange(-lmax, lmax + 1)[None, :]


# ---------------------------------------------------------- treams' own unit tests


class TestTreamsUnit:
    def test_z(self):
        np.testing.assert_allclose(
            special.vsh_Z(0, 0, 0.0, 0.0),
            [1j * np.sqrt(0.25 / np.pi), 0, 0],
            rtol=1e-15,
        )
        ref = 1j * special.sph_harm(3, 4, 1.0, 2j)
        assert_allclose_c(special.vsh_Z(4, 3, 2j, 1.0), [ref, 0, 0], rtol=1e-15)

    @pytest.mark.parametrize("name", ["X", "Y"])
    def test_l0(self, name):
        np.testing.assert_array_equal(SCALARS[name](0, 0, 0.0, 0.0), [0, 0, 0])

    def test_x(self):
        pre = -1j * np.sqrt(15 / (2 * 3 * 8 * np.pi)) * np.exp(1j)
        expect = pre * np.array([0, 1j * np.cos(2j), -np.cos(4j)])
        assert np.sum(np.abs(np.asarray(special.vsh_X(2, 1, 2j, 1.0)) - expect)) < EPS

    def test_y(self):
        pre = -1j * np.sqrt(15 / (2 * 3 * 8 * np.pi)) * np.exp(1j)
        expect = pre * np.array([0, np.cos(4j), 1j * np.cos(2j)])
        assert np.sum(np.abs(np.asarray(special.vsh_Y(2, 1, 2j, 1.0)) - expect)) < EPS


# ------------------------------------------------------------------------ golden


class TestGolden:
    @pytest.mark.parametrize("name", ["X", "Y", "Z"])
    @pytest.mark.parametrize("tag", ["", "_c"])
    def test_tables(self, name, tag):
        g = load_golden("vsh")
        out = TABLES[name](int(g["lmax"]), g["theta" + tag], g["phi" + tag])
        assert_allclose_c(out, g[name + tag], **TOL)

    def test_scalar(self):
        g = load_golden("vsh")
        lmax = int(g["lmax"])
        l, m = lm(lmax)  # noqa: E741
        for name in "XYZ":
            out = SCALARS[name](
                l, m, g["theta"][:, None, None], g["phi"][:, None, None]
            )
            assert_allclose_c(out, g[name], **TOL)


@pytest.mark.oracle
# treams' vsh_Z calls the deprecated scipy.special.sph_harm
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_oracle_random():
    ts = pytest.importorskip("treams.special")
    rng = np.random.default_rng(30)
    theta = np.concatenate([rng.uniform(-1, 7, 10), [0.0, np.pi]])
    phi = rng.uniform(-np.pi, np.pi, theta.size)
    l, m = lm(10)  # noqa: E741
    inside = (np.abs(m) <= l)[..., None]
    for name in "XYZ":
        with np.errstate(all="ignore"):  # treams: lgamma pole for |m| > l
            f = getattr(ts, f"vsh_{name}")
            ref = f(l, m, theta[:, None, None], phi[:, None, None])
        ref = np.where(inside, ref, 0)  # D27: treams gives NaN for |m| > l
        assert_allclose_c(TABLES[name](10, theta, phi), ref, **TOL)


# ------------------------------------------------------------------ properties


class TestProperties:
    def test_outside_zero(self):
        # D27: treams returns NaN for |m| > l (lgamma pole times 0); treax returns 0
        for name in "XYZ":
            out = np.asarray(SCALARS[name](3, 5, 0.4, 0.2))
            np.testing.assert_array_equal(out, [0, 0, 0])

    def test_orthonormal(self):
        # int X_lm . conj(X_l'm') dOmega = delta; same for Y, Z; X . Y* = 0 pointwise
        # integrated. Gauss-Legendre in cos(theta), trapezoid in phi.
        lmax = 4
        x, w = np.polynomial.legendre.leggauss(24)
        theta = np.arccos(x)[:, None]
        phi = np.linspace(0, 2 * np.pi, 24, endpoint=False)[None, :]
        wts = w[:, None] * (2 * np.pi / 24)
        l, m = lm(lmax)  # noqa: E741
        inside = (np.abs(m) <= l).ravel()
        for name in "XYZ":
            t = np.asarray(TABLES[name](lmax, theta, phi)).reshape(24, 24, -1, 3)
            gram = np.einsum("ab,abic,abjc->ij", wts, t, t.conj())
            ok = inside & ((np.arange(inside.size) >= 2 * lmax + 1) | (name == "Z"))
            np.testing.assert_allclose(
                gram[np.ix_(ok, ok)], np.eye(ok.sum()), atol=1e-12
            )
        tx = np.asarray(TABLES["X"](lmax, theta, phi)).reshape(24, 24, -1, 3)
        ty = np.asarray(TABLES["Y"](lmax, theta, phi)).reshape(24, 24, -1, 3)
        np.testing.assert_allclose(
            np.einsum("ab,abic,abjc->ij", wts, tx, ty.conj()), 0, atol=1e-12
        )

    def test_shapes(self):
        out = special.vsh_X_table(3, np.zeros((4, 2)), 0.3)
        assert out.shape == (4, 2, 4, 7, 3)
        assert out.dtype == jnp.complex128
        assert special.vsh_Y(np.array([1, 2]), 0, 0.5, np.zeros((3, 1))).shape == (
            3,
            2,
            3,
        )

    def test_invalid(self):
        with pytest.raises(ValueError):
            special.vsh_X(-1, 0, 0.3, 0.1)
        with pytest.raises(TypeError):
            jax.jit(lambda l: special.vsh_X(l, 0, 0.3, 0.1))(1)  # noqa: E741


class TestTransformations:
    @pytest.mark.parametrize("name", ["X", "Y", "Z"])
    def test_transformations(self, name):
        rng = np.random.default_rng(1)
        theta = jnp.asarray(rng.uniform(0.2, 2.9, (3, 4)))
        phi = jnp.asarray(rng.uniform(-3, 3, (4,)))
        check_transformations(
            lambda t, p: TABLES[name](5, t, p),
            (theta, phi),
            k_axis_arg=0,
            vmap_argnums=0,
            grad_argnums=(0, 1),
        )

    def test_grad_at_poles(self):
        for th in (0.0, np.pi):
            g = jax.grad(
                lambda t: jnp.sum(jnp.abs(special.vsh_X_table(4, t, 0.3)) ** 2)
            )(jnp.asarray(th))
            assert np.isfinite(float(g))
