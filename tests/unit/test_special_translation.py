"""Tests for treax.special._translation (VSW translation coefficients, #34).

References: treams golden data (``tl_vsw``), live treams (oracle), treams' own unit
tests (tests/unit/test_special.py: TestTlVswA, TestTlVswrA, TestTlVswB,
TestTlVswrB) and the identity translation at ``kr = 0``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from treax import special
from treax.testing import assert_allclose_c, check_transformations, load_golden, tol

TOL = tol("special.translation")
KINDS = ("A", "B", "rA", "rB")


def table(kind):
    return getattr(special, f"tl_vsw_{kind}_table")


@pytest.mark.parametrize(
    "kind,args,expected",
    [
        ("A", (1, 0, 1, 0, 1, 0, 0), 0.903506036819270 - 4.145319872028107j),
        (
            "A",
            (14, 13, 11, -3, 12, 2, 1),
            -6.265680341371548e02 - 2.084168034177037e03j,
        ),
        ("rA", (1, 0, 1, 0, 1, 0, 0), 0.903506036819270),
        (
            "rA",
            (14, 13, 11, -3, 12 + 0j, 2, 1),
            6.853762595651612e-05 - 2.060462015430312e-05j,
        ),
        (
            "B",
            (14, 13, 11, -3, 12, 2, 1),
            -2.087226903652359e02 + 6.274791216231195e01j,
        ),
        (
            "rB",
            (14, 13, 11, -3, 12, 2, 1),
            -2.366181401015062e-04 - 7.870684079277587e-04j,
        ),
    ],
)
def test_treams_literals(kind, args, expected):
    out = complex(getattr(special, f"tl_vsw_{kind}")(*args))
    assert abs(out - expected) <= 1e-9 * abs(expected)  # treams: math.isclose


@pytest.mark.parametrize("kind", ["B", "rB"])
def test_treams_b_zero(kind):
    assert complex(getattr(special, f"tl_vsw_{kind}")(1, 0, 1, 0, 1, 0, 0)) == 0


def test_l0_zero():
    # D5: treams raises ZeroDivisionError for l = 0 or lambda = 0
    for kind in KINDS:
        f = getattr(special, f"tl_vsw_{kind}")
        assert complex(f(0, 0, 1, 0, 1.3, 0.2, 0.1)) == 0
        assert complex(f(2, 1, 0, 0, 1.3, 0.2, 0.1)) == 0


class TestGolden:
    @pytest.mark.parametrize("kind", KINDS)
    def test_tables(self, kind):
        g = load_golden("tl_vsw")
        kr = g["kr_reg"] if kind.startswith("r") else g["kr"]
        out = table(kind)(int(g["lmax"]), kr, g["theta"], g["phi"])
        assert_allclose_c(out, g[kind], **TOL)

    def test_elementwise_matches_table(self):
        g = load_golden("tl_vsw")
        lmax = int(g["lmax"])
        lv, mv = special.vsw_modes(lmax)
        b = (slice(None), None, None)
        out = special.tl_vsw_B(
            lv[:, None], mv[:, None], lv[None, :], mv[None, :],
            g["kr"][b], g["theta"][b], g["phi"][b],
        )  # fmt: skip
        assert_allclose_c(out, g["B"], **TOL)


@pytest.mark.oracle
def test_oracle_random():
    ts = pytest.importorskip("treams.special")
    rng = np.random.default_rng(34)
    lmax = 7
    lv, mv = special.vsw_modes(lmax)
    for kind in ("A", "rB"):
        kr = rng.uniform(0.5, 20) + (0.2j if kind == "A" else 0)
        theta, phi = rng.uniform(0, np.pi), rng.uniform(-np.pi, np.pi)
        ref = getattr(ts, f"tl_vsw_{kind}")(
            lv[:, None], mv[:, None], lv[None, :], mv[None, :], kr, theta, phi
        )
        assert_allclose_c(table(kind)(lmax, kr, theta, phi), ref, **TOL)


class TestProperties:
    def test_identity_at_zero(self):
        # regular translation by zero: A = identity, B = 0
        a = np.asarray(special.tl_vsw_rA_table(5, 0.0, 0.3, 0.2))
        b = np.asarray(special.tl_vsw_rB_table(5, 0.0, 0.3, 0.2))
        np.testing.assert_allclose(a, np.eye(a.shape[-1]), atol=1e-14)
        np.testing.assert_allclose(b, 0, atol=1e-14)

    def test_modes(self):
        lv, mv = special.vsw_modes(3)
        assert lv.tolist() == [1] * 3 + [2] * 5 + [3] * 7
        assert mv[:4].tolist() == [-1, 0, 1, -2]
        with pytest.raises(ValueError):
            special.tl_vsw_A_table(0, 1.0, 0.1, 0.2)

    def test_k_axis_pairs(self):
        # kr (K, P) with angles (P,) -> (K, P, N, N)
        kr = np.array([[1.0 + 0.1j, 2.0], [3.0, 4.0 + 0.2j]])
        theta, phi = np.array([0.3, 2.0]), np.array([0.1, -1.0])
        out = special.tl_vsw_A_table(3, kr, theta, phi)
        assert out.shape == (2, 2, 15, 15)
        for k in range(2):
            for p in range(2):
                ref = special.tl_vsw_A_table(3, kr[k, p], theta[p], phi[p])
                assert_allclose_c(out[k, p], ref, rtol=1e-14, atol=0)

    @pytest.mark.parametrize("kind", ["A", "rB"])
    def test_transformations(self, kind):
        rng = np.random.default_rng(6)
        kr = jnp.asarray(rng.uniform(1, 5, (2, 3)))
        theta = jnp.asarray(rng.uniform(0.3, 2.8, (3,)))
        phi = jnp.asarray(rng.uniform(-3, 3, (3,)))
        check_transformations(
            lambda k, t, p: table(kind)(2, k, t, p),
            (kr, theta, phi),
            k_axis_arg=0,
            vmap_argnums=0,
            grad_argnums=(0, 1, 2),
        )

    def test_invalid(self):
        with pytest.raises(TypeError):
            jax.jit(lambda n: special.tl_vsw_A(n, 0, 1, 0, 1.0, 0.1, 0.2))(1)
        with pytest.raises(ValueError):
            special.tl_vsw_A(-1, 0, 1, 0, 1.0, 0.1, 0.2)


# ============================================ vector cylindrical waves (#35)


class TestTlVcw:
    """treams' TestTlVcw, TestTlVcwr (tests/unit/test_special.py:1050-1062)."""

    def test_zero_for_different_kz(self):
        assert complex(special.tl_vcw(0, 0, 1, 0, 0.0, 0, 0)) == 0
        assert complex(special.tl_vcw_r(0, 0, 1, 0, 0.0, 0, 0)) == 0

    def test_values(self):
        # treams compares exactly; AMOS vs our Hankel table differ in the last bit
        ref = np.exp(11j) * complex(special.hankel1(1, 4.0))
        assert complex(special.tl_vcw(1, 2, 1, 3, 4, 5, 6)) == pytest.approx(
            ref, rel=1e-15
        )
        ref = np.exp(11j) * float(special.jv(1, 4.0))
        assert complex(special.tl_vcw_r(1, 2, 1, 3, 4, 5, 6)) == pytest.approx(
            ref, rel=1e-15
        )

    @pytest.mark.parametrize("regular", [False, True])
    def test_table_matches_elementwise(self, regular):
        s = "_r" if regular else ""
        tab = getattr(special, f"tl_vcw{s}_table")(
            4, 0.3, 2.5 + 0.1j * (not regular), 0.7, -1.2
        )
        m = np.arange(-4, 5)
        ref = getattr(special, f"tl_vcw{s}")(
            0.3, m[:, None], 0.3, m[None, :], 2.5 + 0.1j * (not regular), 0.7, -1.2
        )
        assert_allclose_c(tab, ref, rtol=1e-15, atol=0)

    @pytest.mark.oracle
    def test_oracle(self):
        ts = pytest.importorskip("treams.special")
        rng = np.random.default_rng(35)
        m = np.arange(-6, 7)
        for _ in range(5):
            kz, phi, z = rng.uniform(-1, 1, 3)
            krr = rng.uniform(0.1, 20) + 0.3j
            ref = ts.tl_vcw(kz, m[:, None], kz, m[None, :], krr, phi, z)
            assert_allclose_c(special.tl_vcw_table(6, kz, krr, phi, z), ref, **TOL)
            ref = ts.tl_vcw_r(kz, m[:, None], kz, m[None, :], krr.real, phi, z)
            assert_allclose_c(
                special.tl_vcw_r_table(6, kz, krr.real, phi, z), ref, **TOL
            )

    def test_identity_at_zero(self):
        out = np.asarray(special.tl_vcw_r_table(3, 0.4, 0.0, 0.2, 0.0))
        np.testing.assert_allclose(out, np.eye(7), atol=1e-15)

    def test_transformations(self):
        rng = np.random.default_rng(7)
        krr = jnp.asarray(rng.uniform(1, 5, (2, 3)) + 0.1j)
        kz, phi, z = (jnp.asarray(rng.uniform(-1, 1, (3,))) for _ in range(3))
        check_transformations(
            lambda r, a, p, zz: special.tl_vcw_table(3, a, r, p, zz),
            (krr, kz, phi, z),
            k_axis_arg=0,
            vmap_argnums=0,
            grad_argnums=(1, 2, 3),
        )
