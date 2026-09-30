"""Gradient checks for every special function (#28).

Every special function with continuous arguments has an analytic derivative: a
``custom_jvp`` for the order tables and ``erfc``/``wofz``/``exp1``/``csqrt``/
``incgamma``/``intkambe`` (the recurrences and ``where`` branches would otherwise be
differentiated), plain autodiff for the Legendre recursion, the Wigner d table and the
coordinate transforms (verified here to be accurate).

``jax.test_util.check_grads`` compares forward and reverse mode, orders 1 and 2, with
finite differences. Its tolerance is absolute, so each function is divided by a fixed
scale (its largest value at the test point): the checks are relative to the size of
the table. Gradients at singular or masked points are checked to be finite (and,
where known, exact).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from treax import special

ZC = jnp.array([0.7 + 0.3j, 2.5 - 1.2j, 6.0 + 0.5j])
XR = jnp.array([0.3, 1.7, 4.2])
XL = jnp.array([-0.6, 0.1, 0.8])  # inside (-1, 1) for the Legendre functions

SMOOTH = {
    "csqrt": (special.csqrt, (ZC,)),
    "erfc_complex": (special.erfc, (ZC,)),
    "erfc_real": (special.erfc, (XR,)),
    "wofz": (special.wofz, (ZC,)),
    "exp1_complex": (special.exp1, (ZC,)),
    "exp1_real": (special.exp1, (XR,)),
    "incgamma_int": (lambda z: special.incgamma_table(-3, 3, z), (ZC,)),
    "incgamma_half": (lambda z: special.incgamma_table(-3, 3, z, half=True), (ZC,)),
    "spherical_jn": (lambda z: special.spherical_jn_table(6, z), (ZC,)),
    "spherical_yn": (lambda z: special.spherical_yn_table(6, z), (ZC,)),
    "spherical_hankel1": (lambda z: special.spherical_hankel1_table(6, z), (ZC,)),
    "spherical_hankel2_d": (lambda z: special.spherical_hankel2_d_table(6, z), (ZC,)),
    "spherical_jn_real": (lambda z: special.spherical_jn_table(6, z), (XR,)),
    "jv": (lambda z: special.jv_table(5, z), (ZC,)),
    "yv": (lambda z: special.yv_table(5, z), (ZC,)),
    "hankel1": (lambda z: special.hankel1_table(5, z), (ZC,)),
    "hankel2_d": (lambda z: special.hankel2_d_table(5, z), (ZC,)),
    "jv_real": (lambda z: special.jv_table(5, z), (XR,)),
    "lpmv_real": (lambda x: special.lpmv_table(5, x), (XL,)),
    "lpmv_complex": (lambda x: special.lpmv_table(5, x), (ZC,)),
    "lpmv_normalized": (lambda x: special.lpmv_table(5, x, normalized=True), (XL,)),
    "pi_fun": (lambda x: special.pi_fun_table(5, x), (XL,)),
    "tau_fun": (lambda x: special.tau_fun_table(5, x), (XL,)),
    "sph_harm": (lambda p, t: special.sph_harm_table(5, p, t), (XR, XL + 1.0)),
    "car2sph": (special.car2sph, (jnp.array([[0.3, -1.2, 0.8], [1.0, 2.0, -0.5]]),)),
    "vcar2sph": (
        special.vcar2sph,
        (
            jnp.array([[1.0 + 0.5j, -0.3j, 2.0], [0.2, 1.0, -1.0 + 1j]]),
            jnp.array([[0.3, -1.2, 0.8], [1.0, 2.0, -0.5]]),
        ),
    ),
    "wignersmalld": (lambda t: special.wignersmalld_table(6, t), (XR,)),
    "wignersmalld_complex": (lambda t: special.wignersmalld_table(4, t), (ZC * 0.5,)),
    # z and eta: series seeds (|eta| < 0.5 recursion, >= 0.5 series for n <= -4)
    "intkambe": (
        lambda z, e: special.intkambe_table(-6, 4, z, e),
        (ZC, jnp.array([0.8 + 0.1j, 0.45 - 0.05j, 1.3 + 0j])),
    ),
    "intkambe_real": (
        lambda z, e: special.intkambe_table(-6, 4, z, e),
        (XR, jnp.array([0.8, 0.45, 1.3])),
    ),
}


def _scaled(f, args):
    """``f / s`` with a fixed scale ``s = max |f(args)|`` (a constant, not traced)."""
    s = float(np.max(np.abs(np.asarray(f(*args)))))
    # jitted: check_grads evaluates many jvp/vjp compositions, eager would re-trace
    # the recurrences every time
    return jax.jit(lambda *a: f(*a) / s)


#: second-order checks that take 5-11 s each (compiling nested JVPs of the seeds);
#: run with --runslow. jv_real, incgamma_int and wignersmalld cover the same code at
#: order 2; intkambe keeps its order-1 check.
SLOW_ORDER2 = {
    "hankel1",
    "hankel2_d",
    "yv",
    "jv",
    "incgamma_half",
    # 20-50 s each: the nested JVPs of the Kambe recursions and the complex Wigner d
    "intkambe",
    "intkambe_real",
    "wignersmalld_complex",
}


def _params():
    for name in sorted(SMOOTH):
        yield pytest.param(name, 1, id=f"1-{name}")
        marks = [pytest.mark.slow] if name in SLOW_ORDER2 else []
        yield pytest.param(name, 2, id=f"2-{name}", marks=marks)


@pytest.mark.parametrize("name,order", list(_params()))
def test_check_grads(name, order):
    f, args = SMOOTH[name]
    # central differences with eps = 1e-5 are accurate to ~1e-9 relative here; the
    # analytic derivatives agree with them to ~2e-9 (relative to the table size)
    check_grads(
        _scaled(f, args),
        args,
        order=order,
        modes=("fwd", "rev"),
        eps=1e-5,
        atol=1e-6,
        rtol=1e-6,
    )


# ------------------------------------------------ singular and masked points


def _jvp(f, z, dz=1.0):
    z = jnp.asarray(z)
    return jax.jvp(f, (z,), (jnp.asarray(dz, z.dtype),))


@pytest.mark.parametrize("z", [0.0, 0j])
def test_bessel_at_zero(z):
    # values are finite at z = 0 (j_n, J_m), so are the derivatives:
    # j_0' = 0, j_1' = 1/3; J_0' = 0, J_1' = 1/2, J_{-1}' = -1/2
    _, t = _jvp(lambda x: special.spherical_jn_table(3, x), z)
    np.testing.assert_allclose(np.asarray(t), [0, 1 / 3, 0, 0], atol=1e-15)
    _, t = _jvp(lambda x: special.jv_table(2, x), z)
    np.testing.assert_allclose(np.asarray(t), [0, -0.5, 0, 0.5, 0], atol=1e-15)
    g = jax.grad(lambda x: special.spherical_jn(1, x))(0.0)
    assert float(g) == pytest.approx(1 / 3, rel=1e-15)


def test_incgamma_at_zero():
    # d/dz Gamma(n, z) = -z^(n-1) e^-z: -1 for n = 1, 0 for n > 1 at z = 0
    _, t = _jvp(lambda x: special.incgamma_table(1, 3, x), 0.0)
    np.testing.assert_array_equal(np.asarray(t), [-1.0, 0.0, 0.0])
    _, t = _jvp(lambda x: special.incgamma_table(0, 2, x, half=True), 0.0)
    assert np.all(np.isfinite(np.asarray(t)[1:]))


@pytest.mark.parametrize("x", [1.0, -1.0, 1 - 1e-9])
def test_legendre_at_poles(x):
    # |x| = 1: w = sqrt(1 - x^2) = 0 (masked branches); P_l^0 is a polynomial there
    for f in (special.lpmv_table, special.pi_fun_table, special.tau_fun_table):
        _, t = _jvp(lambda v, f=f: f(4, v), x)
        assert np.all(np.isfinite(np.asarray(t)))
        g = jax.grad(lambda v, f=f: jnp.sum(f(4, v)))(jnp.asarray(x))
        assert np.isfinite(float(g))
    # d/dx P_l(x) at x = 1 is l (l + 1) / 2
    if x == 1.0:
        _, t = _jvp(lambda v: special.lpmv_table(4, v), x)
        np.testing.assert_allclose(np.asarray(t)[:, 4], [0, 1, 3, 6, 10], rtol=1e-13)


@pytest.mark.parametrize("theta", [0.0, np.pi])
def test_sph_harm_at_poles(theta):
    g = jax.grad(lambda t: jnp.sum(jnp.abs(special.sph_harm_table(4, 0.3, t)) ** 2))(
        jnp.asarray(theta)
    )
    assert np.isfinite(float(g))


def test_erfc_exp1_masked_branches():
    # points where different expansions meet (series / continued fraction /
    # asymptotic) and signed zeros on the cut: finite first and second derivatives
    for f in (special.erfc, special.wofz, special.exp1):
        for z in [1e-8 + 0j, 2.0 + 0j, 4.9 + 0.1j, 40 + 0j, -3 + 0j, -3 - 0j]:
            g = jax.jvp(lambda v, f=f: jax.jvp(f, (v,), (jnp.ones_like(v),))[1],
                        (jnp.asarray(z),), (jnp.asarray(1 + 0j),))[1]  # fmt: skip
            assert np.isfinite(complex(g)), (f.__name__, z)


def test_intkambe_at_zero():
    # I_n is even in z, so dI_n/dz = 0 at z = 0 where I_n is finite (n <= -2); the
    # rule -z I_{n+2} alone would give 0 * inf = nan for n = -3, -2 (I_-1 = I_0 = inf)
    _, t = jax.jvp(
        lambda z: special.intkambe_table(-7, -2, z, 0.9),
        (jnp.asarray(0.0),),
        (jnp.asarray(1.0),),
    )
    np.testing.assert_array_equal(np.asarray(t), 0.0)
    # d/deta stays the integrand: -eta^n exp(1 / (2 eta^2)) at z = 0
    _, t = jax.jvp(
        lambda e: special.intkambe_table(-4, -2, 0.0, e),
        (jnp.asarray(0.9),),
        (jnp.asarray(1.0),),
    )
    ref = -(0.9 ** np.arange(-4, -1)) * np.exp(1 / (2 * 0.81))
    np.testing.assert_allclose(np.asarray(t), ref, rtol=1e-14)


def test_exp1_pole():
    # E1 has a logarithmic singularity at 0: dE1/dz = -exp(-z)/z = -inf there
    _, t = _jvp(special.exp1, 0.0)
    assert float(t) == -np.inf
