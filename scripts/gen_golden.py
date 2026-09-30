"""Generate golden reference data from treams into tests/golden/*.npz.

Requires the `oracle` extra (`uv sync --extra oracle`). Each kernel issue adds a
generator function here and commits the resulting .npz. Size policy: every file must
stay below 1 MB (`treax.testing.MAX_GOLDEN_BYTES`); writing a larger file fails.
Generators must be deterministic (fixed seeds).

Usage:
    uv run python scripts/gen_golden.py [name ...]          # (re)generate
    uv run python scripts/gen_golden.py --check [name ...]  # verify committed data

`--check` regenerates the data in memory with the installed treams and compares it with
the committed files (`treax.testing.RTOL_TIGHT`); it exits nonzero on any mismatch,
missing file or unknown generator. Files named `mp_*.npz` are mpmath caches written by
`treax.testing.mp_reference` and are not handled here.
"""

import argparse
import io
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import treams
import treams.coeffs
import treams.lattice

from treax.testing import ATOL_ZERO, MAX_GOLDEN_BYTES, RTOL_TIGHT, assert_allclose_c

OUT = Path(__file__).resolve().parents[1] / "tests" / "golden"
GENERATORS = {}
META_KEYS = {"treams_version"}


def generator(fn):
    GENERATORS[fn.__name__] = fn
    return fn


@generator
def coord():
    """special/_coord.pyx point and vector transforms (#29), incl. origin and axes."""
    rng = np.random.default_rng(42)
    car = rng.normal(size=(64, 3))
    car[0] = 0.0
    car[1] = [0.0, 0.0, -1.0]
    car[2] = [0.0, 0.0, 2.0]
    car[3] = [-1.5, 0.0, 0.3]
    car[4] = [-1.5, -0.0, 0.3]
    vec = rng.normal(size=(64, 3)) + 1j * rng.normal(size=(64, 3))
    vec_real = rng.normal(size=(64, 3))
    sp = treams.special
    cyl = sp.car2cyl(car)
    sph = sp.car2sph(car)
    pol = sp.car2pol(car[:, :2])
    out = {"car": car, "vec": vec, "vec_real": vec_real}
    for name in ("car2sph", "car2cyl", "cyl2car", "cyl2sph", "sph2car", "sph2cyl"):
        src = {"car": car, "cyl": cyl, "sph": sph}[name[:3]]
        out[name] = getattr(sp, name)(src)
    out["car2pol"] = pol
    out["pol2car"] = sp.pol2car(pol)
    for name in (
        "vcar2cyl",
        "vcar2sph",
        "vcyl2car",
        "vcyl2sph",
        "vsph2car",
        "vsph2cyl",
    ):
        pos = {"car": car, "cyl": cyl, "sph": sph}[name[1:4]]
        out[name] = getattr(sp, name)(vec, pos)
        out[name + "_real"] = getattr(sp, name)(vec_real, pos)
    out["vcar2pol"] = sp.vcar2pol(vec[:, :2], car[:, :2])
    out["vpol2car"] = sp.vpol2car(vec[:, :2], pol)
    return out


def _erfc_points():
    """Complex points for erfc/wofz: all quadrants, |z| in [1e-8, 30], plus edges.

    Points where |Im(z)^2 - Re(z)^2| > 650 are dropped (the values overflow or
    underflow, and scipy's overflow threshold is not part of the contract).
    """
    rng = np.random.default_rng(19)
    n = 1000
    z = 10 ** rng.uniform(-8, 1.5, n) * np.exp(1j * rng.uniform(-np.pi, np.pi, n))
    z = z[np.abs(z.imag**2 - z.real**2) < 650]
    axis = np.array([0.0, 1e-8, 0.3, 1.0, 2.0, 5.5, 8.0, 12.0, 25.0])
    axis = np.concatenate([axis, -axis])
    edges = np.concatenate(
        [
            axis + 0j,
            axis - 0j,  # lower side of the real axis (signed zero)
            1j * axis,
            -0.0 + 1j * axis,
            [7.9 + 0.01j, 8.1 + 0.01j, 3 + 0.049j, 3 + 0.051j, 1e-3 + 1e-4j],
        ]
    )
    return np.concatenate([z, edges])


@generator
def erfc():
    from scipy import special as sc

    z = _erfc_points()
    x = np.concatenate([np.linspace(-6, 26, 65), [0.0, -0.0, 1e-8]])
    # treams' only use of erfc(sqrt(z)): incgamma(1/2, z), _integrals.pyx:49;
    # includes both sides of the branch cut on the negative real axis
    zi = np.array(
        [4, 0.5, 1 + 1j, 1 - 1j, -1 - 1j, -1 + 1j, -4 + 0j, complex(-4, -0.0), 3j]
    )
    return {
        "z": z,
        "erfc": sc.erfc(z),
        "wofz": sc.wofz(z),
        "x": x,
        "erfc_real": sc.erfc(x),
        "wofz_real": sc.wofz(x),
        "incgamma_z": zi,
        "incgamma_half": treams.special.incgamma(0.5, zi),
    }


def _csqrt_edge_inputs():
    """Complex edge grid: signed zeros, branch cut, huge/tiny moduli, inf, nan.

    Tiny moduli stay above the range where C csqrt returns subnormals (XLA flushes
    those to zero; see ``treax.special.csqrt``).
    """
    vals = [0.0, 1.0, 4.0, 3.0, 1e-300, 1e-200, 1e300, 1e308, 1.7e308, np.inf]
    vals = vals + [-v for v in vals] + [np.nan]
    return np.array([complex(a, b) for a in vals for b in vals])


@generator
def misc():
    """special/_misc.pyx helpers (#18). treams declares them cdef only, so the
    references are the C library functions treams calls (C csqrt through NumPy, libc
    lgamma through ``math``) plus ``treams.special.sph_harm``, which combines lgamma,
    csqrt and minusonepow (_waves.pyx:40-75)."""
    import math

    rng = np.random.default_rng(18)
    z_rand = (rng.normal(size=256) + 1j * rng.normal(size=256)) * 10.0 ** rng.uniform(
        -150, 150, 256
    )
    csqrt_z = np.concatenate([_csqrt_edge_inputs(), z_rand])
    # sqrt(a!/b!) exactly as treams' _waves.pyx:72 evaluates it
    fr_a, fr_b = (x.ravel() for x in np.meshgrid(np.arange(41), np.arange(41)))
    fr_a = np.concatenate([fr_a, [100, 170, 200, 50, -1, 3, -2]])
    fr_b = np.concatenate([fr_b, [100, 30, 180, 200, 2, -1, -3]])

    def _fr(a, b):
        try:
            return math.exp(0.5 * (math.lgamma(a + 1) - math.lgamma(b + 1)))
        except ValueError:  # math.lgamma raises at poles; libc returns inf
            la = math.inf if a < 0 else math.lgamma(a + 1)
            lb = math.inf if b < 0 else math.lgamma(b + 1)
            return math.exp(0.5 * (la - lb)) if la != lb else math.nan

    fr_ref = np.array([_fr(int(a), int(b)) for a, b in zip(fr_a, fr_b, strict=True)])
    # ipow: exponentiation by squaring on C long, wraps modulo 2**64
    ip_base = np.array([0, 1, -1, 2, -2, 3, 7, -5, 10, 2, 3, 12345], dtype=np.int64)
    ip_exp = np.array([0, 5, 7, 10, 3, 0, 20, 5, 18, 63, 41, 9], dtype=np.int64)
    ip_ref = np.array(
        [
            (int(b) ** int(e) + 2**63) % 2**64 - 2**63
            for b, e in zip(ip_base, ip_exp, strict=True)
        ],
        dtype=np.int64,
    )
    # sph_harm(l, l, phi, theta) with complex theta: N_ll (-1)^l (2l-1)!! w^l e^{il phi}
    # with w = csqrt(1 - cos(theta)^2) (clpmv) and N_ll ~ sqrt(0!/(2l)!) (csph_harm)
    sh_l = np.array([0, 1, 2, 3, 5, 8, 10])
    sh_theta = np.concatenate(
        [
            rng.normal(size=12) + 1j * rng.normal(size=12),
            [1j, -1j, 2j, np.pi + 1j, np.pi - 1j, 0.3 + 0j, 0.3 - 0.2j],
        ]
    )
    sh_phi = rng.uniform(-np.pi, np.pi, sh_theta.size)
    sh_ref = treams.special.sph_harm(
        sh_l[:, None], sh_l[:, None], sh_phi, sh_theta
    ).astype(complex)
    return {
        "csqrt_z": csqrt_z,
        "csqrt": np.sqrt(csqrt_z),
        "fr_a": fr_a,
        "fr_b": fr_b,
        "factorial_ratio_sqrt": fr_ref,
        "ipow_base": ip_base,
        "ipow_exp": ip_exp,
        "ipow": ip_ref,
        "sph_harm_l": sh_l,
        "sph_harm_phi": sh_phi,
        "sph_harm_theta": sh_theta,
        "sph_harm_ll": sh_ref,
    }


def bessel_sph_inputs():
    """Arguments for the spherical Bessel golden data (#22), shared with the tests.

    Random |z| in [1e-6, 1e3] in all four quadrants with |Im z| <= 60, plus the real
    axis (both signs of zero imaginary part), the imaginary axis and small |z|.
    """
    rng = np.random.default_rng(22)
    r = 10.0 ** rng.uniform(-6, 3, 64)
    th = rng.uniform(-np.pi, np.pi, 64)
    z = r * np.exp(1j * th)
    z = z[np.abs(z.imag) <= 60]
    edge = [
        2 + 1j, 3 + 4j, 4 + 1j, 0.5, 3.0, 25.0, 80.0, -2.0, -7.5, 1e-3, 1e-6,
        complex(-2, 0.0), complex(-2, -0.0), complex(3, -0.0), 20j, -20j, 5 - 45j,
        -60 + 30j, 1e-5 + 1e-5j, 61 + 20j,
    ]  # fmt: skip
    return np.concatenate([z, np.array(edge, dtype=complex)])


@generator
def bessel_sph():
    """special/_bessel.pyx:34-56 and scipy spherical_jn/yn as re-exported by treams."""
    z = bessel_sph_inputs()
    n = np.arange(31)
    zc = z[:, None]
    x = np.array([0.0, 0.5, 3.0, 25.0, 80.0, -2.0, -7.5, 1e-3, 1e-6, 150.0])[:, None]
    out = {"z": z, "x": x[:, 0], "nmax": np.array(30)}
    sp = treams.special
    for name, f in [
        ("jn", sp.spherical_jn),
        ("yn", sp.spherical_yn),
        ("jn_d", sp.spherical_jn_d),
        ("yn_d", sp.spherical_yn_d),
        ("h1", sp.spherical_hankel1),
        ("h2", sp.spherical_hankel2),
        ("h1_d", sp.spherical_hankel1_d),
        ("h2_d", sp.spherical_hankel2_d),
    ]:
        out[name] = np.asarray(f(n, zc), dtype=complex)
    for name, f in [
        ("jn", sp.spherical_jn),
        ("yn", sp.spherical_yn),
        ("jn_d", sp.spherical_jn_d),
        ("yn_d", sp.spherical_yn_d),
    ]:
        with np.errstate(all="ignore"):
            out[f"{name}_real"] = np.asarray(f(n, x), dtype=float)
    return out


def bessel_cyl_inputs():
    """Arguments for the cylindrical Bessel golden data (#23), shared with the tests.

    Random |z| in [1e-6, 1e3] in all four quadrants with |Im z| <= 60, plus the real
    axis (both signs of zero imaginary part), the imaginary axis, small |z| and z = 0.
    """
    rng = np.random.default_rng(23)
    r = 10.0 ** rng.uniform(-6, 3, 64)
    th = rng.uniform(-np.pi, np.pi, 64)
    z = r * np.exp(1j * th)
    z = z[np.abs(z.imag) <= 60]
    edge = [
        2 + 1j, 3 + 4j, 4 + 1j, 0.5, 3.0, 25.0, 80.0, -2.0, -7.5, 1e-3, 1e-6, 0j,
        complex(-2, 0.0), complex(-2, -0.0), complex(3, -0.0), 20j, -20j, 5 - 45j,
        -60 + 30j, 1e-5 + 1e-5j, 61 + 20j, 500 + 200j, -500 - 1j,
    ]  # fmt: skip
    return np.concatenate([z, np.array(edge, dtype=complex)])


@generator
def bessel_cyl():
    """special/_bessel.pyx:13-62 jv_d etc.; scipy jv/yv/hankel1/2 (re-exported)."""
    z = bessel_cyl_inputs()
    mmax = 30
    m = np.arange(-mmax, mmax + 1)
    zc = z[:, None]
    x = np.array(
        [0.0, 0.5, 3.0, 25.0, 80.0, -2.0, -7.5, 1e-3, 1e-6, 150.0, -0.0]
    )[:, None]  # fmt: skip
    out = {"z": z, "x": x[:, 0], "mmax": np.array(mmax)}
    sp = treams.special
    with np.errstate(all="ignore"):
        for name, f in [
            ("jv", sp.jv),
            ("yv", sp.yv),
            ("jv_d", sp.jv_d),
            ("yv_d", sp.yv_d),
            ("h1", sp.hankel1),
            ("h2", sp.hankel2),
            ("h1_d", sp.hankel1_d),
            ("h2_d", sp.hankel2_d),
        ]:
            out[name] = np.asarray(f(m, zc), dtype=complex)
        real_fns = [("jv", sp.jv), ("yv", sp.yv), ("jv_d", sp.jv_d), ("yv_d", sp.yv_d)]
        for name, f in real_fns:
            out[f"{name}_real"] = np.asarray(f(m, x), dtype=float)
    return out


def exp1_edge_inputs():
    """Edge inputs for E1 (#20): pole, both sides of the cut, large |z|, overflow."""
    return np.array(
        [
            0j,
            complex(-0.0, 0.0),
            1e-300 + 0j,
            2 + 4j,  # treams tests/unit/test_special.py:34
            -3 + 0j,  # incgamma(0, ...) 'zero_negreal', test_special.py:23-24
            complex(-3, -0.0),
            complex(-3, 1e-300),
            complex(-3, -1e-300),
            -39.9 + 0j,
            complex(-39.9, -0.0),
            -45 + 0j,
            4.855 + 0j,  # scipy's worst point (D14)
            5.0 + 0j,
            40.0 + 0j,
            700 + 0j,
            800 + 0j,
            -700 + 0j,
            -800 + 0j,  # overflow: treams gives nan + nan j (D15)
            1e5j,
            -1e5j,
            1e300 + 1e300j,
            complex(np.inf, 0),
            complex(-np.inf, 0),
            complex(np.nan, 0),
            complex(0, np.inf),
        ]
    )


@generator
def exp1():
    rng = np.random.default_rng(20)
    n = 1500
    r = np.exp(rng.uniform(np.log(1e-4), np.log(1e3), n))
    z = r * np.exp(1j * rng.uniform(-np.pi, np.pi, n))
    # close to the negative real axis (branch cut), both sides
    m = 300
    zc = -np.exp(rng.uniform(np.log(1e-2), np.log(1e2), m)) + 1j * rng.choice(
        [-1, 1], m
    ) * np.exp(rng.uniform(np.log(1e-12), np.log(1.0), m))
    z = np.concatenate([z, zc, exp1_edge_inputs()])
    x = np.concatenate(
        [np.exp(rng.uniform(np.log(1e-4), np.log(700), 200)), [0.0, -3.0, np.inf]]
    )
    with np.errstate(invalid="ignore"):
        # E1(z) = incgamma(0, z): treams calls scipy's exp1 (_integrals.pyx:45)
        return {
            "z": z,
            "exp1_z": treams.special.incgamma(0, z),
            "x": x,
            "exp1_x": treams.special.incgamma(0, x),
        }


@generator
def legendre():
    """special/_waves.pyx:30-155: lpmv, sph_harm, pi_fun, tau_fun (#24).

    Tables for l <= 20, m in [-20, 20]; entries with |m| > l are included as treams
    returns them (0, or NaN for sph_harm, or P_l^{-l}/2 for tau_fun(l, -l-1)).
    """
    rng = np.random.default_rng(24)
    lmax = 20
    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :]
    x = np.concatenate(
        [rng.uniform(-1, 1, 12), [0.0, 1.0, -1.0, 1 - 1e-9, -0.5, 1.5, -2.0]]
    )
    xc = np.concatenate(
        [
            rng.normal(size=12) + 1j * rng.normal(size=12),
            [1.5 + 0j, complex(1.5, -0.0), -1.3 + 0j, complex(-1.3, -0.0), 0.3 + 0j],
            [4j, 1 + 0j, -1 + 0j, np.cos(1 + 1j), 1.3 - 3j],
        ]
    )
    theta = np.concatenate([rng.uniform(-1, 4, 10), [0.0, np.pi, 1e-8, np.pi / 2]])
    phi = rng.uniform(-np.pi, np.pi, theta.size)
    thetac = np.concatenate([rng.normal(size=10) + 1j * rng.normal(size=10), [4j, 1j]])
    phic = rng.uniform(-np.pi, np.pi, thetac.size)
    sp = treams.special
    out = {"lmax": np.array(lmax), "x": x, "xc": xc, "theta": theta, "phi": phi}
    out.update(thetac=thetac, phic=phic)
    with np.errstate(all="ignore"):
        for tag, arg in [("", x), ("_c", xc)]:
            a = arg[:, None, None]
            out["lpmv" + tag] = sp.lpmv(m, l, a)
            out["pi" + tag] = sp.pi_fun(l, m, a)
            out["tau" + tag] = sp.tau_fun(l, m, a)
        out["sph_harm"] = sp.sph_harm(m, l, phi[:, None, None], theta[:, None, None])
        out["sph_harm_c"] = sp.sph_harm(
            m, l, phic[:, None, None], thetac[:, None, None]
        )
    return out


@generator
def wignerd():
    """special/_wignerd.pyx: wignersmalld and wignerd tables for l <= 8 (#26).

    ``d[i, l, m + 8, k + 8]``; treams is accurate at these degrees and angles (it
    loses digits at l >~ 30 and for theta -> 0, D26). Includes theta = 0, pi, 2 pi
    and negative angles.
    """
    rng = np.random.default_rng(26)
    lmax = 8
    l = np.arange(lmax + 1)[:, None, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[:, None]
    k = m.T
    theta = np.concatenate(
        [rng.uniform(-7, 7, 10), [0.0, np.pi, 2 * np.pi, -np.pi / 2, 0.05]]
    )
    theta_c = np.array([0.5 + 0.3j, 2 - 0.5j, 1j, -0.7j, 7 + 1j])
    phi = rng.uniform(-np.pi, np.pi, theta.size)
    psi = rng.uniform(-np.pi, np.pi, theta.size)
    sp = treams.special
    t = theta[:, None, None, None]
    return {
        "lmax": np.array(lmax),
        "theta": theta,
        "d": sp.wignersmalld(l, m, k, t),
        "theta_c": theta_c,
        "d_c": sp.wignersmalld(l, m, k, theta_c[:, None, None, None]),
        "phi": phi,
        "psi": psi,
        "D": sp.wignerd(l, m, k, phi[:, None, None, None], t, psi[:, None, None, None]),
    }


@generator
def intkambe():
    """treams' intkambe (_integrals.pyx:55-254), orders -10..10 (#27).

    Only where treams itself is accurate: 0.45 <= |eta| <= 0.9 (its 21-term series
    loses digits for smaller eta, D4, and its downward recursion for larger eta, D23)
    and Re(z eta) >= 0 (branch of its odd orders, D24).
    """
    rng = np.random.default_rng(27)
    n = 80
    z = rng.uniform(0.1, 8, n) * np.exp(1j * rng.uniform(-1.2, 1.2, n))
    eta = rng.uniform(0.45, 0.9, n) * np.exp(1j * rng.uniform(-0.3, 0.3, n))
    keep = np.real(z * eta) >= 0
    z, eta = z[keep], eta[keep]
    x = np.linspace(0.1, 8, 25)
    eta_real = np.linspace(0.45, 0.9, 25)
    orders = np.arange(-10, 11)
    ik = treams.special.intkambe
    return {
        "orders": orders,
        "z": z,
        "eta": eta,
        "complex": ik(orders[None, :], z[:, None], eta[:, None]),
        "x": x,
        "eta_real": eta_real,
        "real": ik(orders[None, :], x[:, None], eta_real[:, None]),
    }


@generator
def wigner3j():
    """special/_wigner3j.pyx: dense table for j1, j2 <= 5 (#25), plus random large j.

    ``table[j1, j2, j3, m1 + 5, m2 + 5]`` with ``m3 = -m1 - m2``, like
    ``treax.special.wigner3j_table(5)``.
    """
    lmax = 5
    r = np.arange(lmax + 1)
    m = np.arange(-lmax, lmax + 1)
    j1, j2, j3, m1, m2 = np.meshgrid(r, r, np.arange(2 * lmax + 1), m, m, indexing="ij")
    rng = np.random.default_rng(25)
    b1 = rng.integers(0, 80, 400)
    b2 = rng.integers(0, 80, 400)
    b3 = rng.integers(np.abs(b1 - b2), b1 + b2 + 1)
    a1 = rng.integers(-b1, b1 + 1)
    a2 = rng.integers(np.maximum(-b2, -b3 - a1), np.minimum(b2, b3 - a1) + 1)
    large = np.stack([b1, b2, b3, a1, a2, -a1 - a2])
    return {
        "lmax": np.array(lmax),
        "table": treams.special.wigner3j(j1, j2, j3, m1, m2, -m1 - m2),
        "large_args": large,
        "large": treams.special.wigner3j(*large),
    }


@generator
def vsh():
    """special/_waves.pyx:158-197 vsh_X/Y/Z tables for l <= 10 (#30), real and complex
    theta. Entries with |m| > l are set to 0 (treams: NaN, D27).
    """
    rng = np.random.default_rng(30)
    lmax = 10
    l = np.arange(lmax + 1)[:, None, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :, None]
    theta = np.concatenate([rng.uniform(-1, 7, 12), [0.0, np.pi, 1e-3]])
    phi = rng.uniform(-np.pi, np.pi, theta.size)
    theta_c = rng.normal(size=6) + 1j * rng.normal(size=6)
    phi_c = rng.uniform(-np.pi, np.pi, 6)
    out = {"lmax": np.array(lmax), "theta": theta, "phi": phi}
    out.update(theta_c=theta_c, phi_c=phi_c)
    inside = np.abs(m) <= l
    with np.errstate(all="ignore"):
        for name in "XYZ":
            f = getattr(treams.special, f"vsh_{name}")
            for tag, t, p in (("", theta, phi), ("_c", theta_c, phi_c)):
                val = f(l[..., 0], m[..., 0], t[:, None, None], p[:, None, None])
                out[name + tag] = np.where(inside, val, 0)
    return out


@generator
def vsw():
    """special/_waves.pyx:200-293 vector spherical waves for l <= 8 (#31).

    ``kr`` complex and real (including 0 for the regular waves), real and complex
    theta. Entries with |m| > l or l = 0 are set to 0 (treams: NaN, D1, D27).
    """
    rng = np.random.default_rng(31)
    lmax = 8
    l = np.arange(lmax + 1)[:, None]  # noqa: E741
    m = np.arange(-lmax, lmax + 1)[None, :]
    n = 12
    kr = np.concatenate(
        [rng.uniform(0.1, 15, n - 4), [0.5 + 0.2j, 3 + 1j, 8 - 0.5j, 1e-3]]
    )
    kr_reg = np.concatenate([kr[:-1], [0.0]])
    theta = np.concatenate([rng.uniform(-1, 7, n - 3), [0.0, np.pi, 0.7 + 0.3j]])
    phi = rng.uniform(-np.pi, np.pi, n)
    inside = ((np.abs(m) <= l) & (l > 0))[..., None]
    out = {"lmax": np.array(lmax), "kr": kr, "kr_reg": kr_reg, "theta": theta}
    out["phi"] = phi
    b = (slice(None), None, None)
    with np.errstate(all="ignore"):
        for name, k in (("M", kr), ("N", kr), ("rM", kr_reg), ("rN", kr_reg)):
            f = getattr(treams.special, f"vsw_{name}")
            out[name] = np.where(inside, f(l, m, k[b], theta[b], phi[b]), 0)
        for name, k in (("A", kr), ("rA", kr_reg)):
            f = getattr(treams.special, f"vsw_{name}")
            val = [f(l, m, k[b], theta[b], phi[b], p) for p in (0, 1)]
            out[name] = np.where(inside, np.stack(val, 1), 0)
    return out


@generator
def vcw():
    """special/_waves.pyx:296-390 vector cylindrical waves for |m| <= 8 (#32)."""
    rng = np.random.default_rng(32)
    mmax, n = 8, 12
    m = np.arange(-mmax, mmax + 1)[None, :]
    kz = rng.uniform(-2, 2, n)
    krr = np.concatenate([rng.uniform(0.1, 15, n - 3), [0.5 + 0.2j, 3 + 1j, 8 - 0.5j]])
    krr_reg = np.concatenate([krr[:-1].real, [0.0]])
    phi, z = rng.uniform(-np.pi, np.pi, n), rng.uniform(-2, 2, n)
    k = np.concatenate([rng.uniform(1, 3, n - 2), [2 + 0.1j, 0.5 + 0.5j]])
    b = (slice(None), None)
    sp = treams.special
    out = {"mmax": np.array(mmax), "kz": kz, "krr": krr, "krr_reg": krr_reg}
    out.update(phi=phi, z=z, k=k)
    out["M"] = sp.vcw_M(kz[b], m, krr[b], phi[b], z[b])
    out["rM"] = sp.vcw_rM(kz[b], m, krr_reg[b], phi[b], z[b])
    out["N"] = sp.vcw_N(kz[b], m, krr[b], phi[b], z[b], k[b])
    out["rN"] = sp.vcw_rN(kz[b], m, krr_reg[b], phi[b], z[b], k[b])
    out["A"] = np.stack(
        [sp.vcw_A(kz[b], m, krr[b], phi[b], z[b], k[b], p) for p in (0, 1)], 1
    )
    out["rA"] = np.stack(
        [sp.vcw_rA(kz[b], m, krr_reg[b], phi[b], z[b], k[b], p) for p in (0, 1)], 1
    )
    return out


@generator
def tl_vsw():
    """special/_waves.pyx:438-565 translation coefficients for l, lambda <= 4 (#34).

    ``[i, (lambda, mu), (l, m)]`` with modes ordered like treax.special.vsw_modes.
    """
    rng = np.random.default_rng(34)
    lmax = 4
    lv = np.concatenate([np.full(2 * n + 1, n) for n in range(1, lmax + 1)])
    mv = np.concatenate([np.arange(-n, n + 1) for n in range(1, lmax + 1)])
    n = 6
    kr = np.concatenate([rng.uniform(0.3, 15, n - 2), [2 + 0.5j, 6 - 0.3j]])
    kr_reg = np.concatenate([kr[:-1].real, [0.0]])
    theta = np.concatenate([rng.uniform(0, np.pi, n - 2), [0.0, 0.4 + 0.2j]])
    phi = rng.uniform(-np.pi, np.pi, n)
    b = (slice(None), None, None)
    args = (lv[:, None], mv[:, None], lv[None, :], mv[None, :])
    out = {"lmax": np.array(lmax), "kr": kr, "kr_reg": kr_reg, "theta": theta}
    out["phi"] = phi
    for kind in ("A", "B", "rA", "rB"):
        k = kr_reg if kind.startswith("r") else kr
        out[kind] = getattr(treams.special, f"tl_vsw_{kind}")(
            *args, k[b], theta[b], phi[b]
        )
    return out


#: Orders of the incgamma golden tables: integers -12..3 and half-integers -11.5..3.5
INCGAMMA_ORDERS_INT = np.arange(-12, 4)
INCGAMMA_ORDERS_HALF = np.arange(-12, 4) + 0.5


@generator
def lattice_basic():
    """lattice/_misc.pyx geometry (#37), _check_eta and zero2d/zero3d (#38)."""
    la = treams.lattice
    rng = np.random.default_rng(37)
    out = {}
    for d in (1, 2, 3):
        for n in (0, 1, 2, 5):
            out[f"cube_{d}_{n}"] = la.cube(d, n)
            out[f"cubeedge_{d}_{n}"] = la.cubeedge(d, n)
    diffr = {
        "square": (np.eye(2), 3.5),
        "hex": ([[1, 0], [0.5, np.sqrt(0.75)]], 4.1),
        "oblique": ([[1.3, 0.2], [-0.4, 0.9]], 7.3),
        "rect": ([[2.0, 0], [0, 0.5]], 2.6),
    }
    for name, (b, rmax) in diffr.items():
        out[f"diffr_{name}_b"] = np.asarray(b, float)
        out[f"diffr_{name}_rmax"] = np.array(rmax)
        out[f"diffr_{name}"] = la.diffr_orders_circle(b, rmax)
    for d in (2, 3):
        a = rng.normal(size=(16, d, d))
        out[f"a{d}"] = a
        out[f"volume{d}"] = la.volume(a)
        out[f"reciprocal{d}"] = la.reciprocal(a)
    # zero terms: treams' zero2d/zero3d are cdef, so evaluate their formula with
    # treams.special.incgamma and treams' forced -0.0 imaginary part
    eta = np.concatenate(
        [
            [0.1, 0.3, 0.5, 1, 1.5, 2.5, 3, 10, -1.5],
            [1 + 0.5j, 2 - 1j, 0.3j, 1 - 1e-3j, 0.7 + 0.7j],
        ]
    ).astype(complex)
    val = -0.5 / (eta * eta)
    val = np.where(val.imag == 0, val.real + 0j, val)
    val.imag = np.where(val.imag == 0, -0.0, val.imag)
    out["zero_eta"] = eta
    out["zero2d"] = 1j * treams.special.incgamma(0, val) / np.pi
    out["zero3d"] = treams.special.incgamma(-0.5, val) / (4 * np.pi)
    # _check_eta is cdef as well: transcription of _esum.pyx:41-56; the oracle test
    # checks it against treams' sums with eta = 0
    k = np.array([0.01, 0.1, 1.0, 3.0, 8.0, 30.0, 2 + 0.5j, 0.5 - 0.1j])
    cells = {
        1: np.array(1.3),
        2: np.array([[1.0, 0.2], [0.1, 1.3]]),
        3: np.array([[1.0, 0.2, 0], [0.1, 1.3, 0], [0, 0.3, 0.9]]),
    }
    for d, a in cells.items():
        c = abs(float(a)) if d == 1 else abs(np.linalg.det(a))
        c = c if d == 1 else np.sqrt(c) if d == 2 else c ** (2.0 / 3)
        res = 1 / (k * c)
        absres = np.abs(res)
        res = np.where(absres < 0.125, res * 0.125 / absres, res)
        out[f"eta_a{d}"] = a
        out[f"eta{d}"] = res * np.sqrt(2 * np.pi)
    out["eta_k"] = k
    return out


LATTICE_REAL_LMAX = 4


def lattice_real_inputs():
    """Inputs of the real-space sum golden data (#39): (name, kpar, r) per variant."""
    a3 = np.array([[1.0, 0.2, 0], [0.1, 1.3, 0], [0, 0.3, 0.9]])
    a2 = a3[:2, :2]
    k = np.array([0.3, 1.1, 2.5, 6.0, 2.5 + 0.2j])
    cases = {
        "sw3d": (a3, [((0.1, 0.2, 0.3), (0.2, 0.1, 0.35)), ((0, 0, 0), (0, 0, 0))]),
        "sw2d": (a2, [((0.1, 0.2), (0.2, 0.1)), ((0, 0), (0, 0))]),
        "cw2d": (a2, [((0.1, 0.2), (0.2, 0.1)), ((0, 0), (0, 0))]),
        "sw2d_shift": (
            a2,
            [((0.1, 0.2), (0.2, 0.1, 0.3)), ((0.1, 0.2), (0.2, 0.1, 0))],
        ),
        "sw1d": (1.3, [(0.1, 0.2), (0.0, 0.0), (0.0, 0.65)]),
        "cw1d": (1.3, [(0.1, 0.2), (0.0, 0.0), (0.0, 0.65)]),
        "sw1d_shift": (1.3, [(0.1, (0.2, 0.1, 0.3)), (0.1, (0, 0, 0.3))]),
        "cw1d_shift": (1.3, [(0.1, (0.2, 0.1)), (0.1, (0.2, 0))]),
    }
    return k, cases


@generator
def lattice_real():
    """lattice/_esum.pyx realsum* (#39), all modes up to LATTICE_REAL_LMAX."""
    la = treams.lattice
    lmax = LATTICE_REAL_LMAX
    k, cases = lattice_real_inputs()
    ls = np.arange(lmax + 1)[:, None]
    ms = np.arange(-lmax, lmax + 1)[None, :]
    lc = np.arange(-lmax, lmax + 1)
    out = {"k": k}
    for name, (a, params) in cases.items():
        fn = getattr(la, "realsum" + name)
        for i, (kpar, r) in enumerate(params):
            if name.startswith("cw"):
                args = (lc,)
            elif name == "sw1d":
                args = (ls[:, 0],)
            else:
                args = (ls, ms)
            with np.errstate(all="ignore"):
                val = np.array([fn(*args, kk, kpar, a, r, 0) for kk in k])
            if len(args) == 2:
                val = np.where(np.abs(ms) <= ls, val, 0)
            out[f"{name}_{i}"] = val
    return out


@generator
def lattice_rec():
    """lattice/_esum.pyx recsum* (#40, without the shifted variants)."""
    la = treams.lattice
    lmax = LATTICE_REAL_LMAX
    k, cases = lattice_real_inputs()
    ls = np.arange(lmax + 1)[:, None]
    ms = np.arange(-lmax, lmax + 1)[None, :]
    lc = np.arange(-lmax, lmax + 1)
    out = {"k": k}
    for name in ("sw3d", "sw2d", "cw2d", "sw1d", "cw1d"):
        a, params = cases[name]
        fn = getattr(la, "recsum" + name)
        for i, (kpar, r) in enumerate(params):
            if name.startswith("cw"):
                args = (lc,)
            elif name == "sw1d":
                args = (ls[:, 0],)
            else:
                args = (ls, ms)
            with np.errstate(all="ignore"):
                val = np.array([fn(*args, kk, kpar, a, r, 0) for kk in k])
            if len(args) == 2:
                val = np.where(np.abs(ms) <= ls, val, 0)
            out[f"{name}_{i}"] = val
    # shifted variants (#40 part 2), same shifts as the real-space golden data plus a
    # small off-axis shift for sw1d_shift (D4 regime of treams)
    shifts = {
        "sw2d_shift": (cases["sw2d"][0], [((0.1, 0.2), (0.2, 0.1, 0.3))]),
        "sw1d_shift": (1.3, [(0.1, (0.2, 0.1, 0.3)), (0.1, (0.02, -0.03, 0.3))]),
        "cw1d_shift": (1.3, [(0.1, (0.2, 0.1)), (0.1, (0.2, -0.4))]),
    }
    for name, (a, params) in shifts.items():
        fn = getattr(la, "recsum" + name)
        args = (lc,) if name.startswith("cw") else (ls, ms)
        for i, (kpar, r) in enumerate(params):
            with np.errstate(all="ignore"):
                val = np.array([fn(*args, kk, kpar, a, r, 0) for kk in k])
            if len(args) == 2:
                val = np.where(np.abs(ms) <= ls, val, 0)
            out[f"{name}_{i}"] = val
    # Wood anomalies: |kpar + G| = k for the 1d lattice (a = 1.3, kpar = 0.1)
    kw = np.array([2 * np.pi / 1.3 - 0.1, 0.1])
    out["wood_k"] = kw
    for name, modes in (("sw1d", ls[:, 0]), ("cw1d", lc)):
        fn = getattr(la, "recsum" + name)
        out[f"wood_{name}"] = np.array([fn(modes, kk, 0.1, 1.3, 0.2, 0) for kk in kw])
    return out


@generator
def fresnel():
    """coeffs.pyx fresnel (#50): complex media incl. evanescent and chiral cases."""
    rng = np.random.default_rng(50)
    n = 32
    ks = rng.uniform(1, 4, (n, 2, 2)) + 1j * rng.uniform(0, 0.3, (n, 2, 2))
    kpar = rng.uniform(0, 3, n)  # partly evanescent
    kzs = np.sqrt(ks**2 - kpar[:, None, None] ** 2 + 0j)
    zs = rng.uniform(0.5, 2, (n, 2)) + 1j * rng.uniform(-0.1, 0.1, (n, 2))
    out = treams.coeffs.fresnel(ks, kzs, zs)
    return {"ks": ks, "kzs": kzs, "zs": zs, "fresnel": out}


@generator
def mie():
    """coeffs.pyx mie (#48): multilayer chiral spheres, lossy, l = 1..8."""
    rng = np.random.default_rng(48)
    n, k = 3, 12
    x = np.sort(rng.uniform(0.2, 5, (k, n)), axis=-1)
    epsilon = rng.uniform(1, 6, (k, n + 1)) + 1j * rng.uniform(0, 0.5, (k, n + 1))
    mu = rng.uniform(0.8, 2, (k, n + 1)) + 1j * rng.uniform(0, 0.1, (k, n + 1))
    kappa = rng.uniform(-0.3, 0.3, (k, n + 1)) + 0j
    epsilon[:, -1], mu[:, -1], kappa[:, -1] = 1, 1, 0
    ls = np.arange(1, 9)
    out = treams.coeffs.mie(ls[None, :], x[:, None, :], epsilon[:, None, :],
                            mu[:, None, :], kappa[:, None, :])  # fmt: skip
    return {"x": x, "epsilon": epsilon, "mu": mu, "kappa": kappa, "mie": out}


@generator
def mie_cyl():
    """coeffs.pyx mie_cyl (#49): multilayer chiral cylinders, |m| <= 4."""
    rng = np.random.default_rng(49)
    n, k = 2, 10
    radii = np.sort(rng.uniform(0.3, 3, (k, n)), axis=-1)
    epsilon = rng.uniform(1, 5, (k, n + 1)) + 1j * rng.uniform(0, 0.5, (k, n + 1))
    mu = rng.uniform(0.8, 2, (k, n + 1)) + 1j * rng.uniform(0, 0.1, (k, n + 1))
    kappa = rng.uniform(-0.3, 0.3, (k, n + 1)) + 0j
    kz = rng.uniform(-3, 3, k)  # partly evanescent outside (k0 = 1)
    k0 = np.ones(k)
    ms = np.arange(-4, 5)
    b = (slice(None), None)
    out = treams.coeffs.mie_cyl(kz[b], ms, k0[b], radii[b], epsilon[b], mu[b], kappa[b])
    return {"kz": kz, "k0": k0, "radii": radii, "epsilon": epsilon, "mu": mu,
            "kappa": kappa, "mie_cyl": out}  # fmt: skip


def _incgamma_points(rng, n, rmin, rmax):
    r = np.exp(rng.uniform(np.log(rmin), np.log(rmax), n))
    return r * np.exp(1j * rng.uniform(-np.pi, np.pi, n))


@generator
def incgamma():
    """treams' incgamma (_integrals.pyx:18) on order tables.

    treams recurses downwards from n = 0 or 1/2, which loses accuracy for |z| > 2
    (D18). The "small" set (|z| <= 2) is compared at the tight tolerance, the "mid" set
    (2 < |z| <= 10) at treams' own 1e-9, larger |z| only against mpmath.
    """
    rng = np.random.default_rng(21)
    axis = np.array([0.5, 1.0, 1.9])
    small = np.concatenate(
        [
            _incgamma_points(rng, 200, 1e-3, 2.0),
            -axis + 0j,  # upper side of the branch cut
            -axis - 0j,  # lower side
            axis + 0j,
            1j * axis,
            -1j * axis,
        ]
    )
    mid = np.concatenate([_incgamma_points(rng, 150, 2.0, 10.0), [-5 + 0j, -5 - 0j]])
    x = np.concatenate([np.linspace(-5, 10, 31), [0.0]])  # real dtype (D3)
    ig = treams.special.incgamma
    oi, oh = INCGAMMA_ORDERS_INT[None, :], INCGAMMA_ORDERS_HALF[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "orders_int": INCGAMMA_ORDERS_INT,
            "orders_half": INCGAMMA_ORDERS_HALF,
            "z_small": small,
            "int_small": ig(oi, small[:, None]),
            "half_small": ig(oh, small[:, None]),
            "z_mid": mid,
            "int_mid": ig(oi, mid[:, None]),
            "half_mid": ig(oh, mid[:, None]),
            "x_real": x,
            "int_real": ig(oi, x[:, None]),
            "half_real": ig(oh, x[:, None]),
            "zero_int": ig(INCGAMMA_ORDERS_INT, 0j),
            "zero_half": ig(INCGAMMA_ORDERS_HALF, 0j),
        }


def _serialize(data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def generate(name):
    data = GENERATORS[name]()
    data["treams_version"] = np.array(version("treams"))
    return data


def write(names, out=OUT):
    out.mkdir(exist_ok=True)
    for name in names:
        blob = _serialize(generate(name))
        if len(blob) >= MAX_GOLDEN_BYTES:
            raise SystemExit(
                f"{name}.npz would be {len(blob)} bytes (limit {MAX_GOLDEN_BYTES}); "
                "reduce the sample size"
            )
        (out / f"{name}.npz").write_bytes(blob)
        print(f"wrote {name}.npz ({len(blob)} bytes)")


def check(names, out=OUT):
    """Return a list of problems (empty if all golden files match treams)."""
    problems = []
    for name in names:
        n_before = len(problems)
        path = out / f"{name}.npz"
        if not path.exists():
            problems.append(f"{name}: {path} missing")
            continue
        if path.stat().st_size >= MAX_GOLDEN_BYTES:
            problems.append(f"{name}: {path.stat().st_size} bytes exceeds the limit")
        with np.load(path) as f:
            committed = dict(f)
        fresh = generate(name)
        keys_c = set(committed) - META_KEYS
        keys_f = set(fresh) - META_KEYS
        if keys_c != keys_f:
            problems.append(f"{name}: keys differ: {sorted(keys_c ^ keys_f)}")
        for key in sorted(keys_c & keys_f):
            try:
                assert_allclose_c(
                    fresh[key], committed[key], rtol=RTOL_TIGHT, atol=ATOL_ZERO
                )
            except AssertionError as err:
                problems.append(f"{name}[{key}]: mismatch\n{err}")
        v_old = str(committed.get("treams_version", "?"))
        v_new = str(fresh["treams_version"])
        status = "FAIL" if len(problems) > n_before else "ok"
        note = (
            f" (generated with treams {v_old}, now {v_new})" if v_old != v_new else ""
        )
        print(f"{status:4} {name}{note}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="generators (default: all)")
    parser.add_argument(
        "--check", action="store_true", help="verify instead of writing"
    )
    parser.add_argument("--out", type=Path, default=OUT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    unknown = [n for n in args.names if n not in GENERATORS]
    if unknown:
        parser.error(f"unknown generator(s) {unknown}; known: {sorted(GENERATORS)}")
    names = args.names or list(GENERATORS)
    if not args.check:
        write(names, args.out)
        return 0
    problems = check(names, args.out)
    for p in problems:
        print(p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
