"""Spherical-wave kernels (port of treams/sw.pyx). Issues E5.1, E5.2.

Available: ``translate`` and ``rotate`` with treams' elementwise signatures, and the
matrix forms ``translate_matrix``/``rotate_matrix`` for static mode sets (the ``K``
axis on ``k``, #44); ``periodic_to_pw``, ``periodic_to_cw`` and ``translate_periodic``
(#45).
"""

import functools
import math

import jax
import numpy as np
from jax import numpy as jnp
from jax.typing import ArrayLike

from treax import _config, lattice
from treax import special as sp

__all__ = [
    "periodic_to_cw",
    "periodic_to_pw",
    "rotate",
    "rotate_matrix",
    "translate",
    "translate_matrix",
    "translate_periodic",
]


def _poltype(poltype):
    poltype = _config.POLTYPE if poltype is None else poltype
    if poltype not in ("helicity", "parity"):
        raise ValueError(f"invalid poltype '{poltype}'")
    return poltype


def _combine(a, b, pol, qol, helicity):
    """Combine ``A`` and ``B`` with treams' polarization structure.

    Helicity: ``A + (2 pol - 1) B`` on the diagonal, 0 off it; parity: ``A`` on the
    diagonal, ``B`` off it.
    """
    pol, qol = jnp.asarray(pol), jnp.asarray(qol)
    if helicity:
        return jnp.where(pol == qol, a + (2 * pol - 1) * b, 0j)
    return jnp.where(pol == qol, a, b)


def translate(
    lambda_: ArrayLike,
    mu: ArrayLike,
    pol: ArrayLike,
    l: ArrayLike,  # noqa: E741
    m: ArrayLike,
    qol: ArrayLike,
    kr: ArrayLike,
    theta: ArrayLike,
    phi: ArrayLike,
    poltype: str | None = None,
    singular: bool = True,
) -> jnp.ndarray:
    """Translation coefficient of spherical waves (treams' elementwise signature).

    Port of ``treams.sw.translate`` (``sw.pyx:41-80, 251``): from ``tl_vsw_A``/``B``
    (singular, i.e. outgoing waves translated to regular ones) or ``tl_vsw_rA``/``rB``
    (regular), combined per :func:`_combine`. Singular coefficients are 0 for
    ``|kr| < 1e-16``, as treams.

    Args:
        lambda_: Static degree(s) of the destination modes.
        mu: Static order(s) of the destination modes.
        pol: Polarization(s) of the destination modes (0 or 1).
        l: Static degree(s) of the source modes.
        m: Static order(s) of the source modes.
        qol: Polarization(s) of the source modes.
        kr: Distance times wave number, real or complex.
        theta: Polar angle of the translation vector.
        phi: Azimuth of the translation vector.
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.
        singular: Static; singular (True) or regular (False) waves.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    helicity = _poltype(poltype) == "helicity"
    kr = jnp.asarray(kr)
    small = jnp.abs(kr) < 1e-16 if singular else jnp.zeros(kr.shape, bool)
    krs = jnp.where(small, 1.0, kr)
    fa, fb = (sp.tl_vsw_A, sp.tl_vsw_B) if singular else (sp.tl_vsw_rA, sp.tl_vsw_rB)
    a = fa(lambda_, mu, l, m, krs, theta, phi)
    b = fb(lambda_, mu, l, m, krs, theta, phi)
    return jnp.where(small, 0j, _combine(a, b, pol, qol, helicity))


def rotate(
    lambda_: ArrayLike,
    mu: ArrayLike,
    pol: ArrayLike,
    l: ArrayLike,  # noqa: E741
    m: ArrayLike,
    qol: ArrayLike,
    phi: ArrayLike,
    theta: ArrayLike = 0,
    psi: ArrayLike = 0,
) -> jnp.ndarray:
    """Rotation coefficient of spherical waves (treams' elementwise signature).

    Port of ``treams.sw.rotate`` (``sw.pyx:294-360``): the Wigner D
    ``D^l_{mu m}(phi, theta, psi)`` (z-y-z Euler angles) for ``lambda_ == l`` and equal
    polarizations, 0 otherwise.

    Args:
        lambda_: Static degree(s) of the destination modes.
        mu: Static order(s) of the destination modes.
        pol: Polarization(s) of the destination modes.
        l: Static degree(s) of the source modes.
        m: Static order(s) of the source modes.
        qol: Polarization(s) of the source modes.
        phi: First Euler angle.
        theta: Second Euler angle.
        psi: Third Euler angle.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    lambda_, l = np.asarray(lambda_), np.asarray(l)  # noqa: E741
    d = sp.wignerd(l, mu, m, phi, theta, psi)
    same = (lambda_ == l) & (jnp.asarray(pol) == jnp.asarray(qol))
    return jnp.where(same, d, 0j)


def _modes(modes, name):
    ls, ms, pols = (np.asarray(v, dtype=np.int64) for v in modes)
    if not (ls.shape == ms.shape == pols.shape) or ls.ndim != 1:
        raise ValueError(f"{name} must be three equal 1d arrays (l, m, pol)")
    if np.any(ls < 1) or np.any(np.abs(ms) > ls) or np.any((pols != 0) & (pols != 1)):
        raise ValueError(f"invalid modes in {name}")
    return ls, ms, pols


def translate_matrix(
    modes_out,
    modes_in,
    k: ArrayLike,
    r: ArrayLike,
    poltype: str | None = None,
    singular: bool = True,
) -> jnp.ndarray:
    """Translation matrix between static spherical-wave mode sets.

    ``[..., i, j] = translate(l_i, m_i, pol_i, l_j, m_j, pol_j, k_j |r|, theta, phi)``
    for the translation vector ``r`` (cartesian), evaluated from the ``tl_vsw`` order
    tables for all modes at once.

    Args:
        modes_out: Static ``(l, m, pol)`` int arrays of the destination modes.
        modes_in: Static ``(l, m, pol)`` int arrays of the source modes.
        k: Wave number(s) ``(...)``, or ``(..., 2)`` per polarization (chiral media,
            helicity basis): the source mode's polarization selects it.
        r: Translation vector ``(..., 3)``, broadcasts with ``k``.
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.
        singular: Static; singular (True) or regular (False) waves.

    Returns:
        Complex ``(..., n_out, n_in)``.

    Raises:
        ValueError: For invalid mode sets, or ``k`` per polarization with parity.
    """
    helicity = _poltype(poltype) == "helicity"
    lo, mo, po = _modes(modes_out, "modes_out")
    li, mi, pi = _modes(modes_in, "modes_in")
    lmax = int(max(lo.max(), li.max()))
    k, r = jnp.asarray(k), jnp.asarray(r)
    rsph = sp.car2sph(r)
    dist, theta, phi = rsph[..., 0], rsph[..., 1], rsph[..., 2]
    ks = [k[..., 0], k[..., 1]] if k.ndim and k.shape[-1] == 2 else None
    if ks is not None and not helicity:
        raise ValueError("k per polarization needs the helicity basis")
    ta, tb = (
        (sp.tl_vsw_A_table, sp.tl_vsw_B_table)
        if singular
        else (sp.tl_vsw_rA_table, sp.tl_vsw_rB_table)
    )
    io = (lo * lo - 1 + lo + mo)[:, None]
    ii = (li * li - 1 + li + mi)[None, :]

    def block(kk):
        kr = kk * dist
        small = jnp.abs(kr) < 1e-16 if singular else jnp.zeros(kr.shape, bool)
        krs = jnp.where(small, 1.0, kr)
        a = ta(lmax, krs, theta, phi)[..., io, ii]
        b = tb(lmax, krs, theta, phi)[..., io, ii]
        out = _combine(a, b, po[:, None], pi[None, :], helicity)
        return jnp.where(small[..., None, None], 0j, out)

    if ks is None:
        return block(k)
    return jnp.where(pi[None, :] == 0, block(ks[0]), block(ks[1]))


def rotate_matrix(
    modes_out, modes_in, phi: ArrayLike, theta: ArrayLike = 0, psi: ArrayLike = 0
) -> jnp.ndarray:
    """Rotation matrix between static spherical-wave mode sets (block-diagonal in l).

    ``[..., i, j] = rotate(l_i, m_i, pol_i, l_j, m_j, pol_j, phi, theta, psi)``.

    Args:
        modes_out: Static ``(l, m, pol)`` int arrays of the destination modes.
        modes_in: Static ``(l, m, pol)`` int arrays of the source modes.
        phi: First Euler angle ``(...)``.
        theta: Second Euler angle.
        psi: Third Euler angle.

    Returns:
        Complex ``(..., n_out, n_in)``.
    """
    lo, mo, po = _modes(modes_out, "modes_out")
    li, mi, pi = _modes(modes_in, "modes_in")
    lmax = int(max(lo.max(), li.max()))
    # one Wigner D table per set of angles, gathered for the mode pairs (#119)
    d = sp.wignerd_table(lmax, phi, theta, psi)  # (..., L+1, 2L+1, 2L+1)
    d = d[..., lo[:, None], mo[:, None] + lmax, mi[None, :] + lmax]
    same = (lo[:, None] == li[None, :]) & (po[:, None] == pi[None, :])
    return jnp.where(same, d, 0j)


def _tau_pi(l, m, costheta):  # noqa: E741
    """``tau_lm``, ``pi_lm`` at ``costheta`` for static ``l``, ``m`` (broadcast)."""
    costheta = jnp.asarray(costheta)
    costheta = costheta.astype(jnp.result_type(costheta.dtype, complex))
    lmax = int(max(np.max(l), np.max(np.abs(m)), 1))
    shape = jnp.broadcast_shapes(l.shape, m.shape, costheta.shape)
    lc, mc = np.clip(l, 0, lmax), np.clip(m, -lmax, lmax)
    idx = jnp.asarray(np.broadcast_to(lc * (2 * lmax + 1) + mc + lmax, shape))

    def gather(t):
        flat = t.reshape(t.shape[:-2] + (-1,))
        flat = jnp.broadcast_to(flat, shape + flat.shape[-1:])
        return jnp.take_along_axis(flat, idx[..., None], -1)[..., 0]

    return gather(sp.tau_fun_table(lmax, costheta)), gather(
        sp.pi_fun_table(lmax, costheta)
    )


def _norm(l, m):  # noqa: E741
    """``sqrt(pi (2l+1) / (l (l+1))) sqrt((l-m)!/(l+m)!)``; NaN for ``|m| > l``."""
    out = np.full(np.broadcast_shapes(l.shape, m.shape), np.nan)
    for idx in np.ndindex(out.shape):
        li = int(np.broadcast_to(l, out.shape)[idx])
        mi = int(np.broadcast_to(m, out.shape)[idx])
        if li >= 1 and abs(mi) <= li:
            lg = 0.5 * (math.lgamma(li - mi + 1) - math.lgamma(li + mi + 1))
            out[idx] = math.sqrt(math.pi * (2 * li + 1) / (li * (li + 1))) * math.exp(
                lg
            )
    return out


def _ints(*vals):
    return [np.asarray(v).astype(np.int64) for v in vals]


def periodic_to_pw(
    kx: ArrayLike,
    ky: ArrayLike,
    kz: ArrayLike,
    pol: ArrayLike,
    l: ArrayLike,  # noqa: E741
    m: ArrayLike,
    qol: ArrayLike,
    area: ArrayLike,
    poltype: str | None = None,
    direction: int | None = None,
) -> jnp.ndarray:
    """Coefficient of a 2d periodic array of spherical waves as plane waves.

    Port of ``treams.sw.periodic_to_pw`` (``sw.pyx:660-700, 830``):
    ``sqrt(pi (2l+1)/(l(l+1))) sqrt((l-m)!/(l+m)!) e^{i m phi} (-i)^l``
    ``(tau + (2 pol - 1) pi) / (A k kz)`` (helicity, equal polarizations; parity:
    ``tau``/``pi`` for equal/opposite ones), ``cos theta = kz / k``. As treams,
    ``kz = 0`` is replaced by ``1e-20 + 1e-20 i`` and ``kz`` is taken with
    ``Im kz >= 0`` (``Re kz > 0`` if real) in the denominator.

    Args:
        kx: x component of the plane wave (real).
        ky: y component of the plane wave (real).
        kz: z component of the plane wave (real or complex).
        pol: Polarization of the plane wave.
        l: Static degree(s) of the spherical waves.
        m: Static order(s) of the spherical waves.
        qol: Polarization of the spherical waves.
        area: Unit cell area.
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.
        direction: ``None`` (treams' flip), 1 (up) or -1 (down going plane waves).

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    helicity = _poltype(poltype) == "helicity"
    l, m = _ints(l, m)  # noqa: E741
    kx, ky = jnp.asarray(kx), jnp.asarray(ky)
    kz = jnp.asarray(kz).astype(complex)
    k = jnp.sqrt(kx * kx + ky * ky + kz * kz)
    tau, pi = _tau_pi(l, m, kz / k)
    if direction is None:
        kzs = jnp.where(kz == 0, 1e-20 + 1e-20j, kz)
        flip = (jnp.imag(kzs) < 0) | ((jnp.imag(kzs) == 0) & (jnp.real(kzs) < 0))
        kzs = jnp.where(flip, -kzs, kzs)
    else:
        kzs = jnp.where(kz == 0, 1e-20 + 1e-20j, kz * direction)
    phi = jnp.arctan2(ky, kx)
    pref = (
        _norm(l, m) * (-1j) ** l * jnp.exp(1j * m * phi) / (jnp.asarray(area) * k * kzs)
    )
    pol, qol = jnp.asarray(pol), jnp.asarray(qol)
    if helicity:
        return jnp.where(pol == qol, pref * (tau + (2 * pol - 1) * pi), 0j)
    return pref * jnp.where(pol == qol, tau, pi)


def periodic_to_cw(
    kz: ArrayLike,
    mu: ArrayLike,
    pol: ArrayLike,
    l: ArrayLike,  # noqa: E741
    m: ArrayLike,
    qol: ArrayLike,
    k: ArrayLike,
    a: ArrayLike,
    poltype: str | None = None,
) -> jnp.ndarray:
    """Coefficient of a 1d periodic array of spherical waves as cylindrical waves.

    Port of ``treams.sw.periodic_to_cw`` (``sw.pyx:866-900, 976``): for ``mu == m``
    ``sqrt(pi (2l+1)/(l(l+1))) sqrt((l-m)!/(l+m)!) (-i)^(l-m) / 2`` times
    ``tau + (2 pol - 1) pi`` (helicity, equal polarizations) or ``tau``/``pi``
    (parity) at ``cos theta = kz / k``, divided by ``a k``; 0 otherwise.

    Args:
        kz: z component of the cylindrical waves.
        mu: Static order(s) of the cylindrical waves.
        pol: Polarization of the cylindrical waves.
        l: Static degree(s) of the spherical waves.
        m: Static order(s) of the spherical waves.
        qol: Polarization of the spherical waves.
        k: Wave number.
        a: Lattice constant.
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.

    Returns:
        Complex array with the broadcast shape of all arguments.
    """
    helicity = _poltype(poltype) == "helicity"
    l, m, mu = _ints(l, m, mu)  # noqa: E741
    k = jnp.asarray(k)
    tau, pi = _tau_pi(l, m, jnp.asarray(kz) / k)
    pref = _norm(l, m) * 0.5 * (-1j) ** (l - m) / (jnp.asarray(a) * k)
    pol, qol = jnp.asarray(pol), jnp.asarray(qol)
    if helicity:
        val = jnp.where(pol == qol, pref * (tau + (2 * pol - 1) * pi), 0j)
    else:
        val = pref * jnp.where(pol == qol, tau, pi)
    return jnp.where(mu == m, val, 0j)


def _lattice_coef(lo, mo, li, mi):
    """Static coefficients of treams' ``_transl_A_lattice``/``_transl_B_lattice``.

    Gathered for the given modes from a table of all ``(l, m)`` pairs up to the
    maximal degrees, which is computed once per pair of degrees (``lru_cache``).

    Returns ``(ca, cb)``, each ``(n_out, n_in, Q)``.
    """
    lmax_o, lmax_i = int(lo.max()), int(li.max())
    ca, cb = _lattice_coef_table(lmax_o, lmax_i)
    io = (lo * lo + lo + mo)[:, None]
    ii = (li * li + li + mi)[None, :]
    return ca[io, ii], cb[io, ii]


@functools.lru_cache(maxsize=32)
def _lattice_coef_table(lmax_o, lmax_i):
    """``_lattice_coef_modes`` for all ``(l, m)`` up to the degrees (index l^2+l+m)."""

    def modes(lmax):
        lm = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]  # noqa: E741
        return np.array(lm).T

    (lo, mo), (li, mi) = modes(lmax_o), modes(lmax_i)
    with jax.ensure_compile_time_eval():  # host values, also when called under jit
        ca, cb = _lattice_coef_modes(
            np.maximum(lo, 1), mo * (lo > 0), np.maximum(li, 1), mi * (li > 0)
        )
    for c in (ca, cb):  # l = 0 has no vector waves
        c[lo == 0] = 0
        c[:, li == 0] = 0
        c.flags.writeable = False
    return ca, cb


def _lattice_coef_modes(lo, mo, li, mi):
    """Coefficients of treams' ``_transl_A_lattice``/``_transl_B_lattice`` per pair.

    Returns ``(ca, cb)``, each ``(n_out, n_in, Q)``: the translation coefficients
    are ``sum_q c[i, j, q] dlm[q]`` over the lattice sums ``dlm`` in treams' mode order
    ``q = p (p + 1) + m`` (``sw.pyx:363-421``).
    """
    pmax = int(lo.max() + li.max())
    nq = (pmax + 1) ** 2
    ca = np.zeros((lo.size, li.size, nq), complex)
    cb = np.zeros((lo.size, li.size, nq), complex)
    rows = []  # (kind, i, j, q, p, l, lam, m, mu, weight)
    for i, (lam, mu) in enumerate(zip(lo.tolist(), mo.tolist(), strict=True)):
        for j, (l, m) in enumerate(zip(li.tolist(), mi.tolist(), strict=True)):  # noqa: E741
            norm = (2 * l + 1) * (2 * lam + 1) / (l * (l + 1) * lam * (lam + 1))
            pref = (-1) ** m * math.sqrt(math.pi * norm) * 1j ** (lam - l)
            for p in range(l + lam, max(abs(lam - l), abs(mu - m)) - 1, -2):
                w = pref * 1j**p * math.sqrt(2 * p + 1)
                w *= l * (l + 1) + lam * (lam + 1) - p * (p + 1)
                rows.append((0, i, j, p * (p + 1) + m - mu, p, l, lam, m, mu, w, p))
            for p in range(l + lam - 1, max(abs(lam - l) + 1, abs(mu - m)) - 1, -2):
                w = pref * 1j**p * math.sqrt(2 * p + 1)
                w *= math.sqrt(
                    (l + lam + 1 + p)
                    * (l + lam + 1 - p)
                    * (p - lam + l)
                    * (p + lam - l)
                )
                rows.append((1, i, j, p * (p + 1) + m - mu, p, l, lam, m, mu, w, p - 1))
    if not rows:
        return ca, cb
    r = np.array(rows, dtype=object)
    kind, ii, jj, qq = (r[:, c].astype(int) for c in range(4))
    p, l, lam, m, mu = (r[:, c].astype(int) for c in range(4, 9))  # noqa: E741
    w = r[:, 9].astype(complex)
    p0 = r[:, 10].astype(int)
    w3a = np.asarray(sp.wigner3j(l, lam, p, m, -mu, mu - m))
    w3b = np.asarray(
        sp.wigner3j(l, lam, p0, np.zeros_like(l), np.zeros_like(l), np.zeros_like(l))
    )
    vals = w * w3a * w3b
    np.add.at(ca, (ii[kind == 0], jj[kind == 0], qq[kind == 0]), vals[kind == 0])
    np.add.at(cb, (ii[kind == 1], jj[kind == 1], qq[kind == 1]), vals[kind == 1])
    return ca, cb


_LSUM_TABLE = {
    1: "lsumsw1d_shift_table",
    2: "lsumsw2d_shift_table",
    3: "lsumsw3d_table",
}


def translate_periodic(
    ks, kpar, a, rs, out, in_=None, rsin=None, poltype=None, eta=0, *, nshells=None
) -> jnp.ndarray:
    """Translation of spherical waves in a 1d, 2d or 3d periodic arrangement.

    Port of ``treams.sw.translate_periodic`` (``sw.pyx:363-437, 577-657``): the
    lattice sums ``lsumsw`` (``lsumsw1d_shift``, ``lsumsw2d_shift``, ``lsumsw3d`` by
    the dimension of ``kpar``) up to ``l_out + l_in`` between the origins, combined
    with the static Wigner 3j coefficients of treams' ``_transl_A_lattice`` /
    ``_transl_B_lattice`` (helicity ``A + (2 pol - 1) B`` for equal polarizations,
    parity ``A``/``B``).

    Args:
        ks: Wave number, or one per polarization ``(2,)`` (helicity basis); a
            ``(K, 1)`` or ``(K, 2)`` array evaluates all wave numbers in one call.
        kpar: Bloch wave number (1d) or vector ``(2,)``/``(3,)``; with batched ``ks``
            also one per wave number, ``(K,)`` or ``(K, d)``.
        a: Lattice constant or lattice vectors as rows.
        rs: Origins ``(n_pos, 3)`` of the destination modes.
        out: Static destination modes ``([pos,] l, m, pol)``.
        in_: Static source modes (default ``out``).
        rsin: Origins of the source modes (default ``rs``).
        poltype: ``"helicity"`` or ``"parity"``; default ``treax._config.POLTYPE``.
        eta: Ewald parameter (0: automatic).
        nshells: Static shell counts ``(n_real, n_rec)`` (or one for both) of the
            lattice sums; None: host pre-pass, or treams' cap for traced ``ks``,
            ``kpar``, ``a`` or ``rs`` (see :func:`treax.lattice.estimate_nshells`).

    ``kpar``, ``a`` and the origins may be traced (``jit``, ``grad``, ``vmap``); the
    lattice dimension follows from the shape of ``a``.

    Returns:
        Complex ``(n_out, n_in)``, or ``(K, n_out, n_in)`` for batched ``ks``.
    """
    helicity = _poltype(poltype) == "helicity"
    in_ = out if in_ is None else in_
    out = tuple(np.asarray(o) for o in out)
    in_ = tuple(np.asarray(i) for i in in_)
    for name, modes in (("output", out), ("input", in_)):
        if len(modes) not in (3, 4):
            raise ValueError(
                f"invalid length of {name} modes {len(modes)}, must be 3 or 4"
            )
    if len(out) == 3:
        out = (np.zeros_like(out[0], int), *out)
    if len(in_) == 3:
        in_ = (np.zeros_like(in_[0], int), *in_)
    pos_o, lo, mo, po = (v.astype(int) for v in out)
    pos_i, li, mi, pi = (v.astype(int) for v in in_)
    rsin = rs if rsin is None else rsin
    rs = jnp.atleast_2d(jnp.asarray(rs, float))
    rsin = jnp.atleast_2d(jnp.asarray(rsin, float))
    rsdiff = -rs[:, None, :] + rsin[None, :, :]  # (n_pos_out, n_pos_in, 3)
    ks = jnp.asarray(ks)
    batched = ks.ndim == 2  # (K, 1|2): one lattice sum call for all wave numbers
    ks = ks if batched else jnp.reshape(ks, (1, -1))
    # equal wave numbers (achiral) share one lattice sum; traced ones are kept apart
    two = ks.shape[-1] == 2 and (
        isinstance(ks, jax.core.Tracer)
        or not bool(np.all(np.asarray(ks)[:, 0] == np.asarray(ks)[:, 1]))
    )
    kpar = jnp.asarray(kpar, float)  # may be traced (#131)
    dim = 1 if np.ndim(a) == 0 else np.shape(a)[0]
    if kpar.ndim == (0 if dim == 1 else 1):
        kpar_b = kpar
    else:  # one kpar per wave number: (K,) or (K, d)
        kpar_b = kpar.reshape(kpar.shape[:1] + (1, 1, 1) + kpar.shape[1:])
    pmax = int(lo.max() + li.max())
    table = getattr(lattice, _LSUM_TABLE[dim])
    kk = ks if two else ks[:, :1]
    # (K, nk, n, m, L, M)
    dl = table(pmax, kk[:, :, None, None], kpar_b, a, rsdiff, eta, nshells=nshells)
    q_l = np.concatenate([np.full(2 * p + 1, p) for p in range(pmax + 1)])
    q_m = np.concatenate([np.arange(-p, p + 1) for p in range(pmax + 1)])
    dl = dl[..., q_l, q_m + pmax]  # (K, nk, n, m, Q) in treams' mode order
    ca, cb = _lattice_coef(lo, mo, li, mi)
    kidx = po if two else np.zeros_like(po)
    d = dl[:, kidx[:, None], pos_o[:, None], pos_i[None, :], :]  # (K, n_out, n_in, Q)
    amat = jnp.einsum("ijq,kijq->kij", ca, d)
    bmat = jnp.einsum("ijq,kijq->kij", cb, d)
    res = _combine(amat, bmat, po[:, None], pi[None, :], helicity)
    return res if batched else res[0]
