"""Spherical-wave kernels (port of treams/sw.pyx). Issues E5.1, E5.2.

Available (#44): ``translate`` and ``rotate`` with treams' elementwise signatures, and
the matrix forms ``translate_matrix``/``rotate_matrix`` for static mode sets (the
``K`` axis on ``k``). Planned: ``translate_periodic``, ``periodic_to_pw``,
``periodic_to_cw`` (#45).
"""

import numpy as np
from jax import numpy as jnp
from jax.typing import ArrayLike

from treax import _config
from treax import special as sp

__all__ = ["rotate", "rotate_matrix", "translate", "translate_matrix"]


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
    phi, theta, psi = (jnp.asarray(v)[..., None, None] for v in (phi, theta, psi))
    return rotate(
        lo[:, None], mo[:, None], po[:, None], li[None, :], mi[None, :], pi[None, :],
        phi, theta, psi,
    )  # fmt: skip
