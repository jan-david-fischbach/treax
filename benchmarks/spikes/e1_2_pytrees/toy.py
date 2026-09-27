"""Toy physics for spike E1.2 (#15): made-up Mie-like coefficients and a dummy
translation, plus the alternative designs that were compared against the chosen one
(``treax.core._types``).

Nothing here is physically meaningful; it only has the right shapes, K-batching and
smooth dependence on k0 / positions, so that jit caching and gradients can be tested.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import treax  # noqa: F401  (x64)
from treax.core._types import PhysicsArray, SphericalWaveBasis, TMatrix


def toy_mie(basis: SphericalWaveBasis, k0, radius=0.3, eps=4.0):
    """Mie-like coefficients ``(K, N)``: smooth in k0, dependent on l and pol."""
    l = jnp.asarray(basis.l)  # noqa: E741  (static -> constant)
    pol = jnp.asarray(basis.pol)
    x = k0[:, None] * radius
    xl = x ** (2 * l + 1)
    return -1j * xl * (eps - 1) / (eps + 2 + 0.5 * pol) / (1 + 1j * xl)


def toy_coupling(basis: SphericalWaveBasis, k0) -> PhysicsArray:
    """Dummy "translation" of singular into regular modes between different origins.

    ``C_ij = exp(i k d_ij) / (k d_ij) * w(l_i, l_j)`` for modes at different positions,
    zero within one position. Differentiable in k0 and positions (double-where at d=0).
    """
    pos = basis.positions[basis.pidx]  # (N, 3), static gather
    diff = pos[:, None, :] - pos[None, :, :]
    same = basis.pidx[:, None] == basis.pidx[None, :]  # static
    d2 = jnp.sum(diff**2, axis=-1)
    d = jnp.sqrt(jnp.where(same, 1.0, d2))
    w = 1.0 / (basis.l[:, None] + basis.l[None, :])  # static
    kd = k0[:, None, None] * d
    c = jnp.where(same, 0.0, jnp.exp(1j * kd) / kd * w)
    return PhysicsArray(c, k0, basis, "helicity", ("regular", "singular"))


def cluster_tmatrix(lmax, positions, k0):
    """Toy cluster: one sphere per position, interaction solved."""
    positions = jnp.asarray(positions)
    basis = SphericalWaveBasis.default(lmax, positions.shape[0], positions)
    tm = TMatrix.from_diagonal(toy_mie(basis, k0), k0, basis)
    return tm.interacted(toy_coupling(basis, k0))


# ---------------------------------------------------------------------------
# Alternatives that were measured but not chosen
# ---------------------------------------------------------------------------


class TupleBasis(eqx.Module):
    """Option: static modes as a tuple of Python int tuples (hash/eq O(N) per call)."""

    modes: tuple = eqx.field(static=True)
    positions: jax.Array


class ModesOnlyBasis(eqx.Module):
    """Option: the basis is purely static; positions live on the owning object."""

    modes: object = eqx.field(static=True)


class TMatrixSeparatePositions(eqx.Module):
    """Option: positions are a separate dynamic field next to a static basis."""

    data: jax.Array
    k0: jax.Array
    basis: ModesOnlyBasis
    positions: jax.Array


def tuple_modes(basis: SphericalWaveBasis) -> tuple:
    return tuple(tuple(int(v) for v in row) for row in basis.modes.array)


def tuple_columns(basis: SphericalWaveBasis) -> tuple:
    """Four tuples (pidx, l, m, pol), i.e. the treams-style column layout."""
    return tuple(tuple(int(v) for v in col) for col in basis.modes.array.T)


def default_modes(lmax, nmax=1):
    return np.array(
        [
            (n, l, m, p)
            for n in range(nmax)
            for l in range(1, lmax + 1)  # noqa: E741
            for m in range(-l, l + 1)
            for p in (1, 0)
        ]
    )
