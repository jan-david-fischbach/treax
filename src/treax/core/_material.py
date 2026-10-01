"""Material as a K-aware equinox Module (port of ``treams._material``, #52)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from treax import misc
from treax.core._util import as_inexact, concrete

__all__ = ["Material"]


def _param(x, name):
    x = as_inexact(x)
    if x.ndim > 1:
        raise ValueError(f"'{name}' must be a scalar or have shape (K,), got {x.shape}")
    return x


class Material(eqx.Module):
    r"""Linear, homogeneous, isotropic, local material (treams' _material.py:6).

    The constitutive relation in the frequency domain is

    .. math::

        \begin{pmatrix} \frac{1}{\epsilon_0} \boldsymbol D \\ c \boldsymbol B
        \end{pmatrix}
        = \begin{pmatrix} \epsilon & \mathrm i \kappa \\ -\mathrm i \kappa & \mu
        \end{pmatrix}
        \begin{pmatrix} \boldsymbol E \\ Z_0 \boldsymbol H \end{pmatrix}.

    Each parameter is a scalar or has shape ``(K,)`` (one value per wave number, for
    dispersive materials, ADR-001). All three are dynamic leaves and differentiable.

    Args:
        epsilon: Relative permittivity, another ``Material`` (copied) or a tuple/list
            of up to three parameters ``(epsilon, mu, kappa)``. Defaults to 1.
        mu: Relative permeability. Defaults to 1.
        kappa: Chirality parameter. Defaults to 0.

    Note:
        Only tuples and lists are unpacked into parameters. treams also unpacks NumPy
        arrays of length 1 to 3, which here are a dispersive ``epsilon`` of shape
        ``(K,)`` (docs/treams_discrepancies.md, D30).
    """

    epsilon: jax.Array
    mu: jax.Array
    kappa: jax.Array

    def __init__(self, epsilon=1, mu=1, kappa=0):
        """Initialization."""
        if isinstance(epsilon, Material):
            epsilon, mu, kappa = epsilon()
        elif isinstance(epsilon, tuple | list):
            if len(epsilon) > 3:
                raise ValueError("invalid material definition")
            epsilon, mu, kappa = (*epsilon, *(1, 1, 0)[len(epsilon) :])
        self.epsilon = _param(epsilon, "epsilon")
        self.mu = _param(mu, "mu")
        self.kappa = _param(kappa, "kappa")

    @classmethod
    def from_n(cls, n=1, impedance=None, kappa=0) -> Material:
        r"""Material from refractive index and relative impedance (_material.py:89).

        :math:`\epsilon = n / Z` and :math:`\mu = n Z`; ``kappa`` is set separately.

        Args:
            n: Refractive index. Defaults to 1.
            impedance: Relative impedance. Defaults to ``1 / n``.
            kappa: Chirality parameter. Defaults to 0.
        """
        n = as_inexact(n)
        impedance = 1 / n if impedance is None else impedance
        return cls(n / impedance, n * impedance, kappa)

    @classmethod
    def from_nmp(cls, ns=(1, 1), impedance=None) -> Material:
        r"""Material from the refractive indices of both helicities (_material.py:116).

        :math:`n = (n_- + n_+) / 2` and :math:`\kappa = (n_+ - n_-) / 2`.

        Args:
            ns: Negative and positive helicity refractive index. Defaults to (1, 1).
            impedance: Relative impedance. Defaults to ``1 / n``.
        """
        n = (ns[0] + ns[1]) * 0.5
        kappa = (ns[1] - ns[0]) * 0.5
        return cls.from_n(n, impedance, kappa)

    def __iter__(self):
        """Iterate over ``(epsilon, mu, kappa)``, e.g. for ``foo(*material)``."""
        return iter((self.epsilon, self.mu, self.kappa))

    def __call__(self) -> tuple:
        """The material parameters ``(epsilon, mu, kappa)``."""
        return self.epsilon, self.mu, self.kappa

    @property
    def n(self) -> jax.Array:
        r"""Refractive index :math:`\sqrt{\epsilon\mu}` with non-negative imag part."""
        n = jnp.sqrt(self.epsilon * self.mu)
        return jnp.where(jnp.imag(n) < 0, -n, n)

    @property
    def nmp(self) -> jax.Array:
        r"""Refractive indices :math:`n \mp \kappa` of both helicities, ``(..., 2)``."""
        return misc.refractive_index(self.epsilon, self.mu, self.kappa)

    @property
    def impedance(self) -> jax.Array:
        r"""Relative impedance :math:`\sqrt{\mu / \epsilon}`."""
        return jnp.sqrt(self.mu / self.epsilon)

    @property
    def ischiral(self) -> bool:
        """Whether ``kappa`` is nonzero (for any wave number; needs concrete values)."""
        return bool(np.any(concrete(self.kappa, "Material.ischiral") != 0))

    @property
    def isreal(self) -> bool:
        """Whether all parameters are real (needs concrete values)."""
        return all(
            bool(np.all(np.imag(concrete(x, "Material.isreal")) == 0)) for x in self
        )

    def ks(self, k0) -> jax.Array:
        """Wave numbers in the medium for both helicities (_material.py:262).

        Args:
            k0: Vacuum wave number, scalar or ``(K,)``.

        Returns:
            Shape ``(..., 2)``: negative helicity first. For achiral materials both
            entries are equal. A ``K`` axis of ``k0`` or of the material leads.
        """
        return jnp.asarray(k0)[..., None] * self.nmp

    def krhos(self, k0, kz, pol) -> jax.Array:
        r"""Radial part :math:`\sqrt{k^2 - k_z^2}` (_material.py:278).

        Args:
            k0: Vacuum wave number, scalar or ``(K,)``.
            kz: z-component of the wave vector, broadcasting with ``pol``.
            pol: Static polarization indices (int or host array).

        Returns:
            Complex array with non-negative imaginary part, shape
            ``(K, *broadcast(kz, pol))`` (no ``K`` axis for scalar ``k0`` and material).
        """
        return misc.wave_vec_z(kz, 0, self.ks(k0)[..., np.asarray(pol)])

    def kzs(self, k0, kx, ky, pol) -> jax.Array:
        r"""z-component :math:`\sqrt{k^2 - k_x^2 - k_y^2}` (_material.py:298).

        Args:
            k0: Vacuum wave number, scalar or ``(K,)``.
            kx: x-component of the wave vector.
            ky: y-component of the wave vector.
            pol: Static polarization indices (int or host array).

        Returns:
            Complex array with non-negative imaginary part (see :meth:`krhos`).
        """
        return misc.wave_vec_z(kx, ky, self.ks(k0)[..., np.asarray(pol)])

    def __eq__(self, other) -> bool:
        """Equal if all parameters are equal; compares with tuples of up to 3 values.

        Needs concrete values.
        """
        if other is None:
            return False
        if not isinstance(other, Material):
            other = Material(*other)
        return all(
            bool(np.all(concrete(a, "Material ==") == concrete(b, "Material ==")))
            for a, b in zip(self, other, strict=True)
        )

    __hash__ = None

    def __str__(self) -> str:
        """All three material parameters."""
        return "(" + ", ".join(str(np.asarray(x)) for x in self) + ")"

    def __repr__(self) -> str:
        """Representation that allows recreating the object."""
        return self.__class__.__name__ + str(self)
