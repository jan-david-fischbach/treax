"""Transmission map of a sphere metasurface over frequency and angle of incidence.

Not in treams' examples: a square array of spheres on a thin slab (as in
``array_spheres``), transmittance for 100 frequencies x 20 angles. All 2000
configurations form one K axis (frequency and tangential wave vector per entry), so
the lattice sums and the S-matrix algebra run as one batched computation. treams
loops over all configurations (``treams_reference``).
"""

import _common  # noqa: F401 (persistent compilation cache)
import jax.numpy as jnp
import numpy as np

import treax

MATERIAL_SPHERE = treax.Material(4, 1, 0.05)
WAVELENGTHS = np.linspace(350, 600, 100)
ANGLES = np.linspace(0, np.radians(40), 20)


def _grid(wavelengths, angles):
    k0 = 2 * np.pi / np.asarray(wavelengths)
    kk, aa = np.meshgrid(k0, angles, indexing="ij")
    return kk.ravel(), aa.ravel()


def compute(wavelengths=WAVELENGTHS, angles=ANGLES, lmax=2, radius=100, pitch=500,
            thickness=10, material_slab=3, chunk=500):  # fmt: skip
    """Transmittance ``(len(wavelengths), len(angles))``."""
    k0s, ang = _grid(wavelengths, angles)
    lattice = treax.Lattice.square(pitch)
    out = []
    for i in range(0, len(k0s), chunk):
        k0 = jnp.asarray(k0s[i : i + chunk])
        kpar = np.stack(
            [np.zeros(len(k0)), np.asarray(k0) * np.sin(ang[i : i + chunk])], -1
        )
        spheres = treax.TMatrix.sphere(lmax, k0, radius, [MATERIAL_SPHERE, 1])
        spheres = spheres.latticeinteraction.solve(lattice, kpar)
        pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
        plw = treax.plane_wave(kpar, [1, 0, 0], k0=k0, basis=pwb, material=1)
        slab = treax.SMatrices.slab(thickness, pwb, k0, [1, material_slab, 1])
        dist = treax.SMatrices.propagation([0, 0, radius], pwb, k0, 1)
        total = treax.SMatrices.stack(
            [slab, dist, treax.SMatrices.from_array(spheres, pwb)]
        )
        out.append(np.asarray(total.tr(plw)[0]))
    return dict(t=np.concatenate(out).reshape(len(wavelengths), len(angles)))


def treams_reference(wavelengths=WAVELENGTHS, angles=ANGLES, lmax=2, radius=100,
                     pitch=500, thickness=10, material_slab=3):  # fmt: skip
    """The same with treams, one configuration after the other."""
    import treams

    lattice = treams.Lattice.square(pitch)
    k0s, ang = _grid(wavelengths, angles)
    t = []
    for k0, a in zip(k0s, ang, strict=True):
        kpar = [0, k0 * np.sin(a)]
        spheres = treams.TMatrix.sphere(
            lmax, k0, radius, [treams.Material(4, 1, 0.05), 1]
        )
        spheres = spheres.latticeinteraction.solve(lattice, kpar)
        pwb = treams.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
        plw = treams.plane_wave(kpar, [1, 0, 0], k0=k0, basis=pwb, material=1)
        slab = treams.SMatrices.slab(thickness, pwb, k0, [1, material_slab, 1])
        dist = treams.SMatrices.propagation([0, 0, radius], pwb, k0, 1)
        arr = treams.SMatrices.from_array(spheres, pwb)
        t.append(treams.SMatrices.stack([slab, dist, arr]).tr(plw)[0])
    return dict(t=np.array(t).reshape(len(wavelengths), len(angles)))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    t = compute()["t"]
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(np.degrees(ANGLES), WAVELENGTHS, t, shading="nearest")
    plt.colorbar(pcm).set_label("Transmittance")
    ax.set_xlabel("Angle of incidence (deg)")
    ax.set_ylabel("Wavelength (nm)")
    plt.show()
