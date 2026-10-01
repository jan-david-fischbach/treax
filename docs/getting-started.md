# Getting started

```python
import jax
import jax.numpy as jnp
import numpy as np
import treax
```

## A sphere spectrum

`TMatrix.sphere(lmax, k0, radius, materials)` takes `k0` as a scalar or an array
`(K,)`; the materials (from the inside out, the last one is the embedding) may have
parameters of shape `(K,)` for dispersion.

```python
wavelengths = jnp.linspace(400, 800, 20)  # nm
k0 = 2 * jnp.pi / wavelengths
eps = 12 + 1j * jnp.linspace(0.1, 0.5, 20)  # a dispersive permittivity
tm = treax.TMatrix.sphere(3, k0, 80, [treax.Material(eps), treax.Material()])
print(tm.data.shape)  # (20, 30, 30): one T-matrix per wave number
ext = tm.xs_ext_avg  # (20,) orientation-averaged extinction cross section
sca = tm.xs_sca_avg
```

## Illumination, scattered field and cross sections

```python
inc = treax.plane_wave([0, 0, 1], [1, 0], k0=k0, material=1)  # helicity amplitudes
sca_coef = tm @ inc.expand(tm.basis)  # scattered-field coefficients (K, N)
sigma_sca, sigma_ext = tm.xs(inc)  # (K,), (K,)

x = jnp.linspace(-200, 200, 21)
grid = jnp.stack(jnp.meshgrid(x, jnp.zeros(1), x, indexing="ij"), -1)[
    :, 0
]  # (21, 21, 3)
field = inc.efield(grid) + sca_coef.efield(grid)  # PhysicsArray (K, 21, 21, 3)
intensity = 0.5 * jnp.sum(jnp.abs(field.data) ** 2, -1)  # inside the sphere: not valid
```

## Clusters

```python
spheres = [
    treax.TMatrix.sphere(2, k0, r, [treax.Material(12.25), treax.Material()])
    for r in (60, 70, 80)
]
positions = [[0, 0, 0], [200, 0, 0], [0, 200, 0]]
cluster = treax.TMatrix.cluster(
    spheres, positions
).interaction.solve()  # (K, N, N) solve
sigma_sca, sigma_ext = cluster.xs(inc)
```

## Jit and gradients

All of the above are JAX computations: wrap them in `jax.jit` to compile them into one
program, and differentiate them with `jax.grad`.

```python
@jax.jit
def mean_extinction(radius, pos):
    sphere = treax.TMatrix.sphere(
        2, k0, radius, [treax.Material(12.25), treax.Material()]
    )
    tm = treax.TMatrix.cluster([sphere, sphere], pos).interaction.solve()
    return jnp.mean(tm.xs(inc)[1])


pos = jnp.array([[0.0, 0, 0], [180.0, 0, 0]])
value, (d_radius, d_pos) = jax.value_and_grad(mean_extinction, argnums=(0, 1))(
    70.0, pos
)
```

## Periodic arrangements

Lattice expansions (`latticeinteraction`, `TMatrixC.from_array`, `SMatrices.from_array`)
take the lattice and the tangential wave vector `kpar`. `kpar` may carry one value per
wave number (e.g. a fixed angle of incidence over a spectrum). They need concrete
`kpar` and lattice values (not inside `jit`).

```python
lattice = treax.Lattice.square(500)
kpar = np.stack([np.zeros(20), 0.3 * np.asarray(k0)], -1)  # (K, 2)
sphere = treax.TMatrix.sphere(2, k0, 100, [treax.Material(4), treax.Material()])
array = sphere.latticeinteraction.solve(lattice, kpar)
pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
smat = treax.SMatrices.from_array(array, pwb)
plw = treax.plane_wave(kpar, [1, 0, 0], k0=k0, basis=pwb, material=1)
transmittance, reflectance = smat.tr(plw)  # (K,), (K,)
```

## Next

- The [examples](examples.md) show complete workflows.
- The [migration guide](migration.md) lists the differences to treams.
- The [performance guide](performance.md) explains batching, chunking and the GPU.
