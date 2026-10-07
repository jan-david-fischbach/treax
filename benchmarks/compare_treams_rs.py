"""Head-to-head benchmark of treax against treams-rs (the Rust port of treams).

Run with treams-rs installed next to treax (it is not a treax dependency)::

    uv run --with treams-rs python benchmarks/compare_treams_rs.py --cpus 0-7 \
        --out benchmarks/results/treams_rs.json [--filter cluster] [--md table.md]

Every (case, library) pair runs in a fresh process pinned to the same CPU set
(``taskset``), so the idle thread pool of one library never competes with the other,
and both get the same thread budget (``TREAMS_RS_NUM_THREADS`` for treams-rs; XLA uses
the CPUs of the affinity mask). treax is timed as a ``jax.jit`` program: ``compile_s``
is the first call (trace, compile, run), ``treax`` the median warm call. treams-rs is
timed eagerly (it has no compilation step); ``first_s`` is its first call.
``build_s`` is the setup before the first call (for the treax lattice cases mainly
``estimate_nshells``). Inputs are
identical; each child saves its result, and the parent reports the relative
difference between the two libraries before reporting any time.

``--jax-cache`` also times treax's first call in a fresh process whose persistent
compilation cache the timed run populated (tracing still runs, XLA compilation is
read from the cache).

``--platform cuda`` runs treax on the GPU; with ``--reuse old.json`` the treams-rs times
come from an earlier run (treams-rs is CPU only), and the GPU results are checked
against treax on the CPU instead.

treams-rs takes a scalar ``k0`` everywhere, so spectra loop over the wave numbers in
Python. That is how treams-rs is used; treax evaluates the ``K`` axis in one batch.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- cases
#
# A case is ``name -> (params, treax_builder, treams_rs_builder)``. A builder returns a
# zero-argument callable whose result is a dict of NumPy arrays (compared between the
# libraries). The treax builder returns ``(fn, args)`` with ``fn`` jitted.

EPS_SI = 12.25 + 0.05j


def _cluster_geometry(n):
    """``n`` spheres on a jittered cubic grid (pitch 250 nm), radii 60-90 nm."""
    side = int(np.ceil(n ** (1 / 3)))
    idx = np.stack(np.unravel_index(np.arange(n), (side,) * 3), -1).astype(float)
    pos = 250.0 * idx + 10.0 * np.sin(np.arange(3 * n)).reshape(n, 3)
    pos -= pos.mean(0)
    radii = 60.0 + 30.0 * (0.5 + 0.5 * np.cos(np.arange(n)))
    return pos, radii


def _tx_spheres(treax, lmax, k0s, radii, mats):
    """Sphere T-matrices: batched where treax has ``TMatrix.spheres`` (one compile)."""
    if hasattr(treax.TMatrix, "spheres"):
        return treax.TMatrix.spheres(lmax, k0s, radii, mats)
    return [treax.TMatrix.sphere(lmax, k0s, r, mats) for r in radii]


def _k0s(nk, lo=600.0, hi=700.0):
    return 2 * np.pi / np.linspace(lo, hi, nk)


# ---- special.spherical_jn: orders 0..L for complex arguments ---------------------


def spherical_jn_inputs(n, lmax):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.1, 30, n) + 1j * rng.uniform(-1, 1, n)
    return np.arange(lmax + 1)[:, None], z[None, :]


def tx_spherical_jn(n, lmax):
    import jax

    import treax

    ls, z = spherical_jn_inputs(n, lmax)
    fn = jax.jit(lambda z: treax.special.spherical_jn(ls, z))
    return (lambda z: {"jn": fn(z)}), (z,)


def rs_spherical_jn(n, lmax):
    import treams_rs as tr

    ls, z = spherical_jn_inputs(n, lmax)
    return lambda: {"jn": tr.special.spherical_jn(ls, z)}


# ---- sw.translate: full (K, N, N) translation matrix -----------------------------


def _sw_modes(lmax):
    out = [(l, m, p) for l in range(1, lmax + 1) for m in range(-l, l + 1)  # noqa: E741
           for p in (1, 0)]  # fmt: skip
    return tuple(np.array(c) for c in zip(*out, strict=True))


def translate_inputs(k, lmax):
    return _sw_modes(lmax), np.linspace(0.5, 5, k) + 0.01j, np.array([0.3, -0.4, 0.8])


def tx_translate(k, lmax):
    import jax

    from treax import sw

    modes, ks, r = translate_inputs(k, lmax)
    fn = jax.jit(lambda ks, r: sw.translate_matrix(modes, modes, ks, r))
    return (lambda ks, r: {"tl": fn(ks, r)}), (ks, r)


def rs_translate(k, lmax):
    import treams_rs as tr

    (l, m, p), ks, r = translate_inputs(k, lmax)  # noqa: E741
    rr = np.linalg.norm(r)
    th, ph = np.arccos(r[2] / rr), np.arctan2(r[1], r[0])
    o = (l[:, None], m[:, None], p[:, None])
    kr = (ks * rr)[:, None, None]
    return lambda: {"tl": tr.sw.translate(*o, l, m, p, kr, th, ph)}


# ---- sphere spectrum: T-matrix and orientation-averaged cross sections -----------


def tx_sphere(k, lmax):
    import jax
    import jax.numpy as jnp

    import treax

    mats = [treax.Material(EPS_SI), treax.Material()]

    @jax.jit
    def fn(k0s):
        tm = treax.TMatrix.sphere(lmax, k0s, 100.0, mats)
        return {"xs": jnp.stack([tm.xs_sca_avg, tm.xs_ext_avg], -1)}

    return fn, (jnp.asarray(_k0s(k)),)


def rs_sphere(k, lmax):
    import treams_rs as tr

    def fn():
        out = []
        for k0 in _k0s(k):
            xs = tr.sphere_tmatrix(k0=k0, lmax=lmax, radius=100.0, material=EPS_SI)
            avg = xs.average_cross_sections
            out.append([avg.scattering, avg.extinction])
        return {"xs": np.array(out)}

    return fn


# ---- cluster: N spheres, interaction solve, plane-wave cross sections ------------


def tx_cluster(n, lmax, k):
    import jax
    import jax.numpy as jnp

    import treax

    pos, radii = _cluster_geometry(n)
    mats = [treax.Material(EPS_SI), treax.Material()]

    @jax.jit
    def fn(k0s, pos, radii):
        spheres = _tx_spheres(treax, lmax, k0s, radii, mats)
        tm = treax.TMatrix.cluster(spheres, pos).interaction.solve()
        inc = treax.plane_wave([0.0, 0.0, 1.0], 1, k0=k0s, material=1)
        return {"xs": jnp.stack(tm.xs(inc.expand(tm.basis)), -1)}

    return fn, (jnp.asarray(_k0s(k)), jnp.asarray(pos), jnp.asarray(radii))


def rs_cluster(n, lmax, k):
    import treams_rs as tr

    pos, radii = _cluster_geometry(n)

    def fn():
        out = []
        for k0 in _k0s(k):
            spheres = [tr.sphere_tmatrix(k0=k0, lmax=lmax, radius=r, material=EPS_SI)
                       for r in radii]  # fmt: skip
            tm = tr.Cluster(spheres, positions=pos).solve()
            inc = tr.plane_wave(direction=[0, 0, 1], pol=1, k0=k0)
            xs = tm.cross_sections(inc)
            out.append([xs.scattering, xs.extinction])
        return {"xs": np.array(out)}

    return fn


# ---- field map: 4-sphere cluster (treams' cluster example), scattered E on a grid --

FIELD_RADII = np.array([110.0, 90.0, 80.0, 75.0])
FIELD_POS = (220 / np.sqrt(24)) * np.array(
    [[np.sqrt(8), 0, -1], [-np.sqrt(2), np.sqrt(6), -1], [-np.sqrt(2), -np.sqrt(6), -1],
     [0, 0, 3]]
)  # fmt: skip


def _field_grid(npts):
    x = np.linspace(-300, 300, npts)
    xx, zz = np.meshgrid(x, x, indexing="ij")
    grid = np.stack([xx, np.zeros_like(xx), zz], -1).reshape(-1, 3)
    d = np.linalg.norm(grid[:, None, :] - FIELD_POS[None], axis=-1)
    return grid[np.all(d > FIELD_RADII + 1.0, axis=1)]  # outside every sphere


def tx_field(npts, lmax):
    import jax
    import jax.numpy as jnp

    import treax

    grid = _field_grid(npts)
    mats = [treax.Material(16 + 0.5j), treax.Material()]
    k0 = 2 * np.pi / 1000

    @jax.jit
    def fn(k0, grid):
        spheres = _tx_spheres(treax, lmax, k0, FIELD_RADII, mats)
        tm = treax.TMatrix.cluster(spheres, FIELD_POS).interaction.solve()
        inc = treax.plane_wave(jnp.stack([k0, 0.0, 0.0]), 1, k0=k0, material=1)
        sca = tm @ inc.expand(tm.basis)
        return {"e": sca.efield(grid).data[0]}

    return fn, (jnp.asarray(k0), jnp.asarray(grid))


def rs_field(npts, lmax):
    import treams_rs as tr

    grid = _field_grid(npts)
    k0 = 2 * np.pi / 1000

    def fn():
        spheres = [tr.sphere_tmatrix(k0=k0, lmax=lmax, radius=r, material=16 + 0.5j)
                   for r in FIELD_RADII]  # fmt: skip
        tm = tr.Cluster(spheres, positions=FIELD_POS).solve()
        inc = tr.plane_wave(direction=[1, 0, 0], pol=1, k0=k0)
        return {"e": tm.scatter(inc).efield(grid)}

    return fn


# ---- periodic array on a slab (treams' array_spheres example) --------------------

ARRAY_MAT = (4, 1, 0.05)


def _array_k0s(k):
    return 2 * np.pi * np.linspace(1 / 600, 1 / 350, k, endpoint=False)


def tx_array(k, lmax):
    import jax
    import jax.numpy as jnp

    import treax

    k0s = _array_k0s(k)
    lattice = treax.Lattice.square(500)
    kpar = np.stack([np.zeros(k), 0.3 * k0s], -1)
    pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, 0.02)
    mats = [treax.Material(*ARRAY_MAT), treax.Material()]

    def model(k0s, kpar, nshells=None):
        spheres = treax.TMatrix.sphere(lmax, k0s, 100.0, mats)
        spheres = spheres.latticeinteraction.solve(lattice, kpar, nshells=nshells)
        slab = treax.SMatrices.slab(10.0, pwb, k0s, [1, 3, 1])
        dist = treax.SMatrices.propagation([0, 0, 100.0], pwb, k0s, 1)
        array = treax.SMatrices.from_array(spheres, pwb)
        total = treax.SMatrices.stack([slab, dist, array])
        plw = treax.plane_wave(kpar, [1, 0, 0], k0=k0s, basis=pwb, material=1)
        return {"tr": jnp.stack(total.tr(plw), -1)}

    nshells = treax.lattice.estimate_nshells(model, k0s, kpar)
    fn = jax.jit(lambda k0s, kpar: model(k0s, kpar, nshells))
    return fn, (jnp.asarray(k0s), jnp.asarray(kpar))


def rs_array(k, lmax):
    import treams_rs as tr

    lattice = tr.Lattice.square(500)

    def fn():
        out = []
        for k0 in _array_k0s(k):
            kpar = [0, 0.3 * k0]
            sphere = tr.sphere_tmatrix(k0=k0, lmax=lmax, radius=100.0,
                                       material=tr.Material(*ARRAY_MAT))  # fmt: skip
            spheres = tr.solve_periodic(sphere, lattice=lattice, kpar=kpar)
            ports = tr.PlaneWavePorts.diffr_orders(kpar, lattice, 0.02)
            slab = tr.slab(k0=k0, basis=ports, thickness=10.0, material=3)
            gap = tr.propagation(k0=k0, basis=ports, distance=100.0)
            total = tr.stack([slab, gap, spheres.to_smatrix(ports)])
            kz = np.sqrt(k0**2 - kpar[1] ** 2)
            inc = tr.plane_wave(direction=[0, kpar[1], kz], pol=[1, 0, 0], k0=k0)
            p = total.power(inc)
            out.append([p.transmission, p.reflection])
        return {"tr": np.array(out)}

    return fn


# ---- gradient: band-averaged extinction of a cluster w.r.t. radii and positions ---


def tx_grad(n, lmax, k):
    import jax
    import jax.numpy as jnp

    import treax

    pos, radii = _cluster_geometry(n)
    mats = [treax.Material(EPS_SI), treax.Material()]

    def objective(radii, pos, k0s):
        spheres = _tx_spheres(treax, lmax, k0s, radii, mats)
        tm = treax.TMatrix.cluster(spheres, pos).interaction.solve()
        inc = treax.plane_wave([0.0, 0.0, 1.0], 1, k0=k0s, material=1)
        return jnp.mean(tm.xs(inc.expand(tm.basis))[1])

    vg = jax.jit(jax.value_and_grad(objective, argnums=(0, 1)))

    def fn(radii, pos, k0s):
        v, (gr, gp) = vg(radii, pos, k0s)
        return {"value": v, "grad_r": gr, "grad_pos": gp}

    return fn, (jnp.asarray(radii), jnp.asarray(pos), jnp.asarray(_k0s(k)))


def rs_grad(n, lmax, k):
    import jax
    import jax.numpy as jnp
    import treams_rs as tr

    jax.config.update("jax_enable_x64", True)
    pos, radii = _cluster_geometry(n)
    k0s = _k0s(k)

    def objective(radii, pos):
        ext = 0.0
        for k0 in k0s:
            spheres = [
                tr.sphere_tmatrix(k0=k0, lmax=lmax, radius=r, material=EPS_SI)
                for r in radii
            ]
            tm = tr.Cluster(spheres, positions=pos).solve()
            inc = tr.plane_wave(direction=[0, 0, 1], pol=1, k0=k0)
            ext = ext + tm.cross_sections(inc).extinction
        return ext / len(k0s)

    vg = jax.value_and_grad(objective, argnums=(0, 1))

    def fn():
        v, (gr, gp) = vg(jnp.asarray(radii), jnp.asarray(pos))
        return {"value": np.asarray(v), "grad_r": np.asarray(gr),
                "grad_pos": np.asarray(gp)}  # fmt: skip

    return fn


# ---- qBIC metasurface maps -----------------------------------------------------------
#
# A square array (pitch 450 nm) of silicon sphere dimers along x. A radius difference
# dr between the two spheres turns a symmetry-protected bound state in the continuum
# into a quasi-BIC near 710 nm whose width grows with dr. Below the diffraction limit
# only the zeroth order propagates, so the S-matrix uses only that order. Every
# (wavelength, asymmetry) or (wavelength, angle) pair is one configuration; treax puts
# them on the K axis and evaluates jitted chunks of 500, treams-rs loops.

QBIC_PITCH, QBIC_R0, QBIC_EPS = 450.0, 95.0, 12.25 + 0.001j
QBIC_POS = np.array([[-QBIC_PITCH / 4, 0, 0], [QBIC_PITCH / 4, 0, 0]])
QBIC_CHUNK = 500


def _qbic_configs(kind, nwl, n):
    """Flattened ``k0, kpar (along y), r1, r2`` of all configurations."""
    k0 = 2 * np.pi / np.linspace(650, 950, nwl)
    if kind == "asymmetry":
        dr = np.linspace(0, 20, n)
        kk, dd = np.meshgrid(k0, dr, indexing="ij")
        kk, dd = kk.ravel(), dd.ravel()
        kpar = np.zeros((kk.size, 2))
    else:  # angle of incidence in the yz plane (s polarized, E along the dimer)
        th = np.radians(np.linspace(0, 25, n))
        kk, tt = np.meshgrid(k0, th, indexing="ij")
        kk, tt = kk.ravel(), tt.ravel()
        dd = np.full(kk.size, 10.0)
        kpar = np.stack([np.zeros(kk.size), kk * np.sin(tt)], -1)
    return kk, kpar, QBIC_R0 + dd / 2, QBIC_R0 - dd / 2


def tx_qbic(kind, nwl, n, lmax):
    import jax
    import jax.numpy as jnp

    import treax

    lattice = treax.Lattice.square(QBIC_PITCH)
    mats = [treax.Material(QBIC_EPS), treax.Material()]
    orders = np.array([[0, 0]])  # static: the traced kpar keeps the basis fixed

    def model(k0, kpar, r1, r2, nshells=None):
        s1 = treax.TMatrix.sphere(lmax, k0, r1[None], mats)  # one radius per entry
        s2 = treax.TMatrix.sphere(lmax, k0, r2[None], mats)
        cell = treax.TMatrix.cluster([s1, s2], QBIC_POS)
        arr = cell.latticeinteraction.solve(lattice, kpar, nshells=nshells)
        pwb = treax.PlaneWaveBasisByComp.diffr_orders(kpar, lattice, orders=orders)
        plw = treax.plane_wave(kpar, [1, 0, 0], k0=k0, basis=pwb, material=1)
        return treax.SMatrices.from_array(arr, pwb).tr(plw)[0]

    cfg = _qbic_configs(kind, nwl, n)
    nshells = treax.lattice.estimate_nshells(model, *cfg)
    chunk = jax.jit(lambda *c: model(*c, nshells=nshells))

    def fn(*cfg):
        ts = [chunk(*(jnp.asarray(c[i : i + QBIC_CHUNK]) for c in cfg))
              for i in range(0, cfg[0].shape[0], QBIC_CHUNK)]  # fmt: skip
        return {"t": jnp.concatenate(ts).reshape(nwl, n)}

    return fn, cfg


def rs_qbic(kind, nwl, n, lmax):
    import treams_rs as tr

    lattice = tr.Lattice.square(QBIC_PITCH)
    cfg = _qbic_configs(kind, nwl, n)

    def fn():
        t = []
        for k0, kpar, r1, r2 in zip(*cfg, strict=True):
            spheres = [tr.sphere_tmatrix(k0=k0, lmax=lmax, radius=r, material=QBIC_EPS)
                       for r in (r1, r2)]  # fmt: skip
            cell = tr.Cluster(spheres, positions=QBIC_POS)
            resp = tr.solve_periodic(cell, lattice=lattice, kpar=kpar)
            ports = tr.PlaneWavePorts.diffr_orders(kpar, lattice, 1e-4)
            kz = np.sqrt(k0**2 - kpar[1] ** 2)
            inc = tr.plane_wave(direction=[0, kpar[1], kz], pol=[1, 0, 0], k0=k0)
            t.append(resp.to_smatrix(ports).power(inc).transmission)
        return {"t": np.array(t).reshape(nwl, n)}

    return fn


CASES = {
    "special.spherical_jn": (
        [dict(n=10_000, lmax=10), dict(n=1_000_000, lmax=10)],
        tx_spherical_jn, rs_spherical_jn),
    "sw.translate_matrix": (
        [dict(k=1, lmax=4), dict(k=1, lmax=10), dict(k=64, lmax=10)],
        tx_translate, rs_translate),
    "sphere.spectrum": (
        [dict(k=1, lmax=10), dict(k=100, lmax=10)], tx_sphere, rs_sphere),
    "cluster.xs": (
        [dict(n=8, lmax=3, k=1), dict(n=64, lmax=3, k=1), dict(n=8, lmax=3, k=32),
         dict(n=64, lmax=3, k=16), dict(n=216, lmax=3, k=1)],
        tx_cluster, rs_cluster),
    "cluster.field": ([dict(npts=101, lmax=3)], tx_field, rs_field),
    "array.spectrum": (
        [dict(k=1, lmax=3), dict(k=20, lmax=3)], tx_array, rs_array),
    "cluster.grad": (
        [dict(n=8, lmax=2, k=1), dict(n=8, lmax=2, k=16)], tx_grad, rs_grad),
    "qbic.asymmetry_map": (
        [dict(kind="asymmetry", nwl=200, n=20, lmax=3)], tx_qbic, rs_qbic),
    "qbic.angle_map": ([dict(kind="angle", nwl=200, n=20, lmax=3)], tx_qbic, rs_qbic),
}  # fmt: skip


# --------------------------------------------------------------------------- child


def _median_time(fn, min_time, repeat):
    times = []
    t_start = time.perf_counter()
    while len(times) < repeat or time.perf_counter() - t_start < min_time:
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
        if len(times) >= 200:
            break
    return float(np.median(times)), float(np.min(times)), len(times)


def child(name, lib, params, out_npz, min_time, repeat):
    _, tx_build, rs_build = CASES[name]
    if lib == "treax":
        import jax

        cache = os.environ.get("TREAX_BENCH_JAX_CACHE")
        if cache:  # persistent compilation cache (populated by an earlier process)
            jax.config.update("jax_compilation_cache_dir", cache)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)

        t = time.perf_counter()
        fn_, args = tx_build(**params)  # includes estimate_nshells of the lattice cases
        build = time.perf_counter() - t

        def fn():
            return jax.block_until_ready(fn_(*args))

    else:
        t = time.perf_counter()
        fn = rs_build(**params)
        build = time.perf_counter() - t
    t = time.perf_counter()
    res = fn()
    first = time.perf_counter() - t
    median, best, n = _median_time(fn, min_time, repeat)
    np.savez(out_npz, **{k: np.asarray(v) for k, v in res.items()})
    return dict(build_s=build, first_s=first, median_s=median, best_s=best, samples=n)


# -------------------------------------------------------------------------- parent


def _rel_diff(a_npz, b_npz):
    """Largest difference relative to the largest reference value; NaN if either
    result has a NaN or the shapes differ (``max(0.0, nan)`` would hide it)."""
    a, b = np.load(a_npz), np.load(b_npz)
    worst = 0.0
    for key in a.files:
        x, y = a[key], b[key]
        if x.shape != y.shape or np.isnan(x).any() or np.isnan(y).any():
            return float("nan")
        scale = max(np.max(np.abs(y)), 1e-300)
        worst = max(worst, float(np.max(np.abs(x - y)) / scale))
    return worst


def _versions():
    out = {}
    for mod in ("treax", "treams_rs", "jax", "numpy"):
        code = f"import {mod}; print({mod}.__version__)"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        out[mod] = r.stdout.strip() or None
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                       text=True)  # fmt: skip
    out["treax_commit"] = r.stdout.strip()
    try:
        cpu = next(line.split(":", 1)[1].strip()
                   for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))  # fmt: skip
    except (OSError, StopIteration):
        cpu = None
    out["cpu"] = cpu
    return out


def _gpu_name():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i",
         os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
        capture_output=True, text=True,
    )  # fmt: skip
    return r.stdout.strip() or None


def _reused(path):
    """treams-rs measurements of an earlier run, by (case, params)."""
    data = json.loads(Path(path).read_text())
    recs = {(r["case"], json.dumps(r["params"], sort_keys=True)): r
            for r in data["records"] if r.get("treams_rs")}  # fmt: skip
    return recs, data["meta"]


def _ncpus(spec):
    n = 0
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        n += int(hi or lo) - int(lo) + 1
    return n


def run_one(name, lib, params, cpus, min_time, repeat, tmp, platform="cpu",
            cache=None):  # fmt: skip
    tag = f"{lib}-{platform}-{abs(hash(str(params)))}"
    out_npz = os.path.join(tmp, f"{name}-{tag}.npz")
    cmd = [sys.executable, __file__, "--child", name, lib, json.dumps(params), out_npz,
           "--min-time", str(min_time), "--repeat", str(repeat)]  # fmt: skip
    # treams-rs is CPU only; JAX_PLATFORMS also keeps its JAX adapter on the CPU
    env = dict(os.environ, JAX_PLATFORMS="cpu" if lib == "treams_rs" else platform)
    if cache:
        env["TREAX_BENCH_JAX_CACHE"] = cache
    if cpus:
        cmd = ["taskset", "-c", cpus, *cmd]
        env["TREAMS_RS_NUM_THREADS"] = str(_ncpus(cpus))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(f"  {name} {params} {lib} failed:\n{r.stderr[-2000:]}", file=sys.stderr)
        return None, None
    return json.loads(r.stdout.strip().splitlines()[-1]), out_npz


def _fmt(s):
    if s is None:
        return "—"
    return f"{s * 1e3:.3g} ms" if s < 1 else f"{s:.3g} s"


def format_table(records):
    lines = ["| case | params | treax warm | treax first (compile) | treax first "
             "(cached) | treams-rs | treams-rs / treax | rel. diff |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in records:
        tx, rs = r.get("treax"), r.get("treams_rs")
        ratio = rs["median_s"] / tx["median_s"] if tx and rs else None
        p = " ".join(f"{k}={v}" for k, v in r["params"].items())
        lines.append(
            f"| {r['case']} | {p} | {_fmt(tx and tx['median_s'])} | "
            f"{_fmt(tx and tx['first_s'])} | {_fmt(tx and tx.get('first_cached_s'))} | "
            f"{_fmt(rs and rs['median_s'])} | "
            f"{f'{ratio:.2f}x' if ratio else '—'} | "
            f"{r['rel_diff']:.1e} |"
        )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--child", nargs=4, metavar=("CASE", "LIB", "PARAMS", "NPZ"))
    ap.add_argument("--cpus", default="0-7", help="taskset CPU list ('' = no pinning)")
    ap.add_argument("--filter", action="append", default=[])
    ap.add_argument("--libs", default="treax,treams_rs")
    ap.add_argument("--min-time", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--out", help="JSON results")
    ap.add_argument("--md", help="write the Markdown table here")
    ap.add_argument("--platform", default="cpu", help="JAX platform of treax (cuda)")
    ap.add_argument(
        "--reuse", metavar="JSON",
        help="take the treams-rs times from an earlier --out file instead of running "
        "treams-rs; agreement is then checked against treax on the CPU (which that "
        "run checked against treams-rs)",
    )  # fmt: skip
    ap.add_argument(
        "--jax-cache", action="store_true",
        help="also time treax's first call in a fresh process with the persistent "
        "compilation cache that the timed run populated (first_cached_s)",
    )  # fmt: skip
    a = ap.parse_args(argv)
    if a.child:
        name, lib, params, npz = a.child
        res = child(name, lib, json.loads(params), npz, a.min_time, a.repeat)
        print(json.dumps(res))
        return 0

    meta = dict(_versions(), cpus=a.cpus, date=time.strftime("%Y-%m-%d"),
                platform=a.platform)  # fmt: skip
    if a.platform != "cpu":
        meta["gpu"] = _gpu_name()
    reused = None
    if a.reuse:
        reused, meta["treams_rs_meta"] = _reused(a.reuse)
        meta["treams_rs_from"] = a.reuse
    print(json.dumps(meta), flush=True)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, (grid, _, _) in CASES.items():
            if a.filter and not any(f in name for f in a.filter):
                continue
            for params in grid:
                rec = dict(case=name, params=params)
                npzs = {}
                key = (name, json.dumps(params, sort_keys=True))
                old = (reused or {}).get(key)
                # one cache per case: a later case with the same program shapes would
                # otherwise find it compiled and its "cold" first call would hit
                tag = f"{name}-{abs(hash(json.dumps(params, sort_keys=True)))}"
                cache = os.path.join(tmp, f"jax-cache-{tag}") if a.jax_cache else None
                for lib in a.libs.split(","):
                    if old is not None and lib == "treams_rs":
                        rec[lib] = old["treams_rs"]  # not rerun
                        continue
                    rec[lib], npzs[lib] = run_one(
                        name, lib, params, a.cpus, a.min_time, a.repeat, tmp,
                        a.platform, cache,
                    )  # fmt: skip
                    if lib == "treax" and cache and rec[lib]:
                        # a fresh process: trace again, compile from the cache
                        hot, _ = run_one(name, lib, params, a.cpus, 0, 1, tmp,
                                         a.platform, cache)  # fmt: skip
                        rec[lib]["first_cached_s"] = hot and hot["first_s"]
                if npzs.get("treams_rs"):
                    ref = "treams_rs"
                elif a.platform == "cpu" and old is not None:
                    ref = None  # same treax code on the same CPU: keep the old check
                    rec["rel_diff"] = old["rel_diff"]
                    rec["rel_diff_vs"] = "treams-rs (reused run)"
                else:  # reference: one untimed treax CPU call
                    _, npzs["ref"] = run_one(name, "treax", params, a.cpus, 0, 1, tmp)
                    ref = "ref"
                    rec["rel_diff_vs"] = "treax-cpu"
                if ref is not None:
                    rec["rel_diff"] = (_rel_diff(npzs["treax"], npzs[ref])
                                       if npzs.get("treax") and npzs.get(ref)
                                       else float("nan"))  # fmt: skip
                records.append(rec)
                print(format_table([rec]).splitlines()[-1], flush=True)
    table = format_table(records)
    print("\n" + table)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(meta=meta, records=records), indent=1))
    if a.md:
        Path(a.md).write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
