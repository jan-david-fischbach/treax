"""Spike E1.1 accuracy: strategies vs mpmath (40 digits) and vs treams.

Prints markdown tables of the max relative error |f - ref| / |ref| per |z| band, over
orders 0..50 and several arguments per |z|. Run from this directory:
`python accuracy.py` (treams optional).
"""

import sys

import jax
import mpmath as mp
import numpy as np

jax.config.update("jax_enable_x64", True)

import strategies as s  # noqa: E402
import xsf_strategy as xs  # noqa: E402

NMAX = 50
BANDS = [(1e-3, 0.1), (0.1, 1), (1, 10), (10, 50), (50, 1e3 + 1)]


def arguments():
    x = np.logspace(-3, 3, 31)
    zs = [x + 0j, x * (1 + 0.2j), x - 1j, -x + 0.5j]
    z = np.concatenate(zs)
    return z[np.abs(z.imag) <= 60]


def mp_table(z, kind):
    mp.mp.dps = 40
    out = np.empty((z.size, NMAX + 1), complex)
    for i, zi in enumerate(z):
        zm = mp.mpc(zi.real, zi.imag)
        for n in range(NMAX + 1):
            if kind == "sph_h1":
                v = mp.sqrt(mp.pi / (2 * zm)) * mp.hankel1(n + mp.mpf(1) / 2, zm)
            elif kind == "sph_j":
                v = mp.sqrt(mp.pi / (2 * zm)) * mp.besselj(n + mp.mpf(1) / 2, zm)
            else:
                v = mp.hankel1(n, zm)
            out[i, n] = complex(v)
    return out


def relerr(a, ref):
    a = np.asarray(a)
    with np.errstate(all="ignore"):
        err = np.abs(a - ref) / np.abs(ref)
    finite_ref = np.isfinite(ref) & (np.abs(ref) > 1e-300)
    err = np.where(finite_ref, err, 0.0)
    return np.where(np.isnan(err), np.inf, err)


def band_table(z, errs):
    cols = [f"{lo:g} <= abs(z) < {hi:g}" for lo, hi in BANDS]
    head = "| strategy | " + " | ".join(cols)
    lines = [head + " |", "|---" * (len(BANDS) + 1) + "|"]
    for name, e in errs.items():
        cells = []
        for lo, hi in BANDS:
            m = (np.abs(z) >= lo) & (np.abs(z) < hi)
            cells.append(f"{e[m].max():.1e}" if m.any() else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    z = arguments()
    jit = lambda f: jax.jit(f, static_argnums=0)  # noqa: E731
    ref = {k: mp_table(z, k) for k in ("sph_h1", "cyl_h1", "sph_j")}

    print(f"## vs mpmath ({z.size} arguments x orders 0..{NMAX})\n")
    print("### spherical_hankel1\n")
    errs = {
        "(a) loop": relerr(jit(s.spherical_hankel1_loop)(NMAX, z), ref["sph_h1"]),
        "(b) table": relerr(jit(s.spherical_hankel1_table)(NMAX, z), ref["sph_h1"]),
        "(c) scipy": relerr(jit(s.spherical_hankel1_callback)(NMAX, z), ref["sph_h1"]),
    }
    if xs.available():
        errs["(d) xsf"] = relerr(jit(xs.spherical_hankel1_xsf)(NMAX, z), ref["sph_h1"])
    print(band_table(z, errs))
    print("\n### hankel1 (integer order)\n")
    errs = {
        "(a) loop": relerr(jit(s.hankel1_loop)(NMAX, z), ref["cyl_h1"]),
        "(b) table": relerr(jit(s.hankel1_table)(NMAX, z), ref["cyl_h1"]),
        "(c) scipy": relerr(jit(s.hankel1_callback)(NMAX, z), ref["cyl_h1"]),
    }
    if xs.available():
        errs["(d) xsf"] = relerr(jit(xs.hankel1_xsf)(NMAX, z), ref["cyl_h1"])
    print(band_table(z, errs))
    print("\n### spherical_jn (stable direction)\n")
    import scipy.special as sc

    errs = {
        "upward": relerr(jit(s.spherical_jn_table_up)(NMAX, z), ref["sph_j"]),
        "Miller (b)": relerr(jit(s.spherical_jn_table_miller)(NMAX, z), ref["sph_j"]),
        "scipy spherical_jn": relerr(
            sc.spherical_jn(np.arange(NMAX + 1), z[:, None]), ref["sph_j"]
        ),
    }
    print(band_table(z, errs))

    try:
        import treams.special as ts
    except ImportError:
        print("\n(treams not installed)")
        return 0
    rng = np.random.default_rng(1)
    zt = rng.uniform(0.01, 60, 20000) + 1j * rng.uniform(-3, 3, 20000)
    n = np.arange(NMAX + 1)
    tref = {
        "sph": ts.spherical_hankel1(n, zt[:, None]),
        "cyl": ts.hankel1(n, zt[:, None]),
    }
    print(f"\n## vs treams ({zt.size} random z, Re in (0.01, 60), |Im| < 3)\n")
    print("| strategy | spherical_hankel1 | hankel1 |\n|---|---|---|")
    rows = [
        ("(a) loop", s.spherical_hankel1_loop, s.hankel1_loop),
        ("(b) table", s.spherical_hankel1_table, s.hankel1_table),
        ("(c) scipy", s.spherical_hankel1_callback, s.hankel1_callback),
    ]
    if xs.available():
        rows.append(("(d) xsf", xs.spherical_hankel1_xsf, xs.hankel1_xsf))
    for name, fs, fc in rows:
        es = relerr(jit(fs)(NMAX, zt), tref["sph"]).max()
        ec = relerr(jit(fc)(NMAX, zt), tref["cyl"]).max()
        print(f"| {name} | {es:.1e} | {ec:.1e} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
