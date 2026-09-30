"""Spike #104: Kambe integrals with an imaginary lower limit (prototype code).

``I_n(x, eta) = int_eta^inf t^n exp(-x^2 t^2 / 2 + 1 / (2 t^2)) dt``, ``eta = -i s``.

Reference: mpmath quadrature along the ray t = eta + u e^{i phi}, phi = -arg(x) (the
direction in which exp(-x^2 t^2 / 2) decays), which stays in the lower half plane and
never encircles the essential singularity at t = 0 (the continuation of the real-eta
integral when eta rotates clockwise to -i s).
"""

import warnings

import mpmath as mp
import numpy as np
import treams.special as ts

from treax import special

warnings.filterwarnings("ignore")
mp.mp.dps = 30


def ref(n, x, eta):
    x, eta = mp.mpc(x), mp.mpc(eta)
    d = mp.exp(-1j * mp.arg(x))

    def f(u):
        t = eta + u * d
        return t**n * mp.exp(-(x**2) * t**2 / 2 + 1 / (2 * t**2)) * d

    return complex(mp.quad(f, [0, 1, 4, 16, mp.inf]))


rows = []
for k in [0.3, 1.1, 2.5, 6.0]:
    eta_e = max(np.sqrt(2 * np.pi) / (k * 1.1), 0.125 * np.sqrt(2 * np.pi))
    for rz in [0.05, 0.8]:
        krzeta = k * rz * eta_e
        for beta in [0.2, 0.9, 1.3, 8.0]:
            val = (beta**2 - 1) / (2 * eta_e**2)
            x = np.sqrt(complex(-2 * val * krzeta**2))
            if x.imag == 0:
                x = complex(x.real, 1e-100)
            e = -1j / krzeta
            ns = np.arange(-9, 1)
            r = np.array([ref(int(n), x, e) for n in ns])
            t = np.array([ts.intkambe(int(n), x, e) for n in ns])
            j = np.asarray(special.intkambe_table(-9, 0, x, e))
            et = np.max(np.abs(t - r) / np.abs(r))
            ej = np.max(np.abs(j - r) / np.abs(r))
            rows.append((k, rz, beta, x, e, et, ej))
            case = f"k={k} rz={rz} beta={beta} x={x:.3g} eta={e:.3g}"
            print(f"{case}  treams {et:.1e}  treax {ej:.1e}")
