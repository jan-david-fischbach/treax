"""Spike E1.4: reverse-mode differentiability w.r.t. k and kpar for each strategy.

Run: ``uv run python benchmarks/spikes/e1_4_lattice/grad.py``

The loss is ``sum(Re S + Im S) / scale`` over all (K, l) with a fixed per-element scale
(|S| spans many decades at lmax = 10). The reverse-mode gradient is compared with a
central finite difference of the same function (step 1e-6 relative).
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import esum  # noqa: E402

LMAX = 10
A = np.array([[1.0, 0.0], [0.3, 1.1]])
R = {"r=0": np.zeros(2), "r!=0": np.array([0.2, 0.35])}
K0 = np.array([0.7, 3.0, 9.0])
KPAR0 = np.array([0.4, -0.2])


def make_loss(kind, strategy, r):
    nb = esum.prepass_shells(kind, LMAX, K0, KPAR0, A, r)

    def s_of(k, kpar):
        if strategy == "a":
            return esum.sum_cube(kind, LMAX, k, kpar, A, r)
        if strategy == "b":
            return esum.sum_cube(kind, LMAX, k, kpar, A, r, nb)
        return esum.sum_while(kind, LMAX, k, kpar, A, r)[0]

    scale = np.maximum(np.abs(np.asarray(s_of(jnp.asarray(K0), jnp.asarray(KPAR0)))), 1)

    def loss(k, kpar):
        s = s_of(k, kpar) / scale
        return jnp.sum(s.real + s.imag)

    return loss


def fd(loss, x, other, argnum, h=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h * max(1.0, abs(x[i]))
        args_p = [x + e, other] if argnum == 0 else [other, x + e]
        args_m = [x - e, other] if argnum == 0 else [other, x - e]
        g[i] = (
            float(loss(*map(jnp.asarray, args_p)))
            - float(loss(*map(jnp.asarray, args_m)))
        ) / (2 * e[i])
    return g


def main():
    print(
        "| sum | r | strategy | grad k: max rel err vs FD "
        "| grad kpar: max rel err vs FD |"
    )
    print("|---|---|---|---|---|")
    for kind in ["real", "rec"]:
        for rname, r in R.items():
            for strategy in "abc":
                loss = jax.jit(make_loss(kind, strategy, r))
                try:
                    gk, gp = jax.grad(loss, argnums=(0, 1))(
                        jnp.asarray(K0), jnp.asarray(KPAR0)
                    )
                    fk = fd(loss, K0, KPAR0, 0)
                    fp = fd(loss, KPAR0, K0, 1)

                    def rel(g, f):
                        return np.max(
                            np.abs(np.asarray(g) - f) / np.maximum(np.abs(f), 1e-3)
                        )

                    cells = f"{rel(gk, fk):.1e} | {rel(gp, fp):.1e}"
                except Exception as exc:  # noqa: BLE001 - report the failure mode
                    msg = str(exc).splitlines()[0][:90]
                    cells = f"fails: `{type(exc).__name__}: {msg}` | (same)"
                print(f"| {kind} | {rname} | {strategy} | {cells} |")


if __name__ == "__main__":
    main()
