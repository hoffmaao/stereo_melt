"""Viscosity field of a shelf from its DIFFICE_jax inversion, as graph_melt reads it (``run_trunk.py --eta-field``).

The fitted viscosity (Pa s, column mean, secant) of ``pig/scripts/diffice_knots.py`` on the shelf's 250 m grid; the geometric mean where several
knots cover a cell (Pine Island's convention, ``pig_eta_field_250m_diffice_k5.npz``)::

    $PY -m shelves.write_eta_field --shelf thwaites --name bedmachine

Reads ``processed/<shelf>_diffice_knots_<name>.npz`` (grid) and ``results/diffice/<shelf>_<name>.npz``; writes ``processed/<shelf>_eta_field_250m_diffice_<name>.npz``.
"""
from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shelves import config


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    grid, fit = np.load(P.processed / f"{P.shelf.name}_diffice_knots_{a.name}.npz"), np.load(P.results / "diffice" / f"{P.shelf.name}_{a.name}.npz")
    x, y = grid["x"], grid["y"]
    total, n = np.zeros((y.size, x.size)), np.zeros((y.size, x.size), int)
    for k in range(fit["knots"].size):
        i = np.rint((fit[f"xy_{k}"][:, 1] - y[0]) / (y[1] - y[0])).astype(int)
        j = np.rint((fit[f"xy_{k}"][:, 0] - x[0]) / (x[1] - x[0])).astype(int)
        total[i, j] += np.log(fit[f"mu_{k}"])
        n[i, j] += 1
    eta = np.where(n > 0, np.exp(total / np.maximum(n, 1)), np.nan)
    out = P.processed / f"{P.shelf.name}_eta_field_250m_diffice_{a.name}.npz"
    np.savez(out, x=x, y=y, eta_pas=eta, mask=(n > 0).astype(np.uint8), n_knots=n.astype(np.int8), rho_i=918.0, rho_w=1027.0, form=f"diffice_{a.name}",
             knots=fit["knots"], source=str(P.results / "diffice" / f"{P.shelf.name}_{a.name}.npz"))
    q = np.nanpercentile(eta, (5, 25, 50, 75, 95))
    print(f"{P.shelf.title}: viscosity 5/25/50/75/95 % " + "/".join(f"{v:.2g}" for v in q) + f" Pa s over {(n > 0).sum()} cells\nwrote {out}", flush=True)
    fig, ax = plt.subplots(figsize=(7, 6.5), layout="constrained")
    im = ax.imshow(np.log10(eta), extent=(x[0] / 1e3, x[-1] / 1e3, y[-1] / 1e3, y[0] / 1e3), cmap="viridis", vmin=12.5, vmax=15, interpolation="nearest")
    fig.colorbar(im, shrink=.8, label="log10 viscosity (Pa s)")
    ax.set(xlabel="x (km)", ylabel="y (km)", title=f"{P.shelf.title}, {a.name}")
    fig.savefig(P.figures / f"{P.shelf.name}_eta_{a.name}.png", dpi=170)
    return 0


if __name__ == "__main__":
    sys.exit(main())
