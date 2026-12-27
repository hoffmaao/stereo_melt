"""Viscosity field of a shelf from its strain rate and Glen's law (n = 3), as graph_melt reads it (``run_trunk.py --eta-field``).

Secant viscosity ``A^(-1/3) e^(-2/3) / 2`` with ``e`` the effective strain rate of the shelf's mean velocity after a Gaussian of ``--smooth`` m and
``A`` of Cuffey & Paterson (2010) at one depth-mean temperature: for a shelf without an inversion (``shelves.write_eta_field``), or beside one::

    $PY -m shelves.glen_eta_field --shelf beardmore_shelf --tag rec --temperature -20 --smooth 3000

Writes ``processed/<shelf>_eta_field_250m_glen_m<T>_s<km>km.npz`` on the grid of the tag's raw stack.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import os
import sys

import numpy as np
import xarray as xr
from scipy import ndimage

from shelves import config
from shelves.write_graph_verdicts import VELOCITY
from stereo_melt.dynamics.velocity_fusion import harmonic_infill_2d

YR = 86400.0 * 365.25


def rate_factor(t_c: float) -> float:
    """Glen's A (Pa^-3 s^-1) at ``t_c`` deg C, Cuffey & Paterson (2010, eq. 3.35)."""
    q = 60e3 if t_c < -10 else 115e3
    return 3.5e-25 * np.exp(-q / 8.314 * (1 / (t_c + 273.15) - 1 / 263.15))


def blur(f, ok, s):
    """Gaussian mean, the gaps (not ``ok``) filled from their rims first."""
    return ndimage.gaussian_filter(harmonic_infill_2d(np.where(ok, f, np.nan), np.ones(f.shape, bool)), s, mode="nearest")


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True, help="raw stack whose grid to use")
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--temperature", type=float, default=-20.0, help="depth-mean temperature (deg C)")
    ap.add_argument("--smooth", type=float, default=3000.0, help="Gaussian width of the velocities (m)")
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    os.environ["PIG_VELOCITY"] = VELOCITY[P.shelf.velocity]
    import pig.run_melt as rm
    with xr.open_dataset(P.stack(a.tag, a.res)) as ds:
        x, y = ds.x.values.astype(float), ds.y.values.astype(float)
    grid = xr.DataArray(np.zeros((y.size, x.size), np.float32), dims=("y", "x"), coords=dict(y=y, x=x))
    vx, vy, source = rm.load_velocity_on_grid(grid)
    vx, vy = (v.mean("time") if "time" in v.dims else v for v in (vx, vy))
    vx, vy = np.asarray(vx.values, float), np.asarray(vy.values, float)
    fl = np.asarray(rm.load_floating_mask(grid), bool)
    ok = np.isfinite(vx) & np.isfinite(vy) & (np.hypot(vx, vy) > 0)
    s = a.smooth / a.res
    u, v = blur(vx, ok, s), blur(vy, ok, s)
    uy, ux = np.gradient(u, y, x)
    wy, wx = np.gradient(v, y, x)
    e = np.sqrt(ux ** 2 + wy ** 2 + ux * wy + 0.25 * (uy + wx) ** 2) / YR
    eta = 0.5 * rate_factor(a.temperature) ** (-1 / 3) * np.maximum(e, 1e-4 / YR) ** (-2 / 3)
    out = P.processed / f"{P.shelf.name}_eta_field_250m_glen_m{abs(a.temperature):g}_s{a.smooth / 1e3:g}km.npz"
    np.savez(out, x=x, y=y, eta_pas=eta, mask=fl.astype(np.uint8), rho_i=918.0, rho_w=1027.0, form=f"glen n=3, {a.temperature:g} C, velocities over {a.smooth:g} m",
             strain_rate=e * YR, source=source)
    q = "/".join(f"{p:.2g}" for p in np.percentile(eta[fl], (5, 25, 50, 75, 95)))
    print(f"{P.shelf.title}: A({a.temperature:g} C) {rate_factor(a.temperature):.2e}; viscosity 5/25/50/75/95 % {q} Pa s over {int(fl.sum())} floating cells; strain rate median "
          f"{np.median(e[fl]) * YR:.2e} /yr; {source}\nwrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
