"""MEaSUREs' velocity smoothed with a length that grows away from the margins.

Thickness times the divergence of the velocity goes straight into the melt, and south of 82.7 S the phase map of MEaSUREs rests on about ten image pairs. At the 29 sites on the
Ross Ice Shelf where radar measured the vertical strain (Price et al., 2025, J. Glaciol. 71, e27) a Gaussian of 2 km leaves 0.08 m/yr of false melt where there are 150 pairs and
0.37 where there are ten; a longer one halves the latter, but would smear the real gradients next to grounded ice. So the length follows the distance to the nearest edge of the
floating ice. The smoother is a thin-plate spline, ``min sum (u - u0)^2 + l(x)^4 |second derivatives of u|^2``: linear flow stays as it is up to the edge, and a length that changes
from place to place brings no divergence of its own; ``l = 0.85 sd`` gives the half-power wavelength of a Gaussian of width ``sd``. With 0.15 of
the distance, held between 3 and 12 km, the error at the 29 sites falls from 0.16 to 0.11 m/yr (typical) and from 0.29 to 0.23 (rms). A larger share does better at these sites (0.07 at
0.35) but not next to the glaciers: on the Beardmore sector the melt map's own variance, which any error of the stretching raises, is smallest at 2.5-3 km within 10 km of the edge and at
4-5 km beyond 20 km, and 0.35 of the distance raises it by half at 5-20 km (detail/feedback/ross/velocity_by_variance.py in stokes_ensemble).

``shelves.export_melt_inputs --velocity-smooth 3000 --velocity-grow 0.15 12000`` puts it into a new package; an existing one gets it by::

    $PY -m shelves.velocity --package IN.npz --out OUT.npz
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import xarray as xr
from scipy import ndimage

from shelves import config

MARGIN = 60e3                                                 # read this far around the grid, so its own edge is no edge of the fit


def spline(fields, ice, dx: float, sd):
    """Each field smoothed over the ``ice`` cells with the length ``sd`` (m, per cell); cells without data (NaN) are bridged."""
    n, k = int(ice.sum()), np.full(ice.shape, -1)
    k[ice] = np.arange(n)
    w = (0.85 * sd / dx) ** 4
    A = sp.csr_matrix((n, n))
    for steps, c, f in ((((0, -1), (0, 0), (0, 1)), (1, -2, 1), 1.0), (((-1, 0), (0, 0), (1, 0)), (1, -2, 1), 1.0), (((0, 0), (0, 1), (1, 0), (1, 1)), (1, -1, -1, 1), 2.0)):
        i, j = np.nonzero(ice)
        ii, jj = (np.array([v + s[a] for s in steps]) for a, v in ((0, i), (1, j)))
        inside = ((ii >= 0) & (ii < ice.shape[0]) & (jj >= 0) & (jj < ice.shape[1])).all(0)
        q = k[ii[:, inside], jj[:, inside]]
        ok = (q >= 0).all(0)
        q, m = q[:, ok], int(ok.sum())
        D = sp.csr_matrix((np.repeat(np.asarray(c, float), m), (np.tile(np.arange(m), len(c)), q.ravel())), (m, n))
        A = A + D.T @ sp.diags(f * w[i[inside][ok], j[inside][ok]]) @ D
    out = []
    seen = np.isfinite(fields[0]) & np.isfinite(fields[1]) & ice
    solve = spl.splu((A + sp.diags(np.where(seen[ice], 1.0, 1e-6))).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve
    for f in fields:
        a = np.full(ice.shape, np.nan)
        a[ice] = solve(np.where(seen[ice], np.nan_to_num(f[ice]), 0.0))
        out.append(a)
    return out


def smoothed(v, x, y, near: float, share: float, far: float):
    """``(vx, vy, sd)`` on the grid ``x``, ``y`` from a coarser map (``VX``, ``VY``; y descending), smoothed with ``sd = share * distance to the edge`` of the floating ice, held between ``near`` and ``far``."""
    with xr.open_dataset(config.recipe.BEDMACHINE_NC) as b:
        m = b.mask.sel(x=slice(v.x[0] - 1e3, v.x[-1] + 1e3), y=slice(v.y[0] + 1e3, v.y[-1] - 1e3)).load().interp(x=v.x, y=v.y, method="nearest").fillna(0).values
    dx, ice = float(v.x[1] - v.x[0]), np.isin(m, (1, 2, 3, 4))
    sd = np.clip(share * ndimage.distance_transform_edt(m == 3) * dx, near, far)
    u = spline([v.VX.values, v.VY.values], ice, dx, sd)
    j, i = np.meshgrid(np.interp(x, v.x.values, np.arange(v.x.size)), np.interp(-np.asarray(y), -v.y.values, np.arange(v.y.size)))
    near_cell = ndimage.distance_transform_edt(~ice, return_distances=False, return_indices=True)      # the ocean side of the front takes the nearest ice
    u = [ndimage.map_coordinates(f[tuple(near_cell)], (i, j), order=3, mode="nearest") for f in u]
    return u[0], u[1], ndimage.map_coordinates(sd, (i, j), order=1, mode="nearest")


def around(x, y) -> dict:
    return dict(x=slice(min(x) - MARGIN, max(x) + MARGIN), y=slice(max(y) + MARGIN, min(y) - MARGIN))


def measures(x, y, near: float = 3000.0, share: float = 0.15, far: float = 12000.0, step: int = 2):
    """``(vx, vy, sd)`` on the grid ``x``, ``y`` (EPSG:3031): the phase map averaged to ``step`` of its 450 m cells and ``smoothed``."""
    with xr.open_dataset(config.recipe.MEASURES_PHASE_NC) as v:
        v = v[["VX", "VY"]].sel(**around(x, y)).load()
    v = v.where((v.VX != 0) | (v.VY != 0)).coarsen(x=step, y=step, boundary="trim").mean()
    return smoothed(v, x, y, near, share, far)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--near", type=float, default=3000.0, help="shortest Gaussian width (m)")
    ap.add_argument("--share", type=float, default=0.15, help="of the distance to the edge")
    ap.add_argument("--far", type=float, default=12000.0, help="longest width (m)")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    with np.load(a.package, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    if d["vx"].shape[0] != 1:
        raise SystemExit("this package carries a velocity that changes in time")
    u, v, sd = measures(d["x"], d["y"], a.near, a.share, a.far)
    m, H = d["domain"].astype(bool), np.nanmedian(d["H_obs"][:: max(1, len(d["H_obs"]) // 60)], 0)
    div = [np.gradient(p, d["x"], axis=1) + np.gradient(q, d["y"], axis=0) for p, q in ((d["vx"][0], d["vy"][0]), (u, v))]
    e = ((div[1] - div[0]) * H)[m & np.isfinite(H)]
    print(f"length {sd[m].min() / 1e3:.1f}-{sd[m].max() / 1e3:.1f} km; speed changes by {np.sqrt(np.mean(np.hypot(u - d['vx'][0], v - d['vy'][0])[m] ** 2)):.1f} m/yr rms, thickness times divergence by {np.sqrt(np.mean(e ** 2)):.2f} rms, "
          f"{1.4826 * np.median(np.abs(e - np.median(e))):.2f} typical, {e.mean():+.3f} m/yr on average")
    d["vx"], d["vy"] = u[None].astype(np.float32), v[None].astype(np.float32)
    np.savez(a.out, **d, velocity_length=sd.astype(np.float32))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
