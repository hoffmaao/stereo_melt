"""Thickness, velocity and calving front of a shelf for the DIFFICE_jax viscosity inversion (``pig/scripts/diffice_knots.py``), from BedMachine.

A first viscosity for a shelf whose own DEM stack is not ready: one knot, BedMachine v3 thickness (ice equivalent + firn air), the shelf's
velocity averaged over ``--years``, floating ice present in every Greene et al. (2022) coastline of those years, pieces of at least
``--min-km2``. Same file as ``pig/scripts/export_diffice_knots.py``, which takes the thickness of several knots from the stack instead::

    $PY -m shelves.export_viscosity_inputs --shelf thwaites --years 2015.1 2018.0

Writes ``processed/<shelf>_diffice_knots_bedmachine.npz``.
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
from stereo_melt.io.greene import greene_min_extent_on_grid

RHO_I, RHO_W, H_MIN = 918.0, 1027.0, 50.0


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--years", type=float, nargs=2, default=(2015.1, 2018.0))
    ap.add_argument("--min-km2", type=float, default=50.0)
    ap.add_argument("--res", type=int, default=250)
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    os.environ["PIG_VELOCITY"] = VELOCITY[P.shelf.velocity]
    os.environ.setdefault("PIG_END_TIME", config.END_TIME)
    import pig.run_melt as rm
    from pig.scripts.export_diffice_knots import dec_to_ts, front_points

    b = np.array(P.shelf.aoi().bounds) / a.res
    x = (np.arange(np.floor(b[0]), np.ceil(b[2])) + 0.5) * a.res
    y = (np.arange(np.ceil(b[3]), np.floor(b[1]), -1) - 0.5) * a.res
    grid = xr.DataArray(np.zeros((y.size, x.size), np.float32), dims=("y", "x"), coords=dict(y=y, x=x))
    bm = xr.open_dataset(config.recipe.BEDMACHINE_NC)[["mask", "thickness", "firn"]].sel(x=slice(x[0] - 2e3, x[-1] + 2e3), y=slice(y[0] + 2e3, y[-1] - 2e3)).load()
    code = bm["mask"].interp(x=grid.x, y=grid.y, method="nearest").values
    near = bm.where(bm["mask"] == 3).interp(x=grid.x, y=grid.y, method="nearest")
    H, d = near.thickness.values.astype(float), near.firn.values.astype(float)
    t0, t1 = (dec_to_ts(t) for t in a.years)
    greene = greene_min_extent_on_grid(grid, config.recipe.GREENE_ICEMASK_MAT, t0=str(t0.date()), t1=str(t1.date()))
    vx, vy, source = rm.load_velocity_on_grid(grid)
    vx, vy = (v.sel(time=slice(t0, t1)).mean("time").values if "time" in v.dims else v.values for v in (vx, vy))
    keep = (code == 3) & np.asarray(greene, bool) & (H > H_MIN) & np.isfinite(vx) & np.isfinite(vy)
    keep = ndimage.binary_fill_holes(ndimage.binary_closing(ndimage.binary_opening(keep, iterations=2), iterations=3)) & np.isfinite(vx) & np.isfinite(vy)
    lab, n = ndimage.label(keep)
    km2 = ndimage.sum(keep, lab, range(1, n + 1)) * (a.res / 1e3) ** 2
    keep = np.isin(lab, 1 + np.flatnonzero(km2 >= a.min_km2))
    fill = lambda q: q[tuple(ndimage.distance_transform_edt(~(np.isfinite(q) & keep), return_distances=False, return_indices=True))]  # noqa: E731
    H, d = fill(np.where(H > H_MIN, H, np.nan)), fill(d)
    Ht = H + d
    rho = RHO_I * (1 - d / Ht)                                           # column-mean density of the driving stress, smoothed for its gradient
    r = ndimage.gaussian_filter(rho * (1 - rho / RHO_W) / (RHO_I * (1 - RHO_I / RHO_W)), 2.0)
    ry, rx = np.gradient(r, y, x)
    xy_f, nn_f = front_points(keep, code.astype(int), x, y)
    fi, fj = np.rint((xy_f[:, 1] - y[0]) / (y[1] - y[0])).astype(int), np.rint((xy_f[:, 0] - x[0]) / (x[1] - x[0])).astype(int)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack([X[keep], Y[keep]])
    out = P.processed / f"{P.shelf.name}_diffice_knots_bedmachine.npz"
    np.savez(out, knots=np.array([np.mean(a.years)]), x=x, y=y, xy_u_0=pts, uv_0=np.column_stack([vx[keep], vy[keep]]), xy_h_0=pts, h_0=Ht[keep], hice_0=H[keep], firn_u_0=d[keep],
             rfac_u_0=r[keep], rfacx_u_0=rx[keep], rfacy_u_0=ry[keep], rfac_f_0=r[fi, fj], xy_f_0=xy_f, nn_f_0=nn_f, keep_0=keep, H_grid_0=np.where(keep, H, np.nan).astype(np.float32),
             window_0=f"{t0.date()}..{t1.date()}")
    q = lambda v: "/".join(f"{p:.0f}" for p in np.percentile(v[keep], (5, 50, 95)))  # noqa: E731
    print(f"{P.shelf.title}: {keep.sum() * (a.res / 1e3) ** 2:.0f} km2 in pieces of {np.round(np.sort(km2[km2 >= a.min_km2])[::-1]).astype(int).tolist()} km2, {len(xy_f)} front cells; thickness {q(H)} m, "
          f"speed {q(np.hypot(vx, vy))} m/yr (5/50/95 %), firn {q(d)} m; {source}\nwrote {out}", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.5), layout="constrained")
    e = (x[0] / 1e3, x[-1] / 1e3, y[-1] / 1e3, y[0] / 1e3)
    for q_, v, t in zip(ax, (np.where(keep, H, np.nan), np.where(keep, np.hypot(vx, vy), np.nan)), ("thickness (m)", "speed (m/yr)")):
        fig.colorbar(q_.imshow(v, extent=e, cmap="viridis", interpolation="nearest"), ax=q_, shrink=.7, label=t)
        q_.quiver(xy_f[::6, 0] / 1e3, xy_f[::6, 1] / 1e3, nn_f[::6, 0], nn_f[::6, 1], color="#c9432f", scale=30, width=.003)
        q_.set(xlabel="x (km)", ylabel="y (km)")
    fig.savefig(P.figures / f"{P.shelf.name}_viscosity_inputs.png", dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main())
