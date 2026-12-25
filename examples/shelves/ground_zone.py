"""The strip along grounded ice where the ground still carries part of the shelf: input of the melt solve's grounding-zone rule (24 Dec 2026).

Next to the grounding line the surface stands above flotation. On Pine Island's fast trunk, where a radar measured the thickness, by 13, 8 and 6 m (rms) in the first three half-thicknesses and by nothing beyond 1.5 to 2
thicknesses. Read as floating ice, that is up to 330 m of ice that does not exist: false melt in the first kilometre, false freezing in the next ones, and too much ice coming in. So near grounded ice the solve leaves the
LEVEL of the surface open and takes the ice coming in from the grounded side::

    $PY -m shelves.ground_zone --package /wd2/projects/graph_melt/data/<shelf>_full_<...>.npz --stack <corrected stack of surface heights> --picks <shelf>/data/opr_picks.parquet      # -> <package>_ground.npz
    GROUND=<package>_ground.npz ... shelves/graph_melt_run.py ...                                                                                                                 # the rule itself

The file, on the package's grid: ``grounded`` (BedMachine's grounded ice and rock, and cells of ``--grounded``), ``distance`` (m, to the nearest grounded ice; small islands count only next to a big piece), ``thickness`` (m of ice at T_REF, at or carried on from the last
grounded cell: BedMachine plus what the radar flights near the line say about it, kriged) with ``thickness_sd``, and ``rate`` (m of ice a year: on the ground the ice thins as its surface falls).
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from pig import config as recipe

FIRN_RADAR = 1.0 / 1.775                                       # a sounder reads H + d / n (graph_melt.problem.add_radar_thickness)
T_REF = 2015.0                                                 # nominal year of BedMachine v3
BED_SD, BED_LENGTH, RADAR_SD = 40.0, 2000.0, 15.0              # m, m, m: BedMachine against radar just above Pine Island's line scatters by 31-54 m; a flight's median over 500 m
ABOVE = 1500.0                                                 # m above the line within which flights and surface trends count
TOUCH = 750.0                                                  # m: a small patch this close to a big one belongs to its grounding zone
SMALL = 25.0                                                   # km2: a smaller patch of grounded ice is no source of ice (the ice on it came down the shelf), and its map is often out of date


def yearly_trend(z, t, least=5):
    """Theil-Sen slope of yearly medians, column by column (t, n) -> (n,), nan with fewer than ``least`` years."""
    years = np.unique(np.floor(t))
    med = np.array([np.nanmedian(z[np.floor(t) == y], 0) for y in years])
    i, j = np.triu_indices(years.size, 1)
    s = (med[j] - med[i]) / (years[j] - years[i])[:, None]
    return np.where(np.isfinite(med).sum(0) >= least, np.nanmedian(s, 0), np.nan)


def main() -> int:
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--stack", required=True, help="surface heights of every strip on the package's cells, grounded ice included")
    ap.add_argument("--picks", default=None)
    ap.add_argument("--grounded", default=None, help="tide_mask.py's file (x, y, grounded): cells that the tide shows to be grounded")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(a.package)
    x, y, firn, dom = z["x"], z["y"], z["firn"], z["domain"]
    pad = 40                                                   # cells around the package, so that grounded ice beyond its frame counts
    dx, dy = x[1] - x[0], y[1] - y[0]
    X = np.r_[x[0] + dx * np.arange(-pad, 0), x, x[-1] + dx * np.arange(1, pad + 1)]
    Y = np.r_[y[0] + dy * np.arange(-pad, 0), y, y[-1] + dy * np.arange(1, pad + 1)]
    bm = xr.open_dataset(recipe.BEDMACHINE_NC).sel(x=slice(X.min() - 2e3, X.max() + 2e3), y=slice(Y.max() + 2e3, Y.min() - 2e3))
    m, T = bm["mask"].sel(x=X, y=Y, method="nearest").values, bm["thickness"].interp(x=X, y=Y).values.astype(float)
    ground = np.isin(m, (1, 2, 4))
    index = lambda px, py: (np.round((py - Y[0]) / dy).astype(int), np.round((px - X[0]) / dx).astype(int))  # noqa: E731
    if a.grounded:
        g = np.load(a.grounded)
        i, j = index(g["x"], g["y"])
        jj, ii = np.meshgrid(j, i)
        ok = g["grounded"].astype(bool) & (ii >= 0) & (ii < Y.size) & (jj >= 0) & (jj < X.size)
        print(f"{(~ground[ii[ok], jj[ok]]).sum() * abs(dx * dy) / 1e6:.0f} km2 more grounded ice from {a.grounded}")
        ground[ii[ok], jj[ok]] = True
    lab, n = ndimage.label(ground, np.ones((3, 3)))
    size = np.bincount(lab.ravel()) * abs(dx * dy) / 1e6
    small = ground & (size[lab] < SMALL)
    near_big = ndimage.distance_transform_edt(~(ground & ~small)) * abs(dx) <= TOUCH      # small ones right at the big ones hold the surface up with them; one that stands alone in the stream does
    alone = small & ~np.isin(lab, np.unique(lab[small & near_big]))                       # not show in the heights, and an unknown level around it only bends the melt
    print(f"{n} pieces of grounded ice; smaller than {SMALL:g} km2: {np.unique(lab[small]).size} ({small.sum() * abs(dx * dy) / 1e6:.0f} km2), no source of ice, {np.unique(lab[alone]).size} of them left out altogether")
    every = ndimage.distance_transform_edt(~(ground & ~alone))
    ground &= ~small
    near = ndimage.distance_transform_edt(~ground, return_distances=False, return_indices=True)
    dist = np.maximum(every - 0.5, 0) * abs(dx)                # from the edge of the grounded cell, not from its middle
    shelf = np.pad(dom, pad)
    up = ndimage.distance_transform_edt(~shelf) * abs(dx)      # grounded cells: how far above the shelf
    band = ground & (up <= ABOVE)
    ii, jj = np.nonzero(band)
    at = np.c_[X[jj], Y[ii]]
    with xr.open_dataset(a.stack) as s:                        # the surface's fall on the grounded side
        v = s[list(s.data_vars)[0]].transpose("time", "y", "x")
        sx, sy = np.round((at[:, 0] - float(v.x[0])) / float(v.x[1] - v.x[0])).astype(int), np.round((at[:, 1] - float(v.y[0])) / float(v.y[1] - v.y[0])).astype(int)
        inside = (sx >= 0) & (sx < v.x.size) & (sy >= 0) & (sy < v.y.size)
        d = pd.DatetimeIndex(v.time.values)
        ty = np.asarray(d.year + (d.dayofyear - 1) / 365.25, float)
        h = np.full((v.time.size, at.shape[0]), np.nan, np.float32)
        lo, hi = (sy[inside].min(), sx[inside].min()), (sy[inside].max() + 1, sx[inside].max() + 1)
        for k in range(0, v.time.size, 200):
            h[k:k + 200, inside] = v[k:k + 200, lo[0]:hi[0], lo[1]:hi[1]].values[:, sy[inside] - lo[0], sx[inside] - lo[1]]
    r = yearly_trend(h, ty)
    ok = np.isfinite(r) & (np.abs(r) < 20)
    tree = cKDTree(at[ok])
    rate = np.array([np.median(r[ok][q]) if len(q) >= 5 else np.nan for q in tree.query_ball_point(at, 1500.0)])
    rate = np.where(np.isfinite(rate), rate, np.nanmedian(rate))
    print(f"surface trend on the {band.sum()} grounded cells within {ABOVE / 1e3:g} km of the shelf: quartiles {np.percentile(rate, [25, 50, 75]).round(2)} m/yr ({time.time() - t0:.0f} s)")
    fix, sd, n = np.zeros(at.shape[0]), np.full(at.shape[0], BED_SD), 0
    if a.picks and Path(a.picks).exists():
        p = pd.read_parquet(a.picks)
        i, j = index(p.x.to_numpy(), p.y.to_numpy())
        ok = (i >= 0) & (i < Y.size) & (j >= 0) & (j < X.size) & (p.thickness.to_numpy() > 50)
        ok[ok] = band[i[ok], j[ok]]
        i, j, p = i[ok], j[ok], p[ok]
        if len(p):
            q = ndimage.distance_transform_edt(~np.isfinite(np.pad(firn, pad, constant_values=np.nan)), return_distances=False, return_indices=True)
            fi = np.pad(firn, pad, constant_values=np.nan)[q[0], q[1]][i, j]
            day = pd.DatetimeIndex(p.time)
            tp = np.asarray(day.year + (day.dayofyear - 1) / 365.25, float)
            _, c = cKDTree(at).query(np.c_[X[j], Y[i]])
            w = pd.DataFrame(dict(v=p.thickness.to_numpy() - FIRN_RADAR * fi - T[i, j] - rate[c] * (tp - T_REF), x=p.x.to_numpy(), y=p.y.to_numpy(), t=tp))
            w = w.groupby([w.t.round(2), (w.x // 500).astype(int), (w.y // 500).astype(int)]).agg(v=("v", "median"), x=("x", "mean"), y=("y", "mean"), t=("t", "mean"), n=("v", "size"))
            w = w[w.n >= 3]
            print("radar minus BedMachine just above the line, by year (m of ice, medians of 500 m pieces): " + ", ".join(f"{int(a_)}: {b.median():+.0f} ({len(b)})" for a_, b in w.v.groupby(np.floor(w.t))))
            n = len(w)
        if n:
            P, v = w[["x", "y"]].to_numpy(), w.v.to_numpy()
            v = np.clip(v, -4 * BED_SD, 4 * BED_SD)
            C = lambda A, B: BED_SD ** 2 * np.exp(-0.5 * (cdist(A, B) / BED_LENGTH) ** 2)  # noqa: E731
            K = np.linalg.cholesky(C(P, P) + RADAR_SD ** 2 * np.eye(n))
            for k in range(0, at.shape[0], 4000):
                B = np.linalg.solve(K, C(P, at[k:k + 4000]))
                fix[k:k + 4000] = B.T @ np.linalg.solve(K, v)
                sd[k:k + 4000] = np.sqrt(np.maximum(BED_SD ** 2 - (B ** 2).sum(0), RADAR_SD ** 2 / 4))
            print(f"BedMachine moved by the radar at the line: median {np.median(fix):+.0f} m, 5-95 % {np.percentile(fix, 5):+.0f} to {np.percentile(fix, 95):+.0f}; sd left {np.median(sd):.0f} m (median)")
    thick, spread, fall = T.copy(), np.full(T.shape, BED_SD), np.full(T.shape, np.nanmedian(rate))
    thick[ii, jj] += fix
    spread[ii, jj], fall[ii, jj] = sd, rate
    c = slice(pad, -pad)
    out = {k: f[near[0], near[1]][c, c].astype(np.float32) for k, f in (("thickness", thick), ("thickness_sd", spread), ("rate", fall))}
    path = a.out or a.package.replace(".npz", "_ground.npz")
    np.savez_compressed(path, x=x, y=y, grounded=ground[c, c], distance=dist[c, c].astype(np.float32), t_ref=T_REF, radar_pieces=n, **out)
    g = dist[c, c]
    print(f"floating {dom.sum() * dx * dx / 1e6:.0f} km2, {(dom & (g < 1000)).sum() * dx * dx / 1e6:.0f} within 1 km of grounded ice, {(dom & (g < 1.5 * out['thickness'])).sum() * dx * dx / 1e6:.0f} within 1.5 thicknesses\n"
          f"wrote {path} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
