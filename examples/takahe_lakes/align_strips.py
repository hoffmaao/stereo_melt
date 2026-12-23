"""Align each strip to ICESat-2; leave out those it cannot control.

    python -m takahe_lakes.align_strips [--parallel 10]

Control: ATL06 within a year of the strip and where the ice moved less than
IS2_DISPLACEMENT_BUDGET_M in between, clear of every active lake, so that a
lake that rose or fell cannot pull a strip after it. A strip with fewer than
MIN_CONTROL points is left out.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from stereo_melt.coregister.asp import align_strip_with_asp
from takahe_lakes import config
from takahe_lakes.common import atl06, sample, strip_date


def speed_at(x, y):
    with rasterio.open(config.SPEED_TIF) as f:
        v = f.read(1).astype(float)
        v[(v < 0) | (v == f.nodata)] = np.nan
        col, row = ~f.transform * (np.asarray(x), np.asarray(y))
    return ndimage.map_coordinates(v, [row - 0.5, col - 0.5], order=1, cval=np.nan)


def control_for(path, pts):
    """The control points on a strip, and control minus strip (m) there."""
    apart = (pts.time - strip_date(path.name)).abs().dt.days
    p = pts[pts.off & (apart <= config.IS2_TIME_WINDOW_DAYS)
            & (pts.speed * apart / 365.25 <= config.IS2_DISPLACEMENT_BUDGET_M)]
    if p.empty:
        return p, np.array([])
    with rasterio.open(path) as f:
        d = p.h.to_numpy() - sample(f, p.x, p.y)
    on = np.isfinite(d)
    return p[on], d[on]


def align(job):
    path, csv = job
    out = config.ASP_IS2 / "asp_aligned" / (path.stem + "-trans_reference-DEM.tif")
    if out.exists():
        return path.stem, "cached"
    try:
        align_strip_with_asp(str(path), icesat2_csv=str(csv), verbose=False,
                             output_dir=str(config.ASP_IS2))
        return path.stem, "aligned"
    except Exception as e:
        return path.stem, "failed: %s" % str(e)[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    pts = atl06()
    pts["speed"] = speed_at(pts.x, pts.y)
    csvs = config.ASP_IS2 / "control"
    csvs.mkdir(parents=True, exist_ok=True)
    jobs, rows = [], []
    paths = sorted(config.STRIPS_DIR.glob("*.tif"))
    with ProcessPoolExecutor(a.parallel) as pool:
        found = list(pool.map(partial(control_for, pts=pts), paths))
    for path, (p, d) in zip(paths, found):
        off = float(np.median(d)) if len(d) else np.nan
        rows.append((path.stem, len(p), off))
        if len(p) < config.MIN_CONTROL:
            continue
        csv = csvs / (path.stem + ".csv")
        p.rename(columns={"x": "easting", "y": "northing", "h": "h_mean"})[
            ["easting", "northing", "h_mean"]].to_csv(csv, index=False)
        jobs.append((path, csv))
    table = pd.DataFrame(rows, columns=["dem_id", "n_control", "offset_m"])
    table.to_csv(config.ROOT / "control_table.csv", index=False)
    print(len(jobs), "strips with control,", len(rows) - len(jobs), "left out", flush=True)
    with ProcessPoolExecutor(a.parallel) as pool:
        for r in pool.map(align, jobs[:a.limit]):
            print("ALIGN", *r, flush=True)
    print("ALIGN_DONE")


if __name__ == "__main__":
    main()
