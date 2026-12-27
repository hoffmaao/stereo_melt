"""The Ross Ice Shelf in pieces for a melt map from ICESat-2 and CryoSat-2 alone (24 Dec 2026).

In a box near the front the melt from the altimeters alone is as close to the radar's as the melt from the DEMs, and in the middle of the shelf it scatters less (``scratch/gap_test.py``), so the
whole shelf can go without its 23,000 strips::

    $PY -m shelves.ross_sectors outlines                      # data/shapefiles/ross_sectors/ross_p00.shp ...: squares of 200 km + a margin, cut to the shelf and 10 km of grounded ice
    $PY -m shelves.ross_sectors stack --shelf ross_p07        # the piece's grid, with the REMA mosaic (32 m tiles) as its only epoch
    $PY -m shelves.ross_sectors join --form floating          # after scripts/altimetry_{piece,melt}.sh: processed/ross_melt_alt_imau_<form>.npz

The mosaic gives the melt solve its thickness and takes part in nothing else: its pixels are of 2009-2021, unknown which, so its rows are left out of the epoch graph and of the melt solve.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys

import numpy as np
import pandas as pd
import xarray as xr

from shelves import config
from shelves.registry import MAIN_DIR, get

SIDE, MARGIN = 200e3, 8e3
OUT = MAIN_DIR / "data" / "shapefiles" / "ross_sectors"


def outlines() -> None:
    import geopandas as gpd
    from shapely.geometry import box
    shelf = get("ross").outline()
    x0, y0, x1, y1 = shelf.bounds
    best = None
    for ox in np.linspace(0, SIDE, 9)[:-1]:                    # the origin that needs the fewest pieces
        for oy in np.linspace(0, SIDE, 9)[:-1]:
            b = [box(i, j, i + SIDE, j + SIDE) for j in np.arange(y0 - oy, y1, SIDE) for i in np.arange(x0 - ox, x1, SIDE)]
            b = [q for q in b if q.intersection(shelf).area > 25e6]
            if best is None or len(b) < len(best):
                best = b
    near = shelf.buffer(10e3)
    OUT.mkdir(exist_ok=True)
    for n, q in enumerate(best):
        g = q.buffer(MARGIN, join_style=2).intersection(near).envelope
        gpd.GeoDataFrame({"NAME": [f"ross_p{n:02d}"]}, geometry=[g], crs="EPSG:3031").to_file(OUT / f"ross_p{n:02d}.shp")
        print(f"ross_p{n:02d}: x {g.bounds[0] / 1e3:.0f}..{g.bounds[2] / 1e3:.0f}, y {g.bounds[1] / 1e3:.0f}..{g.bounds[3] / 1e3:.0f} km, {q.intersection(shelf).area / 1e6:.0f} km2 of the shelf")


def stack(P, tag: str, res: int) -> None:
    """One epoch: the mosaic's cell medians on the piece's grid, as an uncorrected strip of 15 Jan 2015."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    x0, y0, x1, y1 = (np.floor(P.shelf.aoi().bounds[0] / res) * res, np.floor(P.shelf.aoi().bounds[1] / res) * res, np.ceil(P.shelf.aoi().bounds[2] / res) * res, np.ceil(P.shelf.aoi().bounds[3] / res) * res)
    x, y = np.arange(x0 + res / 2, x1, res), np.arange(y1 - res / 2, y0, -res)
    z = np.full((y.size, x.size), np.nan, np.float32)
    for f in sorted((get("ross").root / "data" / "rema_mosaic").glob("*_dem.tif")):
        with rasterio.open(f) as s:
            b = s.bounds
            if b.right < x0 or b.left > x1 or b.top < y0 or b.bottom > y1:
                continue
            with WarpedVRT(s, crs="EPSG:3031", transform=rasterio.transform.from_origin(x0, y1, res, res), width=x.size, height=y.size, resampling=Resampling.average) as v:
                a = v.read(1, masked=True).filled(np.nan)
        z = np.where(np.isfinite(z), z, a)
    out = xr.DataArray(z[None], dims=("time", "y", "x"), coords=dict(time=[pd.Timestamp("2015-01-15 12:00").to_datetime64()], y=y, x=x, source_variant=("time", ["nocorr"]), dem_id=("time", ["REMA_mosaic_v2_32m"])))
    from stereo_melt.stack import save_stack
    save_stack(out.rio.write_crs("EPSG:3031"), P.stack(tag, res))
    for d, _ in P.sources:                                     # the graph asks these folders for the strips' alignments: there are none
        d.mkdir(parents=True, exist_ok=True)
    print(f"wrote {P.stack(tag, res)}: {y.size} x {x.size} cells of {res} m, heights on {np.isfinite(z).mean():.0%}")


def join(form: str, res: int) -> None:
    """The pieces' maps on one grid: the weight of a cell grows with its distance from the edge of its piece, over the margins the pieces share."""
    from scipy import ndimage
    names = [f.stem for f in sorted(OUT.glob("ross_p??.shp"))]
    maps = {n: q for n in names if (q := get(n).root / "processed" / f"{n}_melt_alt_imau_{form}.npz").exists()}
    if not maps:
        raise SystemExit("no piece is done")
    zs = {n: dict(np.load(q)) for n, q in maps.items()}
    x0, x1, y0, y1 = (f(z[k][i] for z in zs.values()) for f, k, i in ((min, "x", 0), (max, "x", -1), (min, "y", -1), (max, "y", 0)))
    x, y = np.arange(x0, x1 + 1, res), np.arange(y1, y0 - 1, -res)
    s, s2, w = (np.zeros((y.size, x.size)) for _ in range(3))
    for z in zs.values():
        i, j = int(round((y1 - z["y"][0]) / res)), int(round((z["x"][0] - x0) / res))
        ok = z["mask"].astype(bool) & np.isfinite(z["melt"])
        inner = np.zeros(ok.shape, bool)
        inner[1:-1, 1:-1] = True                               # the margins at a piece's own edge, not at the shelf's
        d = np.clip(ndimage.distance_transform_edt(inner) * res / (2 * MARGIN), 1e-3, 1) * ok
        m = np.where(ok, z["melt"], 0)
        for q, v in ((s, d * m), (s2, d * m * m), (w, d)):
            q[i:i + ok.shape[0], j:j + ok.shape[1]] += v
    ok = w > 0
    melt = np.where(ok, s / np.where(ok, w, 1), np.nan)
    apart = np.sqrt(np.maximum(np.where(ok, s2 / np.where(ok, w, 1), 0) - np.nan_to_num(melt) ** 2, 0))
    out = get("ross").root / "processed" / f"ross_melt_alt_imau_{form}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=x, y=y, mask=ok, melt=melt, spread=apart)
    print(f"{len(maps)} of {len(names)} pieces, missing {[n for n in names if n not in maps]}; {ok.sum() * res ** 2 / 1e6:.0f} km2, net {np.nansum(melt) * res ** 2 * 918 / 1e12:+.1f} Gt/yr (+ = freezing), "
          f"rms {np.sqrt(np.nanmean(melt ** 2)):.2f} m/yr; pieces differ by {np.sqrt(np.mean(apart[apart > 0] ** 2)) if (apart > 0).any() else 0:.3f} m/yr rms where they overlap\nwrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("outlines", "stack", "join"))
    ap.add_argument("--shelf")
    ap.add_argument("--root", default=None)
    ap.add_argument("--tag", default="alt")
    ap.add_argument("--res", type=int, default=500)
    ap.add_argument("--form", default="layer", choices=("layer", "floating"))
    a = ap.parse_args()
    {"outlines": outlines, "join": lambda: join(a.form, a.res), "stack": lambda: stack(config.paths(a.shelf, a.root), a.tag, a.res)}[a.stage]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
