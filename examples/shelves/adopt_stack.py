"""Raw stack of a shelf from an existing study's finer raw stack: block means, epochs dated at acquisition.

For a shelf whose strips were aligned and stacked by an earlier driver (``registry`` entry with ``strip_roots``), instead of warping
every 2 m strip again. The grid must be a whole multiple of the finer one; a cell needs half of its fine cells::

    $PY -m shelves.adopt_stack --shelf beardmore_shelf --tag rec --stack beardmore_shelf/processed/beardmore_shelf_stack_fullrecscr_2009-01-01_2024-01-10.nc

Writes ``processed/<shelf>_stack_<res>m_<tag>_<window>.nc`` as :mod:`shelves.build_stack` does (coords ``dem_id``, ``source_variant``).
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

from shelves import config
from stereo_melt.io.strip import acquisition_times
from stereo_melt.stack import load_stack, save_stack


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--stack", type=Path, required=True, help="the finer raw stack (ellipsoid heights, no tide or geoid correction)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--res", type=int, default=250)
    a = ap.parse_args()
    P, t0 = config.paths(a.shelf, a.root), time.time()
    fine = load_stack(a.stack)
    step = float(fine.x[1] - fine.x[0])
    k = round(a.res / step)
    if k < 1 or abs(k * step - a.res) > 1e-6:
        raise SystemExit(f"{a.res} m is not a multiple of the {step:g} m stack")
    if fine.attrs.get("corrections"):
        raise SystemExit(f"{a.stack.name} is already corrected: {fine.attrs['corrections']}")
    ny, nx = fine.sizes["y"] // k * k, fine.sizes["x"] // k * k
    out = np.full((fine.sizes["time"], ny // k, nx // k), np.nan, np.float32)
    for i in range(0, fine.sizes["time"], 50):
        b = fine.isel(time=slice(i, i + 50), y=slice(0, ny), x=slice(0, nx)).values
        ok = np.isfinite(b)
        b = np.where(ok, b, 0.0)
        parts = [(slice(None), slice(r, None, k), slice(c, None, k)) for r in range(k) for c in range(k)]
        m, total = sum(ok[p].astype(np.int16) for p in parts), sum(b[p] for p in parts)
        out[i:i + 50] = np.where(m * 2 >= k * k, total / np.maximum(m, 1), np.nan)
    ids = fine.dem_id.values.astype(str)
    s = xr.DataArray(out, dims=("time", "y", "x"), coords=dict(time=pd.to_datetime(acquisition_times(ids, P.strips_dir)),
                     y=fine.y.values[:ny].reshape(-1, k).mean(1), x=fine.x.values[:nx].reshape(-1, k).mean(1),
                     dem_id=("time", ids), source_variant=("time", fine.source_variant.values.astype(str))))
    n = np.isfinite(out).sum((1, 2))
    s = s.isel(time=n > 0).sortby("time")
    s.rio.write_crs(fine.rio.crs or 3031, inplace=True)
    s.attrs["from_stack"] = str(a.stack.resolve())
    f = P.stack(a.tag, a.res)
    save_stack(s, f)
    m = np.isfinite(s.values).sum(0)
    print(f"wrote {f}: {dict(s.sizes)}, {pd.Series(s.source_variant.values).value_counts().to_dict()}, median {np.median(m[m > 0]):.0f} strips per covered "
          f"cell, {int((n == 0).sum())} strips without a cell left ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
