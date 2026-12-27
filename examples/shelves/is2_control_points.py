"""ICESat-2 points of a shelf's strip alignment, once each, by month: laser heights of the slow grounded ice through the record.

``align_strips`` keeps, for every strip, the ATL06-SR points on grounded ice slower than its displacement limit within a year of its date
(``<asp_root>/icesat2_data/icesat2_filtered_<dem_id>.h5``). This is their union without repeats, split into satellite passes by time,
for a shelf where ICESat-2 over the whole grid cannot be fetched. It holds NO floating ice::

    $PY -m shelves.is2_control_points --shelf beardmore_shelf

Writes ``data/IS2_control/<YYYY-MM>.parquet`` (time, x, y, elevation above the WGS84 ellipsoid, pass_id), read by
``shelves.build_altimetry_stack --source is2ground``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time

import h5py
import numpy as np
import pandas as pd

from shelves import config
from shelves.build_altimetry_stack import crossings


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    a = ap.parse_args()
    P, t0 = config.paths(a.shelf, a.root), time.time()
    x0, y0, x1, y1 = np.array(P.shelf.aoi().bounds) + 5e3 * np.array([-1, -1, 1, 1])
    files = [f for d, _ in P.sources for f in sorted((d.parent / "icesat2_data").glob("icesat2_filtered_*.h5"))]
    keep, total = [], 0
    for i, f in enumerate(files, start=1):
        with h5py.File(f, "r") as h:
            x, y = h["easting"][()], h["northing"][()]
            k = np.flatnonzero((x >= x0) & (x < x1) & (y >= y0) & (y < y1))
            total += x.size
            if k.size:
                keep.append(np.column_stack([h["time_ns"][()][k].astype(np.int64), np.rint(x[k] * 100).astype(np.int64), np.rint(y[k] * 100).astype(np.int64),
                                             np.rint(h["h_mean"][()][k] * 1000).astype(np.int64)]))
        if len(keep) == 20 or i == len(files):                    # repeats out as we go
            u = np.concatenate(keep)
            keep = [u[np.unique(u[:, 0] * 64 + (u[:, 1] // 100) % 64, return_index=True)[1]]]
            print(f"  {i}/{len(files)} strips, {total / 1e6:.0f} M points read, {len(keep[0]) / 1e6:.2f} M different ({time.time() - t0:.0f} s)", flush=True)
    u = keep[0][np.argsort(keep[0][:, 0], kind="stable")]
    p = pd.DataFrame(dict(time=pd.to_datetime(u[:, 0]), x=u[:, 1] / 100.0, y=u[:, 2] / 100.0, elevation=u[:, 3] / 1000.0))
    p["pass_id"] = crossings(p.time.values)
    out = P.data / "IS2_control"
    out.mkdir(parents=True, exist_ok=True)
    for m, g in p.groupby(p.time.dt.to_period("M")):
        g.to_parquet(out / f"{m}.parquet", index=False)
    print(f"wrote {out}: {len(p)} points in {p.pass_id.nunique()} passes, {p.time.min():%Y-%m} to {p.time.max():%Y-%m} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
