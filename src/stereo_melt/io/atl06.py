# Copyright (C) 2024-2026 by Andrew Hoffman
#
# This file is part of stereo_melt.

r"""ICESat-2 land-ice heights (ATL06) from NASA's archive, cropped to a region and kept as a local point store.

:mod:`stereo_melt.io.icesat2` asks SlideRule for ATL06-SR segments; that service wants a login of its own. This module takes
the standard product instead, over the Earthdata login in ``~/.netrc`` that the IceBridge caches use already: list the
granules that cross a region (:func:`list_granules`, NASA's public catalogue), download each once, keep the segments inside
the region (:func:`crop_granule`) and drop the file. The store keeps one Parquet file per granule and, for reading, the
same segments by month and 50 km tile (:func:`tile_month`). It serves both uses: control points for the strips and whole
passes as epochs (:func:`read_store`). Against ATL06-SR on four Pine Island passes (152,108 pairs): offset 0.000 m, typical
difference 0.03 m, 99.4-100 % of the SlideRule points have a good segment within 60 m (24 Dec 2026).

Heights are ``h_li``: WGS84 ellipsoid, 40 m segments every 20 m, no ocean tide or dynamic atmosphere taken out (as with
ATL06-SR); ``tide_ocean`` and ``dac`` of the product are kept as columns. ``quality`` is ``atl06_quality_summary`` (0 = good).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

CATALOGUE = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
EPOCH = np.datetime64("2018-01-01T00:00:00", "ns")                          # ATLAS standard data product epoch
BEAMS = ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r")
SEGMENTS = {"h": "h_li", "h_sigma": "h_li_sigma", "quality": "atl06_quality_summary", "n_fit_photons": "fit_statistics/n_fit_photons",
            "spread": "fit_statistics/h_robust_sprd", "slope": "fit_statistics/dh_fit_dx", "tide_ocean": "geophysical/tide_ocean",
            "dac": "geophysical/dac"}
COLUMNS = ["time", "x", "y", *SEGMENTS, "rgt", "cycle", "gt", "pass_id"]
TILE = 50_000.0                                                             # metres


def _transformer(src: str, dst: str):
    from pyproj import Transformer                                          # on use: pyproj needs envsetup's PROJ_DATA
    return Transformer.from_crs(src, dst, always_xy=True)


def list_granules(polygon_3031, t0: str, t1: str, *, version: str = "007", timeout: float = 120.0) -> pd.DataFrame:
    r"""Granules crossing the convex hull of ``polygon_3031`` between two ISO dates: ``granule, url, mb, start``."""
    import requests
    from shapely.geometry.polygon import orient
    from shapely.ops import transform
    hull = orient(polygon_3031.simplify(3000).convex_hull.segmentize(20e3))  # the catalogue wants counter-clockwise; judged on the map, which holds across 180 degrees too
    ring = [p[:2] for p in transform(_transformer("EPSG:3031", "EPSG:4326").transform, hull).exterior.coords]
    par = dict(short_name="ATL06", version=version, page_size=2000, temporal=f"{t0}T00:00:00Z,{t1}T23:59:59Z",
               polygon=",".join(f"{v:.4f}" for p in ring for v in p))
    rows, after = [], None
    while True:
        r = requests.get(CATALOGUE, params=par, timeout=timeout,
                         headers={"Accept": "application/vnd.nasa.cmr.umm_results+json"} | ({"CMR-Search-After": after} if after else {}))
        r.raise_for_status()
        items = r.json().get("items", [])
        for it in items:
            u = it["umm"]
            url = next((q["URL"] for q in u.get("RelatedUrls", []) if q.get("Type") == "GET DATA" and q["URL"].startswith("https")), None)
            info = u.get("DataGranule", {}).get("ArchiveAndDistributionInformation", [{}])[0]
            mb = info["SizeInBytes"] / 1e6 if "SizeInBytes" in info else info.get("Size", np.nan)      # MB, though the unit says "NA"
            rows.append((u["GranuleUR"], url, mb, u["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"][:19]))
        after = r.headers.get("CMR-Search-After")
        if not after or not items:
            return pd.DataFrame(rows, columns=["granule", "url", "mb", "start"]).dropna(subset="url")


def crop_granule(path, inside) -> pd.DataFrame:
    r"""Segments of a granule for which ``inside(x, y)`` (EPSG:3031 arrays -> bool) holds, as a table with :data:`COLUMNS`."""
    import h5py
    to_xy, parts = _transformer("EPSG:4326", "EPSG:3031"), []
    track = Path(path).name.split("_")[2]                                   # ttttccss: reference track, cycle, segment of the orbit
    with h5py.File(path, "r") as h:
        for g, beam in enumerate(BEAMS):
            if f"{beam}/land_ice_segments" not in h:
                continue
            d = h[f"{beam}/land_ice_segments"]
            x, y = to_xy.transform(d["longitude"][:], d["latitude"][:])
            k = np.flatnonzero(inside(x, y) & (d["h_li"][:] < 1e5))         # no height is 3.4e38
            if not k.size:
                continue
            i, j = k[0], k[-1] + 1
            t = pd.DataFrame({"time": EPOCH + (d["delta_time"][i:j][k - i] * 1e9).astype("timedelta64[ns]"), "x": x[k], "y": y[k]})
            for name, var in SEGMENTS.items():
                v = d[var][i:j][k - i]
                t[name] = np.where(np.abs(v) < 1e30, v, np.nan).astype(np.float64 if name == "h" else np.float32) if v.dtype.kind == "f" else v
            t["gt"] = np.uint8(10 * (g + 1))                                     # SlideRule's beam numbers: 10 = GT1L .. 60 = GT3R
            parts.append(t)
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    out["rgt"], out["cycle"] = np.uint16(track[:4]), np.uint8(track[4:6])
    out["pass_id"] = np.int64(track[:4]) * 1000 + np.int64(track[4:6])
    return out[COLUMNS]


def store_file(root, granule: str) -> Path:
    """``root/granules/<year-month>/<granule>.parquet``."""
    day = granule.split("_")[1]
    return Path(root) / "granules" / f"{day[:4]}-{day[4:6]}" / (granule.rsplit(".", 1)[0] + ".parquet")


def fetch_to_store(granule: str, url: str, root, inside, *, session=None, scratch=None, timeout: float = 120.0) -> int:
    r"""Download one granule, crop it into the store and delete it. Returns the number of segments kept (-1: already there)."""
    import requests
    f = store_file(root, granule)
    if f.exists():
        return -1
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(scratch or root) / f"{granule}.part"
    try:
        with (session or requests).get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(tmp, "wb") as o:
                for c in r.iter_content(1 << 20):
                    o.write(c)
        t = crop_granule(tmp.rename(tmp.with_name(granule)), inside)
    finally:
        for p in (tmp, tmp.with_name(granule)):
            p.unlink(missing_ok=True)
    part = f.with_suffix(".tmp")
    t.to_parquet(part, index=False, compression="zstd")
    os.replace(part, f)
    return len(t)


def tile_month(root, month: str) -> int:
    r"""The month's granules once more as ``root/tiles/<month>/<i>_<j>.parquet`` (:data:`TILE` metres, sorted by time).

    Does nothing when the tiles already hold every granule of the month; returns the number of segments written."""
    files = sorted((Path(root) / "granules" / month).glob("*.parquet"))
    out = Path(root) / "tiles" / month
    done = out / "granules.txt"
    names = "\n".join(f.stem for f in files)
    if not files or (done.exists() and done.read_text() == names):
        return 0
    out.mkdir(parents=True, exist_ok=True)
    t = pd.concat([u for u in map(pd.read_parquet, files) if len(u)] or [pd.DataFrame(columns=COLUMNS)], ignore_index=True)
    i, j = np.floor(t.x.to_numpy(float) / TILE).astype(int), np.floor(t.y.to_numpy(float) / TILE).astype(int)
    for (a, b), u in t.groupby([i, j]):
        f = out / f"{a}_{b}.parquet"
        u.sort_values("time").to_parquet(f.with_suffix(".tmp"), index=False, compression="zstd")
        os.replace(f.with_suffix(".tmp"), f)
    done.write_text(names)
    return len(t)


def read_store(root, bounds, t0, t1, *, good: bool = True, columns=None) -> pd.DataFrame:
    r"""Segments inside ``bounds`` (x0, y0, x1, y1) between two times, from the tiles; ``good`` keeps ``quality == 0`` only."""
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    cells = [(i, j) for i in range(int(bounds[0] // TILE), int(bounds[2] // TILE) + 1)
             for j in range(int(bounds[1] // TILE), int(bounds[3] // TILE) + 1)]
    where = [("x", ">=", bounds[0]), ("x", "<=", bounds[2]), ("y", ">=", bounds[1]), ("y", "<=", bounds[3])] + ([("quality", "==", 0)] if good else [])
    columns = list(columns or COLUMNS)
    parts = []
    for m in pd.period_range(t0, t1, freq="M"):
        for i, j in cells:
            f = Path(root) / "tiles" / str(m) / f"{i}_{j}.parquet"
            if f.exists():
                t = pd.read_parquet(f, columns=columns + [c for c in ("time",) if c not in columns], filters=where)
                t = t[(t.time >= t0) & (t.time <= t1)]
                if len(t):
                    parts.append(t[columns])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
