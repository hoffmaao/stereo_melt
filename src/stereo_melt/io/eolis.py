r"""CryoTEMPO-EOLIS: CryoSat-2 SARIn swath elevation points.

The ESA CryoTEMPO-EOLIS point product (Gourmelen et al. 2018, ice shelves:
Gourmelen et al. 2017; Davison et al. 2023) ships monthly 100 x 100 km tiles,
``TEMPO_SWATH_POINT/<YYYY>/<MM>/<ZONE>/CS_OFFL_THEM_POINT_<ZONE>_<YYYY>_<MM>_<X>_<Y>__V<ver>.nc``
with ``<X>, <Y>`` the tile origin in the zone's projection (EPSG:3031 for the
Antarctic zones; ``ANTICESHF`` = the ice shelves, BedMachine v3 floating mask,
added 2024-07). Each point carries ``time`` (s since 1970 UTC), ``x``, ``y``,
``elevation`` (m above the WGS84 ELLIPSOID), ``elevation_uncertainty``,
``is_swath`` (1 swath, 0 POCA), ``input_file_id`` (the CryoSat L1b pass) and
``elevation_difference_to_reference_dem`` (REMA v2 mosaic).

Geophysical corrections are not documented in the product handbook; whether
ocean tides and the inverse-barometer response are already removed over
floating ice is a caller-side decision (``stereo_melt.altimetry_stack``) and must
be established before the points are used on a shelf.
"""
from __future__ import annotations

import re
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

ROOT = "TEMPO_SWATH_POINT"
_TILE_RE = re.compile(r"_(?P<x>[+-][0-9_]+?)_+(?P<y>[+-][0-9_]+?)_+V(?P<ver>\d+)\.nc$")
COLUMNS = ("time", "x", "y", "elevation", "elevation_uncertainty", "is_swath", "input_file_id",
           "elevation_difference_to_reference_dem")


def parse_tile(name: str) -> tuple[int, int, str] | None:
    r"""Tile origin ``(x0, y0)`` (m) and version from a point-tile filename, or ``None``."""
    m = _TILE_RE.search(name)
    if m is None:
        return None
    return int(m.group("x").replace("_", "")), int(m.group("y").replace("_", "")), m.group("ver")


def tiles_for_bbox(names, x_min, x_max, y_min, y_max, tile_size: float = 100_000.0) -> list[str]:
    r"""The ``.nc`` tiles among ``names`` whose ``tile_size`` square overlaps the bbox."""
    keep = []
    for n in names:
        if not n.endswith(".nc"):
            continue
        p = parse_tile(n)
        if p is None:
            continue
        x0, y0, _ = p
        if x0 < x_max and x0 + tile_size > x_min and y0 < y_max and y0 + tile_size > y_min:
            keep.append(n)
    return keep


def fetch_month(client, year: int, month: int, bbox, cache_dir: Path, zone: str = "ANTICESHF") -> list[Path]:
    r"""Download the month's tiles overlapping ``bbox = (x_min, x_max, y_min, y_max)`` into ``cache_dir``.

    ``client`` is an :class:`~stereo_melt.io.esa_cs2_ftp.EsaCryoSatFtpClient`.
    Cached files are reused. Returns the local paths (empty for a month the
    server does not have).
    """
    remote = f"{ROOT}/{year:04d}/{month:02d}/{zone}"
    names = tiles_for_bbox(client.list_names(remote), *bbox)
    out = []
    for n in names:
        local = Path(cache_dir) / f"{year:04d}" / f"{month:02d}" / n
        client.download(f"{remote}/{n}", local)
        out.append(local)
    return out


def read_points(paths, bbox=None, max_uncertainty: float | None = None,
                swath_only: bool = False) -> pd.DataFrame:
    r"""Concatenate point tiles into one table (float64 coordinates, float32 values).

    ``bbox`` clips to ``(x_min, x_max, y_min, y_max)``; ``max_uncertainty``
    drops points whose stated uncertainty exceeds it; ``swath_only`` drops the
    POCA points the product merges in. ``time`` comes back as ``datetime64[ns]``
    and ``pass_id`` is the CryoSat L1b pass the point came from.
    """
    frames = []
    for p in paths:
        with netCDF4.Dataset(p) as nc:
            nc.set_auto_mask(False)
            cols = {}
            for k in COLUMNS:
                v = nc.variables[k]
                a = np.asarray(v[:])
                fill = getattr(v, "_FillValue", None)
                if fill is not None and np.issubdtype(a.dtype, np.floating):
                    a = np.where(a == fill, np.nan, a)
                cols[k] = a
        df = pd.DataFrame(cols)
        if bbox is not None:
            x0, x1, y0, y1 = bbox
            df = df[(df.x >= x0) & (df.x < x1) & (df.y >= y0) & (df.y < y1)]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=list(COLUMNS) + ["pass_id"])
    df = pd.concat(frames, ignore_index=True)
    df = df[np.isfinite(df.elevation)]
    if max_uncertainty is not None:
        df = df[np.isfinite(df.elevation_uncertainty) & (df.elevation_uncertainty <= max_uncertainty)]
    if swath_only:
        df = df[df.is_swath == 1]
    df = df.drop_duplicates(subset=["time", "x", "y"])          # tiles abut; guard against edge repeats
    df["time"] = pd.to_datetime(df.time.values, unit="s")
    df["pass_id"] = df.input_file_id.astype(np.int64)
    for k in ("elevation", "elevation_uncertainty", "elevation_difference_to_reference_dem"):
        df[k] = df[k].astype(np.float32)
    return df.reset_index(drop=True)
