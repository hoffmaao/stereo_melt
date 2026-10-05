r"""Open Polar Radar (OPR): radar-sounder frames and their along-track picks.

The OPR STAC catalog (one geoparquet per campaign, public on Source Cooperative,
the catalog behind ``xopr``) lists every processed frame with its track, time
and asset links; the CReSIS data server (``data.cresis.ku.edu``, public HTTPS,
no VPN) holds the per-frame ``csv_good`` picks: position, UTC time, aircraft
elevation, range to the surface and to the ice bottom, ice thickness and a
quality flag, quality-screened by CReSIS. This module finds the frames over an
area and reads their picks as points:

* ``time`` (UTC), ``x``, ``y`` (EPSG:3031)
* ``surface`` -- surface elevation above the WGS84 ellipsoid (aircraft elevation
  minus range to the surface)
* ``base`` -- elevation of the ice base, WGS84 (aircraft elevation minus range to
  the bottom)
* ``thickness`` -- CReSIS ice thickness (bottom minus surface range, ice
  permittivity, no firn correction: a firn column adds a few metres the
  conversion does not see)
* ``quality``, ``frame``, ``collection``, ``product`` (``csv_good`` or ``layer``)

Frames picked after the ``csv`` export have no ``csv_good`` file but do have their
picks in ``CSARP_layer`` (two-way travel time to the surface and the bottom, OPS
layer ids 1 and 2, with the aircraft trajectory); :func:`fetch_layers` /
:func:`read_layers` turn those into the same points, with CReSIS's own conversion
(``c = 2.9979e8`` m/s, ice permittivity 3.15) and ``gps_time`` taken to UTC.

Nothing here needs the CReSIS servers' VPN; the echograms themselves
(``CSARP_standard``) are on the same public server if a picking pass is needed.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

CATALOG_URL = ("https://data.source.coop/englacial/xopr/catalog/hemisphere={hemisphere}/provider={provider}/"
               "collection={collection}/stac.parquet")
CATALOG_LIST = ("https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop?list-type=2&"
                "prefix=englacial/xopr/catalog/hemisphere={hemisphere}/")
DATA_ROOT = "https://data.cresis.ku.edu/data/rds"
C_LIGHT = 2.997924580003452e8               # m/s, as in the CReSIS toolbox
ER_ICE = 3.15                               # CReSIS ice permittivity (the csv THICK conversion)
GPS_MINUS_UTC = ((pd.Timestamp("2009-01-01"), 15.0), (pd.Timestamp("2012-07-01"), 16.0),
                 (pd.Timestamp("2015-07-01"), 17.0), (pd.Timestamp("2017-01-01"), 18.0))
PICK_COLUMNS = ["time", "x", "y", "surface", "base", "thickness", "quality", "frame", "collection", "product"]


def frame_tag(date, segment, frame) -> str:
    r"""``Data_YYYYMMDD_SS_FFF``, the stem every CReSIS per-frame file starts with."""
    return f"Data_{pd.Timestamp(date):%Y%m%d}_{int(segment):02d}_{int(frame):03d}"


def gps_to_utc(gps_seconds) -> pd.DatetimeIndex:
    r"""CReSIS ``gps_time`` (GPS seconds since 1970-01-01) to UTC (leap seconds from 2009)."""
    t = pd.to_datetime(np.asarray(gps_seconds, float), unit="s")
    leap = np.zeros(len(t))
    for start, n in GPS_MINUS_UTC:
        leap[t >= start] = n
    return t - pd.to_timedelta(leap, unit="s")


def list_collections(hemisphere: str = "south", timeout: float = 60.0) -> pd.DataFrame:
    r"""Every campaign in the OPR catalog for a hemisphere: ``provider``, ``collection``, ``url``."""
    import requests
    r = requests.get(CATALOG_LIST.format(hemisphere=hemisphere), timeout=timeout)
    r.raise_for_status()
    keys = re.findall(r"<Key>([^<]+)</Key>", r.text)
    rows = []
    for k in keys:
        m = re.search(r"provider=([^/]+)/collection=([^/]+)/stac\.parquet$", k)
        if m:
            rows.append({"provider": m.group(1), "collection": m.group(2),
                         "url": CATALOG_URL.format(hemisphere=hemisphere, provider=m.group(1),
                                                   collection=m.group(2))})
    return pd.DataFrame(rows)


def fetch_catalogs(collections: pd.DataFrame, cache_dir, timeout: float = 120.0) -> list[Path]:
    r"""Download the catalogs listed in ``collections`` (from :func:`list_collections`); cached."""
    import requests
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for row in collections.itertuples():
        f = cache_dir / f"{row.provider}_{row.collection}.parquet"
        if not f.exists():
            r = requests.get(row.url, timeout=timeout)
            r.raise_for_status()
            f.write_bytes(r.content)
        out.append(f)
    return out


def frames_over(polygon, catalog_files, start=None, end=None):
    r"""Frames whose track crosses ``polygon`` (EPSG:3031), with ``km_inside`` of track inside it."""
    import geopandas as gpd
    import shapely
    parts = []
    for f in catalog_files:
        d = pd.read_parquet(f)
        g = gpd.GeoDataFrame(d.drop(columns=["geometry"]), geometry=shapely.from_wkb(d["geometry"].values),
                             crs="EPSG:4326").to_crs("EPSG:3031")
        g = g[g.intersects(polygon)].copy()
        if g.empty:
            continue
        g["date"] = pd.to_datetime(g["opr:date"].astype(str))
        g["km_inside"] = g.geometry.intersection(polygon).length / 1e3
        parts.append(g)
    if not parts:
        return None
    g = pd.concat(parts, ignore_index=True)
    if start is not None:
        g = g[g.date >= pd.Timestamp(start)]
    if end is not None:
        g = g[g.date < pd.Timestamp(end)]
    return g.sort_values(["date", "opr:segment", "opr:frame"]).reset_index(drop=True)


def _segment_listing(collection: str, seg: str, timeout: float) -> list[str]:
    import requests
    r = requests.get(f"{DATA_ROOT}/{collection}/csv_good/{seg}/", timeout=timeout)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return sorted(set(re.findall(r'href="(Data_[^"]+\.csv)"', r.text)))


def fetch_picks(frames, cache_dir, timeout: float = 120.0, verbose: bool = True) -> list[Path]:
    r"""Download each frame's ``csv_good`` picks (file names resolved from the segment listing); cached."""
    import requests
    cache_dir = Path(cache_dir)
    out, listings = [], {}
    for _, row in frames.iterrows():
        seg = f"{row['date'].strftime('%Y%m%d')}_{int(row['opr:segment']):02d}"
        key = (row["collection"], seg)
        if key not in listings:
            listings[key] = _segment_listing(row["collection"], seg, timeout)
        tag = frame_tag(row["date"], row["opr:segment"], row["opr:frame"]) + "_"
        names = [n for n in listings[key] if n.startswith(tag)]
        if not names:
            if verbose:
                print(f"  [opr] no csv_good for {row['collection']} {tag[:-1]} (no good picks)", flush=True)
            continue
        f = cache_dir / row["collection"] / names[0]
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(f"{DATA_ROOT}/{row['collection']}/csv_good/{seg}/{names[0]}", timeout=timeout)
            r.raise_for_status()
            f.write_bytes(r.content)
        out.append(f)
    if verbose:
        print(f"  [opr] {len(out)} of {len(frames)} frames have good picks", flush=True)
    return out


def read_picks(paths, polygon=None) -> pd.DataFrame:
    r"""Picks from ``csv_good`` files as points (see the module docstring); ``polygon`` (EPSG:3031) clips."""
    from pyproj import Transformer
    to3031 = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        if d.empty:
            continue
        day = pd.Timestamp(Path(p).name.split("_")[1])
        x, y = to3031.transform(d.LON.to_numpy(), d.LAT.to_numpy())
        frames.append(pd.DataFrame({
            "time": day + pd.to_timedelta(d.UTCTIMESOD.to_numpy(), unit="s"),
            "x": x, "y": y,
            "surface": d.ELEVATION.to_numpy() - d.SURFACE.to_numpy(),
            "base": d.ELEVATION.to_numpy() - d.BOTTOM.to_numpy(),
            "thickness": d.THICK.to_numpy(),
            "quality": d.QUALITY.to_numpy(),
            "frame": d.FRAME.astype(str).to_numpy(),
            "collection": Path(p).parent.name,
            "product": "csv_good",
        }))
    return _finish(frames, polygon)


def _finish(frames: list, polygon) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=PICK_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out = out[np.isfinite(out.thickness) & (out.thickness > 0)]
    if polygon is not None:
        import shapely
        inside = shapely.contains_xy(polygon, out.x.to_numpy(), out.y.to_numpy())
        out = out[inside]
    return out.reset_index(drop=True)


def fetch_layers(frames, cache_dir, timeout: float = 120.0, verbose: bool = True) -> list[Path]:
    r"""Download each frame's ``CSARP_layer`` file (surface + bottom picks); cached, missing ones skipped."""
    import requests
    cache_dir = Path(cache_dir)
    out = []
    for _, row in frames.iterrows():
        seg = f"{row['date'].strftime('%Y%m%d')}_{int(row['opr:segment']):02d}"
        name = frame_tag(row["date"], row["opr:segment"], row["opr:frame"]) + ".mat"
        f = cache_dir / row["collection"] / name
        if not f.exists():
            r = requests.get(f"{DATA_ROOT}/{row['collection']}/CSARP_layer/{seg}/{name}", timeout=timeout)
            if r.status_code == 404:
                if verbose:
                    print(f"  [opr] no CSARP_layer for {row['collection']} {name}", flush=True)
                continue
            r.raise_for_status()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(r.content)
        out.append(f)
    if verbose:
        print(f"  [opr] {len(out)} of {len(frames)} frames have a layer file", flush=True)
    return out


def read_layers(paths, polygon=None) -> pd.DataFrame:
    r"""Picks from ``CSARP_layer`` files as points (the :func:`read_picks` columns).

    Points where both the surface (OPS layer id 1) and the bottom (id 2) are picked,
    bottom below surface; ``quality`` is the bottom pick's. Thickness uses the csv
    conversion, ``(twtt_bottom - twtt_surface) c / (2 sqrt(3.15))``; ``surface`` is the
    aircraft elevation minus ``twtt_surface c / 2``.
    """
    import h5py
    from pyproj import Transformer
    to3031 = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    frames = []
    for p in paths:
        with h5py.File(p, "r") as h:                   # MATLAB v7.3; arrays read transposed: (points, layers)
            ids = h["id"][()].ravel().astype(int)
            if not {1, 2} <= set(ids):
                raise ValueError(f"{p}: layer ids {ids}, expected the surface (1) and bottom (2)")
            twtt, qual = h["twtt"][()], h["quality"][()]
            s, b = twtt[:, list(ids).index(1)], twtt[:, list(ids).index(2)]
            q = qual[:, list(ids).index(2)]
            elev, lat, lon = (h[k][()].ravel() for k in ("elev", "lat", "lon"))
            gps = h["gps_time"][()].ravel()
        ok = np.isfinite(s) & np.isfinite(b) & (b > s)
        if not ok.any():
            continue
        x, y = to3031.transform(lon[ok], lat[ok])
        surface = elev[ok] - s[ok] * C_LIGHT / 2.0
        thick = (b[ok] - s[ok]) * C_LIGHT / (2.0 * np.sqrt(ER_ICE))
        stem = Path(p).stem                                 # Data_YYYYMMDD_SS_FFF
        frames.append(pd.DataFrame({
            "time": gps_to_utc(gps[ok]), "x": x, "y": y,
            "surface": surface, "base": surface - thick, "thickness": thick,
            "quality": q[ok].astype(int), "frame": stem[5:].replace("_", ""),
            "collection": Path(p).parent.name, "product": "layer",
        }))
    return _finish(frames, polygon)
