r"""ICESat-2 land-ice segments (SlideRule ATL06-SR) over a polygon, as a point table.

The control caches (:mod:`stereo_melt.coregister.reference`) fetch ATL06-SR
per strip and keep only slow grounded ice. This module fetches the same
product over an arbitrary polygon -- e.g. a floating ice shelf -- for use as
data rather than control. Parameters match the control caches (40 m segments
every 20 m, high-confidence photons) except the surface type, which is land
ice so that ice-shelf photons are classified. ATL03-derived heights are
ellipsoidal (WGS84) and carry no ocean-tide or dynamic-atmosphere
correction; ``geo_fields`` returns ATL03's own ``tide_ocean``/``dac`` per
segment so a caller can confirm that before applying its own models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _transformer(src: str, dst: str):
    # built on use, not at import: pyproj needs PROJ_DATA, which envsetup sets in the entry script
    from pyproj import Transformer
    return Transformer.from_crs(src, dst, always_xy=True)


def polygon_to_sliderule(poly_3031) -> list[dict]:
    r"""A shapely EPSG:3031 polygon as SlideRule's counter-clockwise lon/lat vertex list."""
    from shapely.geometry import polygon as _pg
    p = _pg.orient(poly_3031, sign=1.0)
    lon, lat = _transformer("EPSG:3031", "EPSG:4326").transform(*np.asarray(p.exterior.coords).T)
    return [{"lon": float(a), "lat": float(b)} for a, b in zip(lon, lat)]


def fetch_atl06sr(poly_3031, t0: str, t1: str, *, geo_fields=("tide_ocean", "dac"),
                  max_resources: int = 2000, verbose: bool = True) -> pd.DataFrame:
    r"""ATL06-SR segments inside ``poly_3031`` between ``t0`` and ``t1`` (``YYYY-MM-DD``).

    Granules are enumerated client-side through CMR and handed to ``atl06p``
    (the server-side enumeration caps at 300 granules -- the same workaround as
    the control caches). Returns ``time, x, y, h`` (EPSG:3031, ellipsoidal
    height) plus ``h_sigma, rgt, cycle, spot, gt, n_fit_photons`` and the
    requested ATL03 ``geo_fields``; an empty table when nothing is found.
    """
    from sliderule import earthdata, icesat2
    earthdata.set_max_resources(max_resources)
    poly = polygon_to_sliderule(poly_3031)
    granules = earthdata.cmr(short_name="ATL03", polygon=poly,
                             time_start=f"{t0}T00:00:00Z", time_end=f"{t1}T23:59:59Z")
    if verbose:
        print(f"  [is2] {t0}..{t1}: {len(granules)} ATL03 granules", flush=True)
    if not granules:
        return pd.DataFrame()
    parms = {"poly": poly, "srt": icesat2.SRT_LAND_ICE, "cnf": icesat2.CNF_SURFACE_HIGH,
             "ats": 7.0, "cnt": 10, "len": 40.0, "res": 20.0}
    if geo_fields:
        parms["atl03_geo_fields"] = list(geo_fields)
    res = icesat2.atl06p(parms, resources=granules)
    if res is None or len(res) == 0:
        return pd.DataFrame()
    res = res.to_crs(epsg="4326+4979")
    x, y = _transformer("EPSG:4326", "EPSG:3031").transform(res.geometry.x.to_numpy(), res.geometry.y.to_numpy())
    df = res.reset_index()
    tcol = "time" if "time" in df.columns else df.columns[0]
    keep = {"h_mean": "h", "h_sigma": "h_sigma", "rgt": "rgt", "cycle": "cycle", "spot": "spot", "gt": "gt",
            "n_fit_photons": "n_fit_photons"}
    out = pd.DataFrame({"time": pd.to_datetime(df[tcol]).dt.tz_localize(None) if hasattr(df[tcol].dtype, "tz")
                        else pd.to_datetime(df[tcol]), "x": x, "y": y})
    for src, dst in keep.items():
        if src in df.columns:
            out[dst] = df[src].to_numpy()
    for f in geo_fields or ():
        if f in df.columns:
            out[f] = df[f].to_numpy(float)
    out["pass_id"] = (out["rgt"].astype(np.int64) * 1000 + out["cycle"].astype(np.int64)).to_numpy()
    return out
