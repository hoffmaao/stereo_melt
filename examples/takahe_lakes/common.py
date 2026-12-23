"""Lake masks, ATL06 control and dates shared by the stages."""
import re

import numpy as np
import pandas as pd
from scipy import ndimage

from takahe_lakes import config


def strip_date(name):
    return pd.Timestamp(re.search(r"_(\d{8})_", str(name)).group(1))


def nearest(mask, mx, my, x, y):
    """The values of mask (my, mx) nearest to points x, y; False outside."""
    dx, dy = mx[1] - mx[0], my[1] - my[0]
    i = np.rint((np.asarray(x) - mx[0]) / dx).astype(int)
    j = np.rint((np.asarray(y) - my[0]) / dy).astype(int)
    ok = (i >= 0) & (i < len(mx)) & (j >= 0) & (j < len(my))
    out = np.zeros(ok.shape, bool)
    out[ok] = mask[j[ok], i[ok]]
    return out


def lake_masks():
    """The outline grid's x, y (m), lake 11, and every lake with a buffer."""
    f = np.load(config.LAKES_NPZ)
    x, y = f["x"].astype(float), f["y"].astype(float)
    every = f["lakes"].astype(bool).any(axis=0)
    far = ndimage.distance_transform_edt(~every) * abs(x[1] - x[0])
    return x, y, f["mask"].astype(bool), far <= config.LAKE_BUFFER_M


def atl06():
    """ATL06 points: x, y, h (m, WGS84), time, off (clear of every lake)."""
    f = np.load(config.IS2_NPZ)
    r = f["r"]
    ok = np.isfinite(r) & (np.abs(r - np.nanmedian(r)) < 20)
    x, y = f["x"][ok].astype(float), f["y"][ok].astype(float)
    mx, my, _, near = lake_masks()
    return pd.DataFrame({
        "x": x, "y": y, "h": f["h"][ok].astype(float),
        "time": pd.to_datetime(f["date"][ok].astype(str)),
        "off": ~nearest(near, mx, my, x, y)})


def sample(src, x, y):
    """Bilinear DEM heights (m) at x, y from an open raster; NaN if none."""
    z = src.read(1).astype("float32")
    z[z == src.nodata] = np.nan
    col, row = ~src.transform * (np.asarray(x), np.asarray(y))
    return ndimage.map_coordinates(z, [row - 0.5, col - 0.5], order=1,
                                   cval=np.nan)
