# Copyright (C) 2024-2026 by Andrew Hoffman <andrewohoffman@gmail.com>
#
# This file is part of stereo_melt.
#
# stereo_melt is free software: you can redistribute it and/or modify it
# under the terms of the MIT License. See the LICENSE file in the project
# root for full terms.

r"""DEM-strip helpers: acquisition times, loading, spatial subsetting, outlier/smooth filtering."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rioxarray as rioxr
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon, box

_ACQ_TIME = re.compile(r"avgAcqTime([12])\s*=\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_DEM_SUFFIXES = ("-trans_reference-DEM.tif", ".tif")


def strip_dem_id(path) -> str:
    r"""The SETSM strip id of a strip or of its ASP-aligned DEM (file name without the suffix)."""
    name = Path(path).name
    for suffix in _DEM_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def strip_image_times(dem_id: str, strips_dir) -> tuple[pd.Timestamp, pd.Timestamp]:
    r"""UTC mean acquisition time of each image of a REMA strip's stereo pair, from its PGC metadata
    file ``<dem_id>_mdf.txt`` (``avgAcqTime1``, ``avgAcqTime2``), earlier first."""
    mdf = Path(strips_dir) / f"{dem_id}_mdf.txt"
    found = dict(_ACQ_TIME.findall(mdf.read_text()))        # FileNotFoundError when the file is absent
    if not found:
        raise ValueError(f"{mdf} has no avgAcqTime1/avgAcqTime2 entry")
    t = sorted(pd.Timestamp(v) for v in found.values())
    return t[0], t[-1]


def strip_acquisition_time(dem_id: str, strips_dir) -> pd.Timestamp:
    r"""UTC acquisition time of a REMA strip: the midpoint of its two image times
    (:func:`strip_image_times`; seconds apart for an in-track pair, up to days for a cross-date pair).
    Strip file names carry only the date, so this is the only source of the time of day, which the
    tide and inverse-barometer corrections need.
    """
    t1, t2 = strip_image_times(dem_id, strips_dir)
    return t1 + (t2 - t1) / 2


def acquisition_times(dem_ids, strips_dir, *, verbose: bool = True) -> list:
    r"""Acquisition times (:func:`strip_acquisition_time`) of many strips.

    Raises ``FileNotFoundError`` naming every strip without a metadata file: a strip dated by its
    file name alone would be stamped 00:00 UTC and tide-corrected at the wrong time, so the build
    stops instead (fetch the missing ``_mdf.txt`` from PGC and rerun).
    """
    dem_ids = [str(d) for d in dem_ids]
    times, missing = [], []
    for d in dem_ids:
        try:
            times.append(strip_acquisition_time(d, strips_dir))
        except FileNotFoundError:
            missing.append(d)
    if missing:
        raise FileNotFoundError(f"{len(missing)} strip(s) without a metadata file in {strips_dir}: "
                                + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
    if verbose and times:
        hours = np.array([(t - t.normalize()).total_seconds() / 3600 for t in times])
        print(f"  acquisition times of {len(times)} strips from their metadata files: "
              f"UTC hour median {np.median(hours):.1f} (range {hours.min():.1f}-{hours.max():.1f})", flush=True)
    return times


def strip_footprint(file_path) -> Polygon:
    r"""Bounding polygon of a DEM strip, from its header: the extent of the pixel centres, as
    :func:`load_strip` returns it, without reading the raster (a 2 m strip holds up to 3 Gpx)."""
    with rasterio.open(file_path) as src:
        b, (rx, ry) = src.bounds, src.res
    return box(b.left + rx / 2, b.bottom + ry / 2, b.right - rx / 2, b.top - ry / 2)


def load_strip(file_path, center_time):
    r"""Load a downloaded DEM strip and return its data and bounding polygon.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the DEM strip GeoTIFF.
    center_time : datetime-like
        Fallback acquisition time used when the file has no
        ``acquisition_date`` attribute.

    Returns
    -------
    tuple
        ``(dem_data, boundary_polygon)`` where ``dem_data`` is a dict
        with ``x``, ``y``, ``z``, and ``strip_date`` entries and
        ``boundary_polygon`` is a :class:`shapely.geometry.Polygon`
        covering the strip extent.
    """
    dem = rioxr.open_rasterio(file_path, masked=True)
    dem_data = {
        "x": dem.x.values,
        "y": dem.y.values,
        "z": dem.values[0],  # Assuming single-band DEM
        "strip_date": np.datetime64(dem.attrs.get("acquisition_date", center_time)),
    }

    # Generate boundary polygon
    min_x, max_x = dem_data["x"].min(), dem_data["x"].max()
    min_y, max_y = dem_data["y"].min(), dem_data["y"].max()
    boundary_polygon = Polygon(
        [
            (min_x, min_y),
            (min_x, max_y),
            (max_x, max_y),
            (max_x, min_y),
            (min_x, min_y),  # Close the polygon
        ]
    )

    print(f"Strip date: {dem_data['strip_date']}")
    return dem_data, boundary_polygon


def subset_strip(strip, x_min, x_max, y_min, y_max):
    r"""Return a DEM strip cropped to the given ``(x, y)`` bounds.

    The nodata sentinel ``-9999`` in the subset is replaced with NaN.
    """
    mask_x = (strip["x"] >= x_min) & (strip["x"] <= x_max)
    mask_y = (strip["y"] >= y_min) & (strip["y"] <= y_max)

    strip["x"] = strip["x"][mask_x]
    strip["y"] = strip["y"][mask_y]
    strip["z"] = strip["z"][np.ix_(mask_y, mask_x)]

    strip["z"][strip["z"] == -9999] = np.nan  # Set nodata values to NaN

    return strip


def filter_strip(strip, corrections, smooth_kern=5000, std_res=1000, std_kern=5000):
    r"""Filter a DEM strip against a correction mosaic to drop outliers.

    Points that deviate from the correction mosaic by more than the local
    residual spread, lie below ``-40`` m, or exceed the smoothed standard
    deviation envelope are set to NaN.

    Parameters
    ----------
    strip : dict
        DEM strip dict as returned by :func:`load_strip`. A copy of the
        original ``z`` is stored under ``z_orig``.
    corrections : object
        Correction mosaic with ``x``, ``y``, ``z`` attributes covering the
        strip footprint.
    smooth_kern, std_kern, std_res : float
        Gaussian kernel widths (meters) for the smoothing and
        standard-deviation filters.

    Returns
    -------
    dict
        The input ``strip`` updated in place with filtered ``z``.
    """
    strip_res = np.abs(strip["x"][1] - strip["x"][0])

    # Original data copy
    strip["z_orig"] = strip["z"].copy()

    X_grid, Y_grid = np.meshgrid(corrections.x, corrections.y)
    X_strip, Y_strip = np.meshgrid(strip["x"], strip["y"])

    # Mosaic interpolation
    z_mos = griddata(
        (X_grid.ravel(), Y_grid.ravel()),
        corrections.z.ravel(),
        (X_strip, Y_strip),
        method="linear",
    )

    if np.nanmean(z_mos) > 0:  # Apply filter if strip is not mostly ocean
        max_z_mos = np.nanmax(z_mos)
        min_z_mos = np.nanmin(z_mos)
        z_resid = np.abs(strip["z_orig"] - z_mos)
        z_resid_mean = np.nanmean(z_resid)

        strip["z"][strip["z"] > (max_z_mos + z_resid_mean)] = np.nan
        strip["z"][strip["z"] < (min_z_mos - z_resid_mean)] = np.nan

    # Remove points below sea level threshold
    strip["z"][strip["z"] < -40] = np.nan

    # Smooth and standard deviation filtering
    z_smooth = gaussian_filter(strip["z"], smooth_kern / strip_res)
    z_smooth_resid = np.abs(strip["z"] - z_smooth)

    z_std = gaussian_filter(strip["z_orig"], std_kern / std_res)
    z_std[z_std < 0] = 0
    z_std_interp = griddata(
        (X_strip.ravel(), Y_strip.ravel()), z_std.ravel(), (X_strip, Y_strip), method="linear"
    )

    if np.nanmean(strip["z"]) > 0 and np.nanmean(z_std_interp) > 5:
        strip["z"][z_smooth_resid > np.nanmax(z_std_interp)] = np.nan

    return strip
