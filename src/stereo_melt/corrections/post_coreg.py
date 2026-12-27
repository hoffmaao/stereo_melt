# Copyright (C) 2024-2026 by Andrew Hoffman <andrewohoffman@gmail.com>
#
# This file is part of stereo_melt.
#
# stereo_melt is free software: you can redistribute it and/or modify it
# under the terms of the MIT License. See the LICENSE file in the project
# root for full terms.

r"""Post-coregistration tide + IBE correction on the 25 m analysis stack.

Per-epoch tide (spatially varying, CATS2008) plus IBE (scalar from the
ARCO point cube), times a 3 km feathered floating-ice mask, subtracted
from each epoch. First step of ``tide -> IBE -> MDT -> geoid -> tilt fit``.

ASP ``pc_align`` is anchored on grounded IS2 + rock GCPs, which are
tide-free by construction, so no pre-ASP tide / IBE correction is
required.

Tide is sampled on a ~2 km coarse grid and bilinear-resampled to the
25 m stack: CATS2008 has ~4 km native resolution, so 25 m direct
evaluation oversamples by 2-3 orders of magnitude with no information
gain. IBE varies on synoptic scales (100s of km) and is treated as a
single scalar per epoch from the ARCO point-mode cube; spatial
variation across a single basin is at the millimeter level.

Floating-ice mask: BedMachine v3 ``mask == 3``, nearest-resampled to
the stack grid, then tapered with a 3 km ``scipy.ndimage.uniform_filter``
so the grounding-zone transition is smooth instead of stepping by the
full correction magnitude (~0.4 m IBE + meters of tide). Without the
feather, the GL would inject a sawtooth into ``Dh/Dt`` exactly where
melt rates are most sensitive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
import xarray as xr
from rasterio.transform import from_bounds
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.ndimage import uniform_filter

from .ibe import (
    _METERS_PER_HPA,
    _REFERENCE_PRESSURE_HPA,
    _load_pressure_interpolator,
    _to_seconds_since_epoch,
)
from .tides import apply_tidal_correction, apply_tidal_correction_drift

__all__ = ["apply_tide_ibe_to_stack"]


def apply_tide_ibe_to_stack(
    stack: xr.DataArray,
    *,
    climate_cache_path,
    bedmachine_path,
    tide_model: str = "CATS2008",
    tide_model_dir=None,
    tide_grid_step_m: float = 2000.0,
    fwidth_m: float = 3000.0,
) -> xr.DataArray:
    r"""Subtract per-epoch tide + IBE from each epoch of a stacked DEM.

    Parameters
    ----------
    stack : xarray.DataArray, dims ``(time, y, x)``
        Coregistered DEM stack on a common grid (EPSG:3031). Must
        carry ``time``, ``y``, ``x`` coords.
    climate_cache_path : str or pathlib.Path
        ARCO point-mode pressure cube produced by
        :func:`stereo_melt.pipeline.populate_climate_cache`.
    bedmachine_path : str or pathlib.Path
        BedMachine v3 NetCDF (used for the floating-ice mask).
    tide_model, tide_model_dir : str / pathlib.Path
        See :func:`stereo_melt.corrections.tides.apply_tidal_correction`.
        Default ``"CATS2008"`` for Antarctic shelves.
    tide_grid_step_m : float
        Spacing (m) of the coarse grid on which CATS2008 is evaluated
        before bilinear-resampling to the stack 25 m. Default
        ``2000`` (oversamples CATS native ~4 km by 2x).
    fwidth_m : float
        Spatial width (m) of the ``uniform_filter`` used to feather
        the floating-ice mask across the grounding zone. Default
        ``3000`` (PIG value, Shean et al. 2019).

    Returns
    -------
    xarray.DataArray
        Corrected stack with the same shape, dims, and coords as the
        input. The original ``attrs`` are preserved and a
        ``corrections`` entry is appended noting tide + IBE.
    """
    if "time" not in stack.dims:
        raise ValueError("stack must have a 'time' dimension")
    for dim in ("y", "x"):
        if dim not in stack.dims:
            raise ValueError(f"stack must have a '{dim}' dimension")

    x_axis = stack["x"].values.astype(np.float64)
    y_axis = stack["y"].values.astype(np.float64)
    times = stack["time"].values

    # Floating mask, feathered. Static in time -- compute once.
    mask = _build_feathered_floating_mask(
        x_axis, y_axis, bedmachine_path, fwidth_m,
    )
    n_floating = int((mask > 0).sum())
    print(
        f"🌊 post-coreg tide+IBE: floating-mask coverage "
        f"{n_floating}/{mask.size} ({100*n_floating/mask.size:.1f}% of grid)"
    )

    # Build IBE interpolator once (ARCO point cube is shared across epochs).
    ibe_interp = _load_pressure_interpolator(climate_cache_path, "surface_pressure")
    if ibe_interp._mode != "point":
        raise NotImplementedError(
            "apply_tide_ibe_to_stack expects a point-mode (1-D time) "
            f"climate cube; got mode={ibe_interp._mode!r}."
        )

    corrected = stack.copy(deep=True)
    data = corrected.values

    # Every strip carries its own acquisition time (build_stack dates strips from their metadata
    # files), so the tide is evaluated once per epoch. pyTMD's cost is dominated by loading the
    # model's constituents (~9.5 s per call), so the epochs are evaluated together in chunks.
    pd_times = pd.to_datetime(times)
    if len(pd_times) > 1 and bool((pd_times == pd_times.normalize()).all()):
        raise ValueError(
            "every epoch of the stack is stamped 00:00 UTC: it was dated from strip file names, so its "
            "tide and inverse barometer would be evaluated at the wrong time. Rebuild the stack "
            "(build_stack dates strips from their metadata files, stereo_melt.io.strip.acquisition_times)."
        )
    k = 0
    for ks, tide_fields in _tide_fields_on_stack_grid(
        x_axis, y_axis, times,
        tide_model=tide_model, tide_model_dir=tide_model_dir,
        grid_step_m=tide_grid_step_m,
    ):
        for j, k in enumerate(ks):
            center_time = np.datetime64(times[k])
            tide_field = tide_fields[j]
            ibe_scalar = _scalar_ibe_at(ibe_interp, center_time)
            data[k] = data[k] - (tide_field + ibe_scalar) * mask
            print(
                f"   epoch {k+1}/{len(times)}  {str(center_time)[:19]}  "
                f"tide(median)={np.nanmedian(tide_field):+.3f} m  "
                f"IBE={ibe_scalar:+.4f} m", flush=True,
            )

    corrected.values = data
    existing = corrected.attrs.get("corrections", "")
    appended = "tide+IBE@stack(25m, 3km-feathered floating mask)"
    corrected.attrs["corrections"] = (
        f"{existing}; {appended}" if existing else appended
    )
    return corrected


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tide_fields_on_stack_grid(
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    times,
    *,
    tide_model: str,
    tide_model_dir,
    grid_step_m: float,
    buffer_m: float = 5000.0,
    chunk: int = 64,
):
    """Yield ``(epoch indices, tide fields (n, ny, nx))``: CATS2008 on a coarse grid, filled, resampled.

    CATS2008 is defined on a ~4 km grid, so it is evaluated on a ``grid_step_m`` coarse grid
    (oversampling it by 2x at 2 km) spanning the stack plus ``buffer_m``, rather than at every stack
    pixel. pyTMD returns ``NaN`` over land and grounded ice; bilinear resampling a field with holes
    near the grounding line would smear them into the shelf, so the holes are filled by a
    thin-plate-spline RBF over the valid samples (``smoothing=0`` reproduces them exactly; the kernel
    is C^2, so there is no edge where the fill begins). The valid samples are the model's ocean mask
    and do not depend on time, and the fill and the bilinear resampling are linear in the values, so
    one RBF system serves every epoch of a chunk, and the model is evaluated for all of a chunk's
    epochs in one pyTMD call.
    """
    x_min = float(x_axis.min()) - buffer_m
    x_max = float(x_axis.max()) + buffer_m
    y_min = float(y_axis.min()) - buffer_m
    y_max = float(y_axis.max()) + buffer_m
    coarse_x = np.linspace(x_min, x_max, max(2, int(np.ceil((x_max - x_min) / grid_step_m)) + 1))
    coarse_y = np.linspace(y_min, y_max, max(2, int(np.ceil((y_max - y_min) / grid_step_m)) + 1))
    cx, cy = np.meshgrid(coarse_x, coarse_y)
    pts_all = np.column_stack([cx.ravel(), cy.ravel()])
    times = np.asarray(times, dtype="datetime64[ns]")
    K = times.size

    probe = apply_tidal_correction(pts_all[:, 0], pts_all[:, 1], times[0],
                                   model=tide_model, model_directory=tide_model_dir)
    valid = np.isfinite(probe)
    if not valid.any():
        print("⚠️  CATS2008 has no valid point on the coarse grid; tide correction set to 0.")
        for k0 in range(0, K, chunk):
            ks = list(range(k0, min(K, k0 + chunk)))
            yield ks, np.zeros((len(ks), len(y_axis), len(x_axis)))
        return
    vx, vy = pts_all[valid, 0], pts_all[valid, 1]

    cy_axis, flip = coarse_y, coarse_y[0] > coarse_y[-1]
    if flip:
        cy_axis = coarse_y[::-1]
    xs2d, ys2d = np.meshgrid(x_axis, y_axis)
    pts = np.column_stack([ys2d.ravel(), xs2d.ravel()])

    for k0 in range(0, K, chunk):
        ks = list(range(k0, min(K, k0 + chunk)))
        n = len(ks)
        h = apply_tidal_correction_drift(
            np.tile(vx, n), np.tile(vy, n), np.repeat(times[ks], vx.size),
            model=tide_model, model_directory=tide_model_dir,
        ).reshape(n, vx.size)
        if not np.isfinite(h).all():
            raise RuntimeError(f"{int((~np.isfinite(h)).sum())} non-finite tide samples on the model's valid set")
        filled = RBFInterpolator(np.column_stack([vx, vy]), h.T, kernel="thin_plate_spline",
                                 smoothing=0.0)(pts_all).reshape(cy.shape + (n,))
        if flip:
            filled = filled[::-1]
        interp = RegularGridInterpolator((cy_axis, coarse_x), filled, bounds_error=False,
                                         fill_value=None, method="linear")
        yield ks, np.moveaxis(interp(pts).reshape(xs2d.shape + (n,)), -1, 0)


def _tide_on_stack_grid(x_axis, y_axis, center_time, *, tide_model: str, tide_model_dir, grid_step_m: float,
                        buffer_m: float = 5000.0) -> np.ndarray:
    """The tide field at one time on the stack grid (:func:`_tide_fields_on_stack_grid` for one epoch)."""
    _, fields = next(_tide_fields_on_stack_grid(x_axis, y_axis, [center_time], tide_model=tide_model,
                                                tide_model_dir=tide_model_dir, grid_step_m=grid_step_m,
                                                buffer_m=buffer_m))
    return fields[0]


def _scalar_ibe_at(interp, center_time: np.datetime64) -> float:
    """IBE displacement (m) from a point-mode ARCO interpolator."""
    t_secs = _to_seconds_since_epoch(np.datetime64(center_time))
    pressure_hpa = float(interp(np.array([[t_secs, 0.0, 0.0]]))[0])
    return -(pressure_hpa - _REFERENCE_PRESSURE_HPA) * _METERS_PER_HPA


def _build_feathered_floating_mask(
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    bedmachine_path,
    fwidth_m: float,
) -> np.ndarray:
    """3 km-feathered floating-ice mask resampled to the stack grid.

    Returns a float array on ``(len(y), len(x))`` valued in ``[0, 1]``,
    1 deep on shelf, 0 on grounded ice / land / ocean, ramping in
    between with a transition width of ``fwidth_m`` (set by the
    ``scipy.ndimage.uniform_filter`` kernel size).
    """
    bedmachine_path = Path(bedmachine_path)
    bm = xr.open_dataset(bedmachine_path)
    try:
        mask_arr = bm["mask"].values.astype(np.int16)
        bm_x = bm["x"].values.astype(np.float64)
        bm_y = bm["y"].values.astype(np.float64)
    finally:
        bm.close()

    dx = float(bm_x[1] - bm_x[0])
    dy = float(bm_y[1] - bm_y[0])
    if dy < 0:
        west = float(bm_x[0]) - 0.5 * dx
        east = float(bm_x[-1]) + 0.5 * dx
        north = float(bm_y[0]) - 0.5 * dy
        south = float(bm_y[-1]) + 0.5 * dy
    else:
        west = float(bm_x[0]) - 0.5 * dx
        east = float(bm_x[-1]) + 0.5 * dx
        south = float(bm_y[0]) - 0.5 * dy
        north = float(bm_y[-1]) + 0.5 * dy
        mask_arr = mask_arr[::-1, :]
    src_transform = from_bounds(
        west, south, east, north, mask_arr.shape[1], mask_arr.shape[0],
    )
    src_crs = "EPSG:3031"

    # Stack grid extent.
    sx = float(x_axis[1] - x_axis[0])
    sy = float(y_axis[1] - y_axis[0])
    if sy > 0:
        # Stack is unusual: y ascending. Flip on output to north-up.
        flip_y = True
        x_axis_for_warp = x_axis
        y_axis_for_warp = y_axis[::-1]
    else:
        flip_y = False
        x_axis_for_warp = x_axis
        y_axis_for_warp = y_axis
    sw = float(x_axis_for_warp[0]) - 0.5 * sx
    se = float(x_axis_for_warp[-1]) + 0.5 * sx
    sn = float(y_axis_for_warp[0]) - 0.5 * abs(sy)
    ss = float(y_axis_for_warp[-1]) + 0.5 * abs(sy)
    dst_transform = from_bounds(
        sw, ss, se, sn, len(x_axis_for_warp), len(y_axis_for_warp),
    )

    dst = np.zeros((len(y_axis_for_warp), len(x_axis_for_warp)), dtype=np.int16)
    rasterio.warp.reproject(
        source=mask_arr,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs="EPSG:3031",
        resampling=rasterio.warp.Resampling.nearest,
    )

    floating = (dst == 3).astype(np.float64)

    # Feather with uniform_filter. Kernel width in pixels = fwidth_m / pixel size.
    px = abs(sx)
    py = abs(sy)
    kx = max(1, int(round(fwidth_m / px)))
    ky = max(1, int(round(fwidth_m / py)))
    feathered = uniform_filter(floating, size=(ky, kx), mode="nearest")

    if flip_y:
        feathered = feathered[::-1, :]
    return feathered
