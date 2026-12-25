r"""Altimetry passes as stack epochs: per-point corrections, gridding, merging.

A repeat-DEM stack epoch is one strip; an altimetry epoch is one satellite
pass -- a CryoSat-2 L1b SARIn pass for CryoTEMPO-EOLIS swath points, one
ICESat-2 RGT x cycle for ATL06. Each pass is corrected point by point at its
own time inside the same 3 km feathered floating-ice mask the strips get in
stage 5a: the CATS2008 ocean tide (pyTMD, one batched call for all points, so
the constituents load once rather than once per epoch) and the
inverse-barometer response from the same ERA5 cube. The points are then
gridded onto the basin grid (median per cell) as a ``(time, y, x)`` stack with
a ``dem_id`` per pass, which takes the strips' static corrections (MDT, geoid)
and can be concatenated with the tilt-corrected DEM stack.

Altimetry is geolocated by its orbit, so it needs no coregistration;
per-pass biases (radar penetration, swath roll errors) remain and are what
an epoch's prior ``Ez`` stands for downstream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .corrections.ibe import _METERS_PER_HPA, _REFERENCE_PRESSURE_HPA, _load_pressure_interpolator
from .corrections.post_coreg import _build_feathered_floating_mask, _tide_fields_on_stack_grid
from .corrections.tides import apply_tidal_correction_drift


def _cells(xs, ys, grid_x, grid_y):
    dx = float(grid_x[1] - grid_x[0])
    dy = float(grid_y[1] - grid_y[0])
    col = np.round((np.asarray(xs) - grid_x[0]) / dx).astype(np.int64)
    row = np.round((np.asarray(ys) - grid_y[0]) / dy).astype(np.int64)
    inside = (col >= 0) & (col < grid_x.size) & (row >= 0) & (row < grid_y.size)
    return row, col, inside


_MASK_CACHE: dict = {}


def floating_weight_at(xs, ys, grid_x, grid_y, bedmachine_path, fwidth_m: float = 3000.0) -> np.ndarray:
    r"""The strips' feathered floating-ice weight (0 grounded .. 1 deep shelf) at points (nearest cell).

    The mask is built once per (BedMachine file, grid, feather width) and
    reused: building it reads the whole BedMachine grid, which would otherwise
    dominate a month-by-month ingest.
    """
    gx, gy = np.asarray(grid_x, float), np.asarray(grid_y, float)
    key = (str(bedmachine_path), gx[0], gx[-1], gx.size, gy[0], gy[-1], gy.size, float(fwidth_m))
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = _build_feathered_floating_mask(gx, gy, bedmachine_path, fwidth_m)
    mask = _MASK_CACHE[key]
    row, col, inside = _cells(xs, ys, grid_x, grid_y)
    w = np.zeros(len(row))
    w[inside] = mask[row[inside], col[inside]]
    return w


def _spline_at(f, x, y, step=None):
    """The spline ``f`` at the points; with ``step`` through a grid of that spacing, where the grid has fewer nodes than half the points."""
    if step:
        gx, gy = (np.arange(v.min() - 3 * step, v.max() + 4 * step, step) for v in (x, y))
        if gx.size * gy.size < 0.5 * x.size:
            from scipy.interpolate import RectBivariateSpline
            g = f(np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2))
            return RectBivariateSpline(gx, gy, g.reshape(gx.size, gy.size)).ev(x, y)
    return f(np.c_[x, y])


def correct_tide_ibe(
    df: pd.DataFrame,
    *,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    bedmachine_path,
    climate_cache_path,
    tide_model: str = "CATS2008",
    tide_model_dir=None,
    fwidth_m: float = 3000.0,
    z: str = "elevation",
    pass_col: str = "pass_id",
    tide_points: int = 600,
    spline_step_m: float | None = None,
    apply: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    r"""Subtract ocean tide + inverse-barometer response from every point at its own time.

    Same models and gating as :func:`stereo_melt.corrections.post_coreg.apply_tide_ibe_to_stack`
    (CATS2008; ERA5 pressure relative to the reference pressure; the 3 km
    feathered floating mask), evaluated per pass instead of once per strip.

    The tide field is smooth at the model's ~4 km scale and changes by < 1 cm
    over the minute or two a pass takes, so per pass the model is evaluated at
    ``tide_points`` spread points at their own times (one batched pyTMD call
    for every pass, so the constituents load once) and a thin-plate spline
    through the valid values gives every point of the pass. The same spline
    fills the points where CATS2008 has no value (pyTMD returns NaN outside
    the model's ocean mask), as the strips' thin-plate fill does; a pass with
    no model coverage at all takes the strips' own coarse-grid fill at the
    pass time. With ``spline_step_m`` that spline is evaluated on a grid of this
    spacing and read by the points from there (2 km: the same tide to a tenth of a
    millimetre, many times faster for swaths). ``tide_valid`` flags points whose nearest model sample had a
    value; a pass with no point inside the floating mask is skipped (its
    correction is zero; ``tide`` reads 0). Adds ``tide``, ``tide_valid``, ``ibe`` and ``float_w`` columns; with
    ``apply=False`` they are only recorded (for a product whose tide status
    is unknown, the recorded values are what a regression test needs).
    """
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    out = df.copy()
    xs, ys = out.x.to_numpy(float), out.y.to_numpy(float)
    t = out.time.to_numpy("datetime64[ns]")
    w = floating_weight_at(xs, ys, grid_x, grid_y, bedmachine_path, fwidth_m)
    passes = out[pass_col].to_numpy()
    rng = np.random.default_rng(0)
    groups = {p: np.flatnonzero(passes == p) for p in np.unique(passes)}
    sample = {p: (idx if idx.size <= tide_points else np.sort(rng.choice(idx, tide_points, replace=False)))
              for p, idx in groups.items()}
    allS = np.concatenate(list(sample.values())) if sample else np.array([], int)
    model = np.asarray(apply_tidal_correction_drift(xs[allS], ys[allS], t[allS], model=tide_model,
                                                    model_directory=tide_model_dir), float) if allS.size else allS
    sval = dict(zip(allS.tolist(), model.tolist()))
    tide = np.zeros(len(out))
    valid = np.zeros(len(out), bool)
    fill = []                                         # (time, points) of passes with too few model samples
    for p, idx in groups.items():
        if not (w[idx] > 0).any():                    # a pass on grounded ice only: the correction is 0 x tide
            continue
        S = sample[p]
        v = np.array([sval[i] for i in S])
        ok = np.isfinite(v)
        _, near = cKDTree(np.c_[xs[S], ys[S]]).query(np.c_[xs[idx], ys[idx]])
        valid[idx] = ok[near]
        if ok.sum() >= 20:
            f = RBFInterpolator(np.c_[xs[S][ok], ys[S][ok]], v[ok], kernel="thin_plate_spline", degree=1)
            tide[idx] = _spline_at(f, xs[idx], ys[idx], spline_step_m)
        else:
            fill.append((np.datetime64(pd.Timestamp(int(np.median(t[idx].astype("int64"))))), idx))
    if fill:                                          # one model load for all of them
        for ks, fields in _tide_fields_on_stack_grid(np.asarray(grid_x, float), np.asarray(grid_y, float), [c for c, _ in fill],
                                                     tide_model=tide_model, tide_model_dir=tide_model_dir, grid_step_m=2000.0):
            for k, field in zip(ks, fields):
                idx = fill[k][1]
                row, col, inside = _cells(xs[idx], ys[idx], grid_x, grid_y)
                vals = np.zeros(idx.size)
                vals[inside] = field[row[inside], col[inside]]
                tide[idx] = vals
    interp = _load_pressure_interpolator(climate_cache_path, "surface_pressure")
    t_s = (t.astype("datetime64[s]") - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
    p_hpa = interp(np.column_stack([t_s.astype(float), np.zeros(len(out)), np.zeros(len(out))]))
    ibe = -(np.asarray(p_hpa, float) - _REFERENCE_PRESSURE_HPA) * _METERS_PER_HPA
    t_axis = getattr(interp, "_t_axis", None)
    n_out = int(((t_s < t_axis.min()) | (t_s > t_axis.max())).sum()) if t_axis is not None else 0
    if apply:
        out[z] = out[z].to_numpy(float) - (tide + ibe) * w
    out["tide"], out["ibe"], out["float_w"] = tide.astype(np.float32), ibe.astype(np.float32), w.astype(np.float32)
    out["tide_valid"] = valid
    if verbose:
        fl = w > 0
        print(f"  [alt] tide+IBE {'applied' if apply else 'computed (NOT applied)'} on {len(out)} points in "
              f"{len(groups)} passes ({fl.mean() * 100:.0f}% inside the floating mask; model at {allS.size} points): "
              f"tide {np.percentile(tide[fl], 5) if fl.any() else 0:+.2f}..{np.percentile(tide[fl], 95) if fl.any() else 0:+.2f} m "
              f"(5-95 %), IBE {np.percentile(ibe, 5):+.3f}..{np.percentile(ibe, 95):+.3f} m"
              f"; {(~valid).mean() * 100:.0f}% of points outside the CATS2008 ocean mask filled by spline"
              + (f" ({len(fill)} passes from the coarse-grid fill)" if fill else "")
              + (f"; {n_out} points outside the ERA5 cube got NO IBE" if n_out else ""), flush=True)
    return out


def grid_passes(
    df: pd.DataFrame,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    *,
    source: str,
    pass_col: str = "pass_id",
    z: str = "elevation",
    min_cells: int = 50,
    verbose: bool = True,
) -> xr.DataArray:
    r"""Grid each pass onto the basin grid (median per cell) -> ``(time, y, x)`` float32 stack.

    One epoch per pass, timed at the pass's median point time and named
    ``dem_id = f"{source}_{pass}"``. Passes covering fewer than ``min_cells``
    cells are dropped. Per-epoch coords ``n_points`` and ``n_cells`` record the
    support; ``cell_mad`` (median within-cell MAD of the pass) is the
    within-pass point scatter at the grid scale.
    """
    row, col, inside = _cells(df.x.to_numpy(float), df.y.to_numpy(float), grid_x, grid_y)
    d = pd.DataFrame({"p": df[pass_col].to_numpy()[inside], "r": row[inside], "c": col[inside],
                      "z": df[z].to_numpy(float)[inside],
                      "t": df.time.to_numpy("datetime64[ns]")[inside].astype("int64")})
    cell = d.groupby(["p", "r", "c"], sort=False).z.agg(["median", "size"])
    mad = (d.assign(med=d.groupby(["p", "r", "c"]).z.transform("median"))
             .assign(ad=lambda q: (q.z - q.med).abs())
             .groupby(["p", "r", "c"]).ad.median())
    per = d.groupby("p").agg(t=("t", "median"), n=("z", "size"))
    ncell = cell.groupby(level=0).size()
    per = per.join(ncell.rename("cells"))
    per = per[per.cells >= min_cells].sort_values("t")
    K = len(per)
    cube = np.full((K, grid_y.size, grid_x.size), np.nan, dtype=np.float32)
    idx = {p: k for k, p in enumerate(per.index)}
    cr = cell.reset_index()
    cr = cr[cr.p.isin(idx)]
    cube[cr.p.map(idx).to_numpy(np.intp), cr.r.to_numpy(), cr.c.to_numpy()] = cr["median"].to_numpy(np.float32)
    cmad = mad.groupby(level=0).median().reindex(per.index)
    times = pd.to_datetime(per.t.to_numpy()).to_numpy("datetime64[ns]")
    da = xr.DataArray(
        cube, dims=("time", "y", "x"),
        coords={"time": times, "y": np.asarray(grid_y, float), "x": np.asarray(grid_x, float),
                "dem_id": ("time", np.array([f"{source}_{p}" for p in per.index], dtype=object)),
                "n_points": ("time", per.n.to_numpy(np.int64)),
                "n_cells": ("time", per.cells.to_numpy(np.int64)),
                "cell_mad": ("time", (1.4826 * cmad.to_numpy(float)).astype(np.float32))},
        name="h", attrs={"source": source, "epoch_kind": "altimetry pass"},
    )
    if verbose:
        print(f"  [alt] gridded {len(df)} points into {K} {source} passes "
              f"(dropped {len(ncell) - K} with < {min_cells} cells); cells/pass median "
              f"{int(per.cells.median()) if K else 0}; within-cell scatter median "
              f"{np.nanmedian(da.cell_mad.values) if K else float('nan'):.2f} m", flush=True)
    return da


def merge_epochs(dem_stack: xr.DataArray, *others: xr.DataArray) -> xr.DataArray:
    r"""Concatenate altimetry epochs onto a DEM stack on the same grid, sorted by time.

    The grids must match exactly (an altimetry stack built on a different
    grid would be silently mis-registered by the concat). The result carries
    the DEM stack's coord set: per-epoch altimetry coords (``n_points`` ...)
    are dropped, and the DEM stack's own per-epoch coords are filled on the
    altimetry epochs -- string ones (``build_stack``'s ``source_variant``)
    with the altimetry source's label, numeric ones with NaN / -1.
    ``attrs['altimetry_sources']`` lists what was merged.
    """
    per_epoch = [c for c, v in dem_stack.coords.items() if v.dims == ("time",) and c not in ("time", "dem_id")]
    parts = [dem_stack]
    for o in others:
        if not (np.array_equal(o.x.values, dem_stack.x.values) and np.array_equal(o.y.values, dem_stack.y.values)):
            raise ValueError(f"altimetry stack {o.attrs.get('source')} is not on the DEM stack's grid")
        keep = [c for c in o.coords if c in ("time", "y", "x", "dem_id")]
        o = o.reset_coords([c for c in o.coords if c not in keep], drop=True)
        label = str(o.attrs.get("source", "altimetry"))
        for c in per_epoch:
            kind = dem_stack[c].dtype.kind
            if kind in "USO":
                vals = np.array([label] * o.sizes["time"], dtype=object if kind == "O" else str)
            else:
                vals = np.full(o.sizes["time"], np.nan if kind == "f" else (False if kind == "b" else -1),
                               dtype=dem_stack[c].dtype)
            o = o.assign_coords({c: ("time", vals)})
        parts.append(o.rename(dem_stack.name))
    # one array, filled in time order: a big shelf has 10,000 epochs, and a concat and a sort of dense copies need four times that
    order = np.argsort(np.concatenate([p["time"].values for p in parts]), kind="stable")
    row = np.empty(order.size, np.intp)
    row[order] = np.arange(order.size)
    cube = np.empty((order.size, dem_stack.sizes["y"], dem_stack.sizes["x"]), dem_stack.dtype)
    end = 0
    for p in parts:
        v = p.transpose("time", "y", "x")
        for k in range(0, v.sizes["time"], 64):
            cube[row[end + k:end + min(k + 64, v.sizes["time"])]] = v[k:k + 64].values
        end += v.sizes["time"]
    coords = {c: (v.dims, v.values) for c, v in dem_stack.coords.items() if "time" not in v.dims}
    for c in ("time", "dem_id", *per_epoch):
        if c == "time" or c in dem_stack.coords:
            v = [p[c].values for p in parts]
            if any(q.dtype.kind == "O" for q in v):
                v = [q.astype(object) for q in v]
            coords[c] = ("time", np.concatenate(v)[order])
    merged = xr.DataArray(cube, dims=("time", "y", "x"), coords=coords, name=dem_stack.name)
    merged.attrs = dict(dem_stack.attrs)
    merged.attrs["altimetry_sources"] = ", ".join(str(o.attrs.get("source")) for o in others)
    return merged


def network_line(dem_stack: xr.DataArray) -> xr.Dataset:
    r"""The DEM network's robust per-pixel line ``b + m (t - t0)`` and its scatter.

    :func:`stereo_melt.kinematics.dh_dt` (robust) on the strips alone: ``intercept``,
    ``slope`` (per second) and ``rmse`` -- the strips' own scatter about the line,
    moving topography plus strip error -- with the time origin in ``attrs['t0_ns']``.
    It is the expensive step, so fit it once and hand it to :func:`reference_passes`
    and :func:`edit_passes`.
    """
    from .kinematics import dh_dt
    line = dh_dt(dem_stack, min_count=5, robust=True)
    line.attrs["t0_ns"] = int(dem_stack["time"].values.astype("datetime64[ns]").astype("int64").min())
    return line


def _line_at(line: xr.Dataset, time_ns: np.ndarray, k: int) -> np.ndarray:
    tk = (time_ns[k] - line.attrs["t0_ns"]) * 1e-9
    return line["intercept"].values + line["slope"].values * tk


def reference_passes(alt_stack: xr.DataArray, dem_stack: xr.DataArray | None = None, *,
                     line: xr.Dataset | None = None, min_shared: int = 30,
                     verbose: bool = True) -> tuple[xr.DataArray, xr.Dataset]:
    r"""Remove each altimetry pass's offset against the DEM network's per-pixel trend.

    The offset of pass ``k`` is the median, over the cells it shares with the
    DEM stack, of ``h_k - (b + m t_k)`` where ``b + m t`` is the DEM network's
    robust per-pixel line (:func:`network_line`; pass ``line`` to reuse one, else
    it is fitted on ``dem_stack``). This is the GInSAR-style referencing of a
    biased sensor to a controlled network: it absorbs a pass's radar-penetration
    or roll bias, at the price of inheriting the network's own datum. Passes
    sharing fewer than ``min_shared`` cells cannot be referenced and are dropped.
    Returns the referenced stack (coords ``pass_offset``, ``n_shared``) and a
    Dataset of every pass's offset, including the dropped ones.

    For a sensor that is itself the more accurate datum (ICESat-2), skip the
    referencing and read the offsets as a diagnostic of the DEM network.
    """
    if line is None:
        line = network_line(dem_stack)
    t_ns = alt_stack["time"].values.astype("datetime64[ns]").astype("int64")
    K = alt_stack.sizes["time"]
    off = np.full(K, np.nan)
    nsh = np.zeros(K, dtype=np.int64)
    vals = alt_stack.values
    for k in range(K):
        d = vals[k] - _line_at(line, t_ns, k)
        ok = np.isfinite(d)
        nsh[k] = int(ok.sum())
        if nsh[k] >= min_shared:
            off[k] = float(np.median(d[ok]))
    keep = np.isfinite(off)
    ref = alt_stack.isel(time=np.flatnonzero(keep))
    ref = (ref - xr.DataArray(off[keep], dims="time").astype(ref.dtype)).assign_attrs(alt_stack.attrs)
    ref = ref.assign_coords(pass_offset=("time", off[keep].astype(np.float32)),
                            n_shared=("time", nsh[keep]))
    ref.name = alt_stack.name
    diag = xr.Dataset({"offset": ("time", off), "n_shared": ("time", nsh)},
                      coords={"time": alt_stack["time"].values, "dem_id": ("time", alt_stack["dem_id"].values)})
    if verbose:
        o = off[keep]
        print(f"  [alt] referenced {int(keep.sum())}/{K} {alt_stack.attrs.get('source', '')} passes to the DEM "
              f"network; offset median {np.median(o):+.2f} m, NMAD {1.4826 * np.median(np.abs(o - np.median(o))):.2f} m",
              flush=True)
    return ref, diag


def edit_passes(alt_stack: xr.DataArray, line: xr.Dataset, *, k: float = 4.0, floor: float = 1.0,
                verbose: bool = True) -> xr.DataArray:
    r"""Drop altimetry cells outside the DEM network's own scatter about its line.

    A cell of pass ``j`` is kept when ``|h - (b + m t_j)| <= k * max(rmse, floor)``,
    ``rmse`` being the strips' scatter about the line at that pixel
    (:func:`network_line`), which already holds the moving topography a cell can
    legitimately see. Cells where the network has no line (too few strips) cannot
    be checked and are dropped. Run it after :func:`reference_passes` for a
    referenced sensor. On PIG, CryoSat-2 swath cells referenced per pass sit on the
    line in the median but not in the mean (rifts, ocean returns: 1st percentile
    -70 m in freeboard), and an unedited merge biases the time-mean thickness
    ~10 m low; k=4 removes 8 % of cells and the per-pixel mean bias.
    """
    t_ns = alt_stack["time"].values.astype("datetime64[ns]").astype("int64")
    tol = k * np.maximum(line["rmse"].values, floor)
    vals = np.array(alt_stack.values, copy=True)
    n_in = n_out = n_noline = 0
    for j in range(vals.shape[0]):
        h = vals[j]
        ok = np.isfinite(h)
        with np.errstate(invalid="ignore"):
            keep = np.abs(h - _line_at(line, t_ns, j)) <= tol        # False where the line is undefined
        drop = ok & ~keep
        n_in += int(ok.sum())
        n_out += int(drop.sum())
        n_noline += int((ok & ~np.isfinite(tol)).sum())
        h[drop] = np.nan
    out = alt_stack.copy(data=vals)
    out.attrs["edited"] = f"|h - network line| > {k:g} x max(network rmse, {floor:g} m) dropped"
    if verbose:
        print(f"  [alt] edited {alt_stack.attrs.get('source', '')}: dropped {n_out}/{n_in} cells "
              f"({100.0 * n_out / max(n_in, 1):.1f}%; {n_noline} of them where the network has no line), "
              f"|r| > {k:g} x max(rmse, {floor:g} m)", flush=True)
    return out


def epoch_noise(stack: xr.DataArray, *, min_count: int = 5, floor: float = 0.05) -> np.ndarray:
    r"""Per-epoch robust scatter (NMAD) of the residual about the stack's robust per-pixel line.

    The empirical error of each epoch relative to the rest of the stack --
    observation noise plus whatever of the signal the line cannot represent --
    for weighting a mixed-source stack (:func:`stereo_melt.kinematics.dh_dt`
    ``epoch_sigma``). Epochs with too few residuals get the median; ``floor``
    keeps any weight finite.
    """
    from .kinematics import dh_dt
    reg = dh_dt(stack, min_count=min_count, robust=True)
    t_ns = stack["time"].values.astype("datetime64[ns]").astype("int64")
    t = (t_ns - t_ns.min()) * 1e-9
    r = stack.values - (reg["intercept"].values[None] + reg["slope"].values[None] * t[:, None, None])
    out = np.full(r.shape[0], np.nan)
    for k in range(r.shape[0]):
        v = r[k][np.isfinite(r[k])]
        if v.size >= 20:
            out[k] = 1.4826 * np.median(np.abs(v - np.median(v)))
    fill = np.nanmedian(out) if np.isfinite(out).any() else 1.0
    return np.maximum(np.where(np.isfinite(out), out, fill), floor)
