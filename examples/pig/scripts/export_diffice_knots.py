"""PIG: per-knot (thickness, velocity, extent, calving front, radar) point sets for the DIFFICE_jax viscosity
inversion across epochs (``pig/scripts/diffice_knots.py``).

For every knot (a decimal year) and its window ``[t - half, t + half]``: the hydrostatic ice-equivalent thickness
from the window median of the tilt-corrected stack (firn from BedMachine), the fused velocity averaged over the
window, the window-minimum floating extent (Greene coastlines + the stack's ocean test, morphologically cleaned,
components >= 50 km2), the calving front as the extent's boundary cells whose outside neighbourhood is more than a
quarter BedMachine ocean (outward normal from the smoothed extent), and the OPR radar picks inside the window as
additional thickness points. Thicknesses are TOTAL (ice plus firn air ``d`` from BedMachine; the hydrostatic
ice-equivalent thickness plus ``d``, the radar thickness as measured), and with them the column-mean density
``rho = rho_i (1 - d/H)`` enters the momentum balance through ``r = rho (1 - rho/rho_w) / [rho_i (1 - rho_i/rho_w)]``
and its gradient (``rfac_*``), the variable-density driving term of ``diffice_knots.py``. The domain of each knot is
therefore its own observed geometry.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused $PY -u -m pig.scripts.export_diffice_knots \\
        --knots 2015.5 2017.5 2019.5 2021.5 2023.5 [--half 1.0] [--tag <corrected stack tag>] [--out NAME]
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("PIG_VELOCITY", "fused")
import stereo_melt.envsetup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

import pig.run_melt as R  # noqa: E402
from pig import config  # noqa: E402
from stereo_melt.freeboard import freeboard_to_thickness  # noqa: E402
from stereo_melt.io.bedmachine import interp_bedmachine_mask_at, load_firn_on_grid  # noqa: E402
from stereo_melt.io.greene import greene_min_extent_on_grid  # noqa: E402
from stereo_melt.shelf_extent import min_shelf_extent  # noqa: E402

RHO_I, RHO_W = 918.0, 1027.0
H_MIN = 50.0
TAG = "is2ctempo_all4_tidetime_graph_alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane_vg500_tdseqb"
PICKS_TAG = "is2ctempo_sheltilt_qcey_graph_tilt_tidetime"


def dec_to_ts(t):
    year = int(np.floor(t))
    start = pd.Timestamp(year=year, month=1, day=1)
    return start + (pd.Timestamp(year=year + 1, month=1, day=1) - start) * (t - year)


def front_points(keep, bm, x, y, r=8):
    """Boundary cells of ``keep`` facing the ocean, with outward unit normals."""
    inner = ndimage.binary_erosion(keep)
    edge = keep & ~inner
    sm = ndimage.gaussian_filter(keep.astype(float), 3.0)
    gy, gx = np.gradient(sm, y, x)
    ii, jj = np.nonzero(edge)
    fx, fy, nx, ny = [], [], [], []
    for i, j in zip(ii, jj):
        i0, i1, j0, j1 = max(0, i - r), min(keep.shape[0], i + r + 1), max(0, j - r), min(keep.shape[1], j + r + 1)
        out = ~keep[i0:i1, j0:j1]
        codes = bm[i0:i1, j0:j1][out]
        codes = codes[codes >= 0]
        if codes.size and np.mean(codes == 0) > 0.25:
            g = np.hypot(gx[i, j], gy[i, j])
            if g > 0:
                fx.append(x[j])
                fy.append(y[i])
                nx.append(-gx[i, j] / g)
                ny.append(-gy[i, j] / g)
    return np.column_stack([fx, fy]), np.column_stack([nx, ny])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knots", type=float, nargs="+", default=[2015.5, 2017.5, 2019.5, 2021.5, 2023.5])
    ap.add_argument("--half", type=float, default=1.0, help="half window (yr) around each knot")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-component-km2", type=float, default=50.0)
    ap.add_argument("--stride", type=int, default=1, help="grid stride of the velocity / thickness points")
    a = ap.parse_args()
    t0 = time.time()
    stack = R.load_stack(stack_prefix=f"pig_stack_250m_{a.tag}")
    floating = R.load_floating_mask(stack)
    firn = load_firn_on_grid(stack, config.BEDMACHINE_NC)
    x, y = stack.x.values.astype(float), stack.y.values.astype(float)
    X, Y = np.meshgrid(x, y)
    cell_km2 = abs((x[1] - x[0]) * (y[1] - y[0])) / 1e6
    vx_t, vy_t, vsrc = R.load_velocity_on_grid(stack)
    print(f"stack {stack.sizes}, velocity {vsrc} ({time.time() - t0:.0f} s)", flush=True)
    bm = np.full(X.shape, -1, dtype=np.int8)
    for code in (0, 1, 2, 3):
        bm[interp_bedmachine_mask_at(config.BEDMACHINE_NC, X.ravel(), Y.ravel(), mask_value=code).reshape(X.shape)] = code
    picks = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{PICKS_TAG}.parquet")
    picks = picks[np.isfinite(picks.thickness) & (picks.quality <= 2)]
    picks_t = pd.to_datetime(picks.time)
    firn_v = np.asarray(firn.values, float)

    out = {"knots": np.array(a.knots, float), "x": x, "y": y}
    sub = np.zeros(X.shape, bool)
    sub[::a.stride, ::a.stride] = True
    for k, t in enumerate(a.knots):
        ts0, ts1 = dec_to_ts(t - a.half), dec_to_ts(t + a.half)
        win = stack.sel(time=slice(ts0, ts1))
        nep = int(win.sizes["time"])
        count = win.notnull().sum("time").values
        s_med = win.median("time", skipna=True)
        H = np.asarray(freeboard_to_thickness(s_med, d=firn, rho_w=RHO_W, rho_i=RHO_I).values, float)
        vx = vx_t.sel(time=slice(ts0, ts1)).mean("time").values if "time" in vx_t.dims else vx_t.values
        vy = vy_t.sel(time=slice(ts0, ts1)).mean("time").values if "time" in vy_t.dims else vy_t.values
        greene = greene_min_extent_on_grid(s_med, config.GREENE_ICEMASK_MAT, t0=str(ts0.date()), t1=str(ts1.date()))
        ext = min_shelf_extent(win, floating, greene_extent=greene)
        valid = ext.values.astype(bool) & (count >= 1) & np.isfinite(H) & (H > H_MIN)
        keep = ndimage.binary_opening(valid, iterations=2)
        keep = ndimage.binary_closing(keep, iterations=3)
        keep = ndimage.binary_fill_holes(keep)
        lab, n = ndimage.label(keep)
        sizes = ndimage.sum(keep, lab, range(1, n + 1))
        keep = np.isin(lab, [i + 1 for i in range(n) if sizes[i] * cell_km2 >= a.min_component_km2])
        Hf = np.where(np.isfinite(H), H, np.nan)
        # fill the few holes inside the extent so every kept cell has a thickness
        holes = keep & ~np.isfinite(Hf)
        if holes.any():
            idx = ndimage.distance_transform_edt(~np.isfinite(Hf), return_distances=False, return_indices=True)
            Hf = np.where(holes, Hf[tuple(idx)], Hf)
        pts = keep & sub & np.isfinite(vx) & np.isfinite(vy)
        # total thickness and the column-mean-density factor of the driving stress, smoothed for its gradient
        Ht = Hf + firn_v
        rbar = RHO_I * (1.0 - firn_v / np.maximum(Ht, 1.0))
        rfac = rbar * (1.0 - rbar / RHO_W) / (RHO_I * (1.0 - RHO_I / RHO_W))
        rfac = np.where(keep, rfac, np.nan)
        rfill = rfac.copy()
        idx = ndimage.distance_transform_edt(~np.isfinite(rfill), return_distances=False, return_indices=True)
        rfill = rfill[tuple(idx)]
        rsm = ndimage.gaussian_filter(rfill, 2.0)
        rfy, rfx = np.gradient(rsm, y, x)
        xy_f, nn_f = front_points(keep, bm, x, y)
        inwin = (picks_t >= ts0) & (picks_t < ts1)
        pk = picks[inwin.values]
        if len(pk):
            i = np.clip(np.round((pk.y.values - y[0]) / (y[1] - y[0])).astype(int), 0, len(y) - 1)
            j = np.clip(np.round((pk.x.values - x[0]) / (x[1] - x[0])).astype(int), 0, len(x) - 1)
            on = keep[i, j]
            rad_xy = np.column_stack([pk.x.values[on], pk.y.values[on]])
            rad_h = pk.thickness.values[on]                       # total thickness, as the radar measures it
        else:
            rad_xy, rad_h = np.zeros((0, 2)), np.zeros(0)
        out[f"xy_u_{k}"] = np.column_stack([X[pts], Y[pts]])
        out[f"uv_{k}"] = np.column_stack([vx[pts], vy[pts]])
        out[f"xy_h_{k}"] = np.vstack([np.column_stack([X[pts], Y[pts]]), rad_xy])
        out[f"h_{k}"] = np.concatenate([Ht[pts], rad_h])
        out[f"hice_{k}"] = Hf[pts]
        out[f"firn_u_{k}"] = firn_v[pts]
        out[f"rfac_u_{k}"], out[f"rfacx_u_{k}"], out[f"rfacy_u_{k}"] = rsm[pts], rfx[pts], rfy[pts]
        fi = np.clip(np.round((xy_f[:, 1] - y[0]) / (y[1] - y[0])).astype(int), 0, len(y) - 1)
        fj = np.clip(np.round((xy_f[:, 0] - x[0]) / (x[1] - x[0])).astype(int), 0, len(x) - 1)
        out[f"rfac_f_{k}"] = rsm[fi, fj]
        out[f"xy_f_{k}"] = xy_f
        out[f"nn_f_{k}"] = nn_f
        out[f"keep_{k}"] = keep
        out[f"H_grid_{k}"] = np.where(keep, Hf, np.nan).astype(np.float32)
        out[f"window_{k}"] = f"{ts0.date()}..{ts1.date()}"
        print(f"knot {t}: {nep} epochs, extent {keep.sum() * cell_km2:.0f} km2, {pts.sum()} points, "
              f"{xy_f.shape[0]} front cells, {rad_h.size} radar picks; H median {np.nanmedian(Hf[keep]):.0f} m, "
              f"speed median {np.nanmedian(np.hypot(vx, vy)[keep]):.0f} m/yr; firn air median "
              f"{np.nanmedian(firn_v[keep]):.1f} m, density factor r median {np.nanmedian(rsm[keep]):.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    dest = config.PROCESSED_DIR / f"pig_diffice_knots_{a.out or '_'.join(f'{t:g}' for t in a.knots)}.npz"
    np.savez(dest, **out)
    print("wrote", dest, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
