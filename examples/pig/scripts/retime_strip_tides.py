"""PIG diagnostic: the stack with stage-5a tide + IBE re-evaluated at each strip's
acquisition time (mdf ``avgAcqTime1/2``; their midpoint for cross-date stereo pairs)
instead of 00:00 UTC of its date, the stamp ``build_stack`` gives every strip.

Exact for the static-domain (shelf-excluded) tilt: its per-strip planes are fitted on
grounded control > 2 km from the grounding line, which the 3 km feathered floating
mask never reaches, so swapping the shelf correction after the fact equals re-running
stage 5. Same construction as stage 5a (CATS2008 on the 2 km coarse grid, thin-plate
RBF fill of the model's no-data zones, bilinear to the stack grid), vectorised over
time: the valid model points do not depend on time and the fill and resampling are
linear, so the difference field is built once for all epochs.

Writes ``pig_stack_250m_<TAG>_tidetime_tilt_corrected_<window>.nc`` with a per-epoch
CSV of the shift, and a min-extent symlink so the solvers accept the tag::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -u -m pig.scripts.retime_strip_tides [TAG]

Checked against ICESat-2 by ``pig.scripts.check_strip_tide_timing``.
"""
import stereo_melt.envsetup  # noqa: F401
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator

from pig import config
from stereo_melt.corrections.post_coreg import (_build_feathered_floating_mask, _load_pressure_interpolator,
                                                _scalar_ibe_at)
from stereo_melt.corrections.tides import apply_tidal_correction, apply_tidal_correction_drift
from stereo_melt.stack import load_stack, save_stack

W = f"{config.START_TIME}_{config.END_TIME}"
_T = re.compile(r"avgAcqTime(\d)\s*=\s*([0-9-]+ [0-9:]+)")


def acq_times(dem_id):
    txt = (Path(config.STRIPS_DIR) / f"{dem_id}_mdf.txt").read_text()
    d = {k: pd.Timestamp(v) for k, v in _T.findall(txt)}
    return d.get("1"), d.get("2")


def coarse_axes(x, y, step=2000.0, buffer_m=5000.0):
    """The coarse grid stage 5a evaluates CATS2008 on (post_coreg._tide_on_stack_grid)."""
    x0, x1, y0, y1 = x.min() - buffer_m, x.max() + buffer_m, y.min() - buffer_m, y.max() + buffer_m
    cx = np.linspace(x0, x1, max(2, int(np.ceil((x1 - x0) / step)) + 1))
    cy = np.linspace(y0, y1, max(2, int(np.ceil((y1 - y0) / step)) + 1))
    return cx, cy


def delta_fields(x, y, stamps, trues, chunk=60):
    """Stage-5a tide field at stamps minus at trues, on the stack grid, for every epoch.

    Same construction as stage 5a -- CATS2008 on the 2 km coarse grid, model no-data
    filled by a thin-plate RBF over the valid samples, bilinear to the stack grid -- but
    vectorised: the valid sample set does not depend on time and both the RBF fill and
    the bilinear resampling are linear in the values, so the DIFFERENCE is filled and
    resampled once for all epochs.
    """
    cx, cy = coarse_axes(x, y)
    CX, CY = np.meshgrid(cx, cy)
    px, py = CX.ravel(), CY.ravel()
    probe = apply_tidal_correction(px, py, np.datetime64("2015-01-01T00:00"), model=config.TIDE_MODEL,
                                   model_directory=config.TIDE_MODEL_DIR)
    valid = np.isfinite(probe)
    vx, vy = px[valid], py[valid]
    K = len(stamps)
    d = np.empty((valid.sum(), K))
    for k0 in range(0, K, chunk):
        ks = range(k0, min(K, k0 + chunk))
        tt = np.concatenate([np.full(vx.size, np.datetime64(stamps[k], "s")) for k in ks] +
                            [np.full(vx.size, np.datetime64(trues[k], "s")) for k in ks])
        xx = np.tile(vx, 2 * len(ks))
        yy = np.tile(vy, 2 * len(ks))
        h = apply_tidal_correction_drift(xx, yy, tt, model=config.TIDE_MODEL,
                                         model_directory=config.TIDE_MODEL_DIR).reshape(2 * len(ks), vx.size)
        n = len(ks)
        d[:, k0:k0 + n] = (h[:n] - h[n:]).T
        print(f"  tides {k0 + n}/{K}", flush=True)
    bad = ~np.isfinite(d)
    if bad.any():
        raise RuntimeError(f"{bad.sum()} non-finite tide samples on the valid set")
    filled = RBFInterpolator(np.column_stack([vx, vy]), d, kernel="thin_plate_spline", smoothing=0.0)(
        np.column_stack([px, py])).reshape(cy.size, cx.size, K)
    if cy[0] > cy[-1]:
        cy, filled = cy[::-1], filled[::-1]
    interp = RegularGridInterpolator((cy, cx), filled, bounds_error=False, fill_value=None, method="linear")
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack([Y.ravel(), X.ravel()])
    out = np.empty((K, y.size, x.size), np.float32)
    for r0 in range(0, pts.shape[0], 200_000):
        blk = interp(pts[r0:r0 + 200_000])                       # (n, K)
        out.reshape(K, -1)[:, r0:r0 + blk.shape[0]] = blk.T
    return out, valid.sum(), px.size


def retime(st, verbose: bool = True):
    """``st`` (strips, stage 5a applied at their 00:00 stamps) with tide + IBE re-evaluated at
    each strip's acquisition time; returns the corrected copy and the per-epoch table."""
    t0 = time.time()
    st = st.copy(deep=True)
    x, y = st.x.values.astype(float), st.y.values.astype(float)
    ids = [str(v) for v in st.dem_id.values]
    stamp = pd.to_datetime(st.time.values)
    rows = []
    for k, d in enumerate(ids):
        a1, a2 = acq_times(d)
        true = a1 + (a2 - a1) / 2 if a2 is not None else a1
        rows.append(dict(k=k, dem_id=d, stamp=stamp[k], acq1=a1, acq2=a2, true=true,
                         cross_date=(a2 is not None and abs((a2 - a1).total_seconds()) > 86400)))
    tab = pd.DataFrame(rows)
    hrs = (tab.true - tab.stamp).dt.total_seconds() / 3600
    if verbose:
        print(f"{len(tab)} epochs; true minus stamp: median {hrs.median():.1f} h, range {hrs.min():.1f}..{hrs.max():.1f} h; "
              f"{int(tab.cross_date.sum())} cross-date stereo pairs (mean time used)", flush=True)
        print("evaluating CATS2008 at every epoch's stamp and true time (vectorised) ...", flush=True)
    dtide, nvalid, ncoarse = delta_fields(x, y, list(tab.stamp), list(tab.true))
    if verbose:
        print(f"  tides done on {nvalid}/{ncoarse} model points ({time.time() - t0:.0f}s)", flush=True)
    mask = _build_feathered_floating_mask(x, y, config.BEDMACHINE_NC, 3000.0)
    ibe = _load_pressure_interpolator(config.ERA5_CACHE_NC, "surface_pressure")
    data = st.values
    dt_rms, dibe = [], []
    sel = mask > 0.99
    for r in tab.itertuples():
        di = _scalar_ibe_at(ibe, np.datetime64(r.stamp)) - _scalar_ibe_at(ibe, np.datetime64(r.true))
        delta = (dtide[r.k] + di) * mask                      # undo the 00:00 correction, apply the true-time one
        data[r.k] = data[r.k] + delta.astype(data.dtype)
        dt_rms.append(float(np.sqrt(np.nanmean(delta[sel] ** 2))))
        dibe.append(-di)
    tab["shift_rms_m"] = dt_rms
    tab["dibe_m"] = dibe
    st.values = data
    st.attrs["corrections"] = st.attrs.get("corrections", "") + "; tide+IBE re-timed to mdf avgAcqTime (diagnostic)"
    return st, tab


def main():
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else "is2ctempo_sheltilt_qcey"
    src = config.PROCESSED_DIR / f"pig_stack_250m_{tag}_tilt_corrected_{W}.nc"
    dst = config.PROCESSED_DIR / f"pig_stack_250m_{tag}_tidetime_tilt_corrected_{W}.nc"
    st, tab = retime(load_stack(src).load())
    save_stack(st, dst)
    tab.to_csv(dst.with_suffix(".csv"), index=False)
    link = config.PROCESSED_DIR / f"pig_min_extent_250m_{tag}_tidetime_{W}.nc"
    if not link.exists():
        os.symlink(config.PROCESSED_DIR / f"pig_min_extent_250m_{tag}_{W}.nc", link)
    s = tab.shift_rms_m
    print(f"per-epoch freeboard shift on the shelf: rms {np.sqrt(np.mean(s ** 2)):.2f} m, median {s.median():.2f}, "
          f"p95 {s.quantile(0.95):.2f} m; IBE part rms {np.sqrt(np.mean(tab.dibe_m ** 2)):.3f} m", flush=True)
    print(f"wrote {dst} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
