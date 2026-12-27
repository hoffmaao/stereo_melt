"""PIG: check the strip tide-timing error against ICESat-2 (tide-corrected at its own time).

For each strip k and each ICESat-2 pass j within MAXDAYS on the slow deep shelf
(< 500 m/yr, fully floating), d_kj = median over shared cells of (strip_k - is2_j).
A strip whose tide was taken at 00:00 instead of its acquisition time carries
e_k = tide(true_k) - tide(stamp_k) (stage 5a subtracted the wrong tide), so d_kj =
e_k + noise: Theil-Sen slope ~1 on the canon stack. Re-timing subtracts e_k; if e_k
were unrelated to the error, that would RAISE the scatter -- the shuffled-e_k null
says by how much. e_k is read off the canon and re-timed stacks
(historical ``*_tidetime`` stacks; since 2026-10-31 the stack build dates strips at acquisition)::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_VELOCITY=fused $PY -u -m pig.scripts.check_strip_tide_timing 20
"""
import stereo_melt.envsetup  # noqa: F401
import sys

import numpy as np
import xarray as xr
from scipy.stats import theilslopes

from pig import config
from pig.run_melt import load_basin_stack_file, load_velocity_on_grid
from stereo_melt import altimetry_stack as alt

TAG = "is2ctempo_sheltilt_qcey"
W = f"{config.START_TIME}_{config.END_TIME}"
MIN_SHARED = 15          # shared slow-shelf cells per strip-pass pair
P = config.PROCESSED_DIR


def nmad(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def pairs(max_days):
    """(k, j, canon d_kj, re-timed d_kj, e_k, n_shared) for every strip-pass pair, and |dt| in days."""
    canon = load_basin_stack_file(P / f"pig_stack_250m_{TAG}_tilt_corrected_{W}.nc")
    fixed = load_basin_stack_file(P / f"pig_stack_250m_{TAG}_tidetime_tilt_corrected_{W}.nc")
    files = sorted(P.glob(f"pig_altstack_250m_{TAG}_is2_[0-9]*.nc"))
    is2 = xr.concat([load_basin_stack_file(f) for f in files], dim="time").sortby("time")
    print(f"{canon.sizes['time']} strips; {is2.sizes['time']} ICESat-2 passes from {len(files)} file(s)")
    gx, gy = canon.x.values, canon.y.values
    vx, vy, _ = load_velocity_on_grid(canon)
    spd = np.hypot(vx, vy)
    spd = (spd.mean("time") if "time" in spd.dims else spd).values
    X, Y = np.meshgrid(gx, gy)
    fw = alt.floating_weight_at(X.ravel(), Y.ravel(), gx, gy, config.BEDMACHINE_NC).reshape(X.shape)
    region = (spd < 500.0) & (fw >= 0.99)
    C, F, A = canon.values, fixed.values, is2.values
    e = np.array([np.nanmedian((C[k] - F[k])[region]) for k in range(C.shape[0])])   # e_k = canon - re-timed
    tc = canon.time.values.astype("datetime64[s]").astype(float) / 86400
    ta = is2.time.values.astype("datetime64[s]").astype(float) / 86400
    rows, dts = [], []
    for k in range(C.shape[0]):
        for j in np.flatnonzero(np.abs(ta - tc[k]) <= max_days):
            ok = region & np.isfinite(C[k]) & np.isfinite(A[j])
            if ok.sum() < MIN_SHARED:
                continue
            rows.append((k, j, np.median(C[k][ok] - A[j][ok]), np.median(F[k][ok] - A[j][ok]), e[k], ok.sum()))
            dts.append(abs(ta[j] - tc[k]))
    return np.array(rows), np.array(dts)


def main() -> int:
    max_days = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    r, dt_days = pairs(max_days)
    print(f"{len(r)} strip-pass pairs within {max_days:g} d (>= {MIN_SHARED} shared slow-shelf cells), "
          f"{np.unique(r[:, 0]).size} strips, {np.unique(r[:, 1]).size} passes; "
          f"|e_k| rms {np.sqrt(np.mean(r[:, 4] ** 2)):.2f} m")
    rng = np.random.default_rng(0)
    for lim in sorted({5.0, 10.0, max_days}):
        sel = dt_days <= lim
        if sel.sum() < 10:
            continue
        d_c, d_f, e_ = r[sel, 2], r[sel, 3], r[sel, 4]
        ts = theilslopes(d_c, e_)
        # null: subtracting an UNRELATED per-strip shift of the same size (e_k shuffled across strips)
        ks = r[sel, 0].astype(int)
        uniq = np.unique(ks)
        e_by = dict(zip(ks, e_))
        null = np.array([nmad(d_c - np.array([perm[k] for k in ks]))
                         for perm in (dict(zip(uniq, rng.permutation([e_by[k] for k in uniq])))
                                      for _ in range(2000))])
        print(f"  <= {lim:4.0f} d: {sel.sum():3d} pairs / {uniq.size:2d} strips | Theil-Sen slope on e_k "
              f"{ts[0]:+.2f} [{ts[2]:+.2f}, {ts[3]:+.2f}] | scatter NMAD canon {nmad(d_c):.2f} m -> re-timed "
              f"{nmad(d_f):.2f} m (shuffled e_k: {np.median(null):.2f} m, p = {np.mean(null <= nmad(d_f)):.4f})")
    print("a real timing error: slope ~1, and re-timing shrinks the scatter below the shuffled null")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
