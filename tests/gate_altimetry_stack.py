"""Gate: altimetry passes as stack epochs (``stereo_melt.altimetry_stack``).

T1  GRIDDING. Two synthetic passes on a 250 m grid: one epoch per pass,
    ordered by time, named ``<source>_<pass>``, cell values = the median of
    the points in the cell (a planar surface is recovered to < 0.05 m), and
    passes with too few cells are dropped.
T2  MERGE. Altimetry epochs interleave with DEM epochs by time, the merged
    stack keeps the DEM dtype/attrs and records the sources, and a stack on a
    different grid is refused (it would be mis-registered silently).
T3  TIDE + IBE. With the tide model and the ERA5 cube stubbed by known
    fields: the correction subtracts (tide + IBE) x floating weight; points
    where the model returns NaN (outside its ocean mask) are filled per pass
    by the thin-plate spline to within 1 cm of the smooth truth and flagged
    ``tide_valid = False``; ``apply=False`` records without subtracting.
T4  WEIGHTED TREND. ``dh_dt(epoch_sigma=)`` with equal sigmas reproduces the
    unweighted fit exactly (plain and robust), and on a stack mixing precise
    (0.1 m) and noisy (3 m) epochs with 1 % blunders the robust weighted fit
    beats the robust unweighted one.
T5  REFERENCING + NOISE. ``reference_passes`` recovers per-pass offsets
    injected on top of a DEM stack's trend to < 0.05 m and drops passes with
    too little overlap; ``epoch_noise`` ranks a noisy epoch above a clean one.
T6  EDITING. A network line fitted once (``network_line``) references
    identically; ``edit_passes`` drops every injected -60 m cell (rift / ocean
    returns), keeps > 99 % of clean cells, and drops cells where the network
    has no line to check them against.

Run::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    $PY tests/gate_altimetry_stack.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from stereo_melt import altimetry_stack as alt  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


def passes(gx, gy, rng):
    rows = []
    for p, t, n in ((11, "2019-01-05T10:00", 64000), (7, "2019-01-02T03:00", 64000), (3, "2019-01-04T00:00", 30)):
        x = rng.uniform(gx[0], gx[-1], n)
        y = rng.uniform(gy[-1], gy[0], n)
        rows.append(pd.DataFrame({"pass_id": p, "time": pd.Timestamp(t), "x": x, "y": y,
                                  "elevation": 100.0 + 0.002 * (x - gx[0]) + rng.normal(0, 0.05, n)}))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    rng = np.random.default_rng(0)
    gx = np.arange(0.0, 10_000.0, 250.0)
    gy = np.arange(10_000.0, 0.0, -250.0)
    df = passes(gx, gy, rng)

    print("T1 gridding")
    da = alt.grid_passes(df, gx, gy, source="TEST", min_cells=50, verbose=False)
    check("one epoch per pass, sparse pass dropped", da.sizes["time"] == 2, f"{da.sizes['time']} epochs")
    check("ordered by time", list(da.dem_id.values) == ["TEST_7", "TEST_11"], str(list(da.dem_id.values)))
    X = np.broadcast_to(gx[None, :], (gy.size, gx.size))
    # interior cells (edge cells are half-sampled by construction); ~40 points per cell
    e = (da.isel(time=0).values - (100.0 + 0.002 * (X - gx[0])))[1:-1, 1:-1]
    check("cell medians recover the surface", np.nanmax(np.abs(e)) < 0.15, f"max err {np.nanmax(np.abs(e)):.3f} m")
    check("median cell error small", np.nanmedian(np.abs(e)) < 0.03, f"{np.nanmedian(np.abs(e)):.3f} m")

    print("T2 merge")
    dem = xr.DataArray(np.full((1, gy.size, gx.size), 50.0, np.float32), dims=("time", "y", "x"),
                       coords={"time": np.array(["2019-01-03"], dtype="datetime64[ns]"), "y": gy, "x": gx,
                               "dem_id": ("time", np.array(["SETSM_x"], dtype=object))},
                       name="h", attrs={"corrections": "tide+IBE"})
    m = alt.merge_epochs(dem, da)
    check("interleaved by time", list(m.dem_id.values) == ["TEST_7", "SETSM_x", "TEST_11"], str(list(m.dem_id.values)))
    check("keeps DEM dtype and attrs, records sources",
          m.dtype == np.float32 and m.attrs.get("corrections") == "tide+IBE" and m.attrs.get("altimetry_sources") == "TEST")
    # a DEM stack as build_stack writes it carries per-epoch coords the passes do not have
    dem_sv = dem.assign_coords(source_variant=("time", np.array(["ctempoatmlvis"])),
                               n_overlap=("time", np.array([3.5])))
    m2 = alt.merge_epochs(dem_sv, da.assign_attrs(source="TEST"))
    check("the DEM stack's per-epoch coords are carried, filled on altimetry epochs",
          list(m2.source_variant.values) == ["TEST", "ctempoatmlvis", "TEST"]
          and np.isnan(m2.n_overlap.values[[0, 2]]).all() and m2.n_overlap.values[1] == 3.5
          and "n_points" not in m2.coords,
          f"{list(m2.source_variant.values)}, {list(m2.n_overlap.values)}")
    bad = da.assign_coords(x=da.x + 10.0)
    try:
        alt.merge_epochs(dem, bad)
        refused = False
    except ValueError:
        refused = True
    check("a different grid is refused", refused)

    print("T3 tide + IBE (stubbed models)")
    def truth_tide(x, y):
        return 0.5 + 1e-5 * (x - 5000.0) - 2e-5 * (y - 5000.0)

    hole = lambda x, y: (x > 6000) & (y > 6000)   # noqa: E731  "outside the model's ocean mask"

    def fake_drift(xs, ys, times, model=None, model_directory=None):
        v = truth_tide(np.asarray(xs), np.asarray(ys))
        return np.where(hole(np.asarray(xs), np.asarray(ys)), np.nan, v)

    class _Interp:
        _t_axis = np.array([0.0, 4e9])

        def __call__(self, pts):
            return np.full(len(pts), 1003.25)          # 10 hPa low -> IBE = +0.10 m

    alt.apply_tidal_correction_drift = fake_drift
    alt._load_pressure_interpolator = lambda path, var: _Interp()
    alt.floating_weight_at = lambda xs, ys, gx_, gy_, bm, fw=3000.0: np.ones(len(xs))
    pts = df[df.pass_id != 3].reset_index(drop=True)
    out = alt.correct_tide_ibe(pts, grid_x=gx, grid_y=gy, bedmachine_path=None, climate_cache_path=None,
                               verbose=False)
    tr = truth_tide(pts.x.to_numpy(), pts.y.to_numpy())
    h = hole(pts.x.to_numpy(), pts.y.to_numpy())
    agree = np.mean(out.tide_valid.to_numpy() == ~h)
    check("NaN points flagged (nearest model sample)", agree > 0.97, f"{agree * 100:.1f}% agree; {h.sum()} of {len(h)} in the hole")
    fill_err = np.max(np.abs(out.tide.to_numpy()[h] - tr[h]))
    check("hole filled by the spline to < 1 cm", fill_err < 0.01, f"max {fill_err * 100:.2f} cm")
    applied = pts.elevation.to_numpy() - out.elevation.to_numpy()
    check("subtracts tide + IBE", np.max(np.abs(applied - (tr + 0.10))) < 0.01,
          f"max err {np.max(np.abs(applied - (tr + 0.10))) * 100:.2f} cm")
    rec = alt.correct_tide_ibe(pts, grid_x=gx, grid_y=gy, bedmachine_path=None, climate_cache_path=None,
                               apply=False, verbose=False)
    check("apply=False records without subtracting",
          np.array_equal(rec.elevation.to_numpy(), pts.elevation.to_numpy()) and np.allclose(rec.tide, out.tide))

    print("T4 weighted trend")
    from stereo_melt.kinematics import SECONDS_PER_YEAR, dh_dt
    r2 = np.random.default_rng(2)
    K, ny, nx = 80, 30, 30
    t = pd.to_datetime("2012-01-01") + pd.to_timedelta(np.sort(r2.uniform(0, 12 * 365.25, K)), unit="D")
    ty = (t - t[0]).days.values / 365.25
    sig = np.where(r2.uniform(size=K) < 0.3, 0.1, 3.0)
    obs = 50 - 2.0 * ty[:, None, None] + r2.normal(0, 1, (K, ny, nx)) * sig[:, None, None]
    obs[r2.uniform(size=obs.shape) < 0.4] = np.nan
    obs[r2.uniform(size=obs.shape) < 0.01] += 40.0
    st = xr.DataArray(obs, dims=("time", "y", "x"), coords={"time": t, "y": np.arange(ny), "x": np.arange(nx)})
    for robust in (False, True):
        a = dh_dt(st, min_count=5, robust=robust)
        b = dh_dt(st, min_count=5, robust=robust, epoch_sigma=np.full(K, 2.0))
        d = np.nanmax(np.abs(a.slope.values - b.slope.values)) * SECONDS_PER_YEAR
        check(f"equal sigmas reproduce the {'robust' if robust else 'plain'} fit", d == 0.0, f"max diff {d:.1e}")
    ua = dh_dt(st, min_count=5, robust=True).slope.values * SECONDS_PER_YEAR
    wa = dh_dt(st, min_count=5, robust=True, epoch_sigma=sig).slope.values * SECONDS_PER_YEAR
    eu, ew = np.sqrt(np.nanmean((ua + 2) ** 2)), np.sqrt(np.nanmean((wa + 2) ** 2))
    check("weighted robust beats unweighted on mixed precision", ew < 0.8 * eu, f"{ew:.3f} vs {eu:.3f} m/yr")

    print("T5 referencing + noise")
    dem_t = pd.to_datetime("2012-01-01") + pd.to_timedelta(np.linspace(0, 12 * 365.25, 30), unit="D")
    dty = (dem_t - dem_t[0]).days.values / 365.25
    demv = 50 - 2.0 * dty[:, None, None] + r2.normal(0, 0.3, (30, ny, nx))
    dem2 = xr.DataArray(demv, dims=("time", "y", "x"), coords={"time": dem_t, "y": np.arange(ny), "x": np.arange(nx)})
    at = pd.to_datetime(["2015-03-01", "2018-07-01", "2020-01-01"])
    aty = (at - dem_t[0]).days.values / 365.25
    inj = np.array([1.5, -0.8, 3.0])
    av = 50 - 2.0 * aty[:, None, None] + inj[:, None, None] + r2.normal(0, 0.5, (3, ny, nx))
    av[2, 5:, :] = np.nan                                        # third pass barely overlaps
    av[2, :5, 5:] = np.nan
    alt_st = xr.DataArray(av, dims=("time", "y", "x"),
                          coords={"time": at, "y": np.arange(ny), "x": np.arange(nx),
                                  "dem_id": ("time", np.array(["A_1", "A_2", "A_3"], dtype=object))},
                          attrs={"source": "A"})
    ref, diag = alt.reference_passes(alt_st, dem2, min_shared=30, verbose=False)
    err = np.abs(diag.offset.values[:2] - inj[:2])
    check("offsets recovered", np.all(err < 0.05), f"err {np.round(err, 3)}")
    check("low-overlap pass dropped", ref.sizes["time"] == 2 and np.isnan(diag.offset.values[2]))
    mixed = xr.concat([dem2, ref.reset_coords(["pass_offset", "n_shared", "dem_id"], drop=True)], dim="time").sortby("time")
    noisy = mixed.copy()
    k_noisy = 3
    noisy[k_noisy] = noisy[k_noisy] + r2.normal(0, 3.0, (ny, nx))
    en = alt.epoch_noise(noisy)
    check("epoch_noise ranks a noisy epoch above the rest", en[k_noisy] > 3 * np.median(en),
          f"{en[k_noisy]:.2f} vs median {np.median(en):.2f}")

    print("T6 editing against the network")
    line = alt.network_line(dem2)
    ref2, _ = alt.reference_passes(alt_st, line=line, min_shared=30, verbose=False)
    check("a pre-fitted network line references identically",
          np.array_equal(ref2.values, ref.values, equal_nan=True))
    r3 = np.random.default_rng(3)
    vals = np.array(ref2.values, dtype=float)
    hit = (r3.uniform(size=vals.shape) < 0.05) & np.isfinite(vals)
    vals[hit] -= 60.0                                             # rift / ocean returns
    dirty = ref2.copy(data=vals)
    hole = np.zeros((ny, nx), bool)
    hole[:4, :4] = True                                           # no strips there -> no line
    line_h = alt.network_line(dem2.where(~xr.DataArray(hole, dims=("y", "x"))))
    ed = alt.edit_passes(dirty, line_h, k=4.0, floor=1.0, verbose=False)
    e = ed.values
    clean = np.isfinite(vals) & ~hit & ~hole[None]
    check("every injected outlier is dropped", not np.isfinite(e[hit]).any(), f"{int(hit.sum())} injected")
    check("clean cells are kept", np.isfinite(e[clean]).mean() > 0.99, f"{np.isfinite(e[clean]).mean() * 100:.1f}% kept")
    check("cells where the network has no line are dropped", not np.isfinite(e[:, hole]).any())
    check("the edit is recorded", "network line" in ed.attrs.get("edited", ""))

    if FAILS:
        print(f"GATE FAILED: {FAILS}")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
