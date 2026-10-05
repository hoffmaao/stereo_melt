"""Gate: the draft stack time-series tools (``stereo_melt.stack_timeseries``).

Synthetic stack: a uniform thinning trend on a sloping surface, 60 epochs over
12 yr, each epoch a random 40 x 40 px footprint of a 60 x 60 grid, with a
smooth per-epoch error screen (Gaussian-filtered noise, ~2 km), white noise
and 0.3 % blunders of 15-40 m.

T1  SCALED-RESIDUAL EDITING catches the blunders (>= 95 % of them) and
    lowers the trend error; the roughness map is finite and non-negative.
T2  NEIGHBOUR-CONSISTENCY EDITING catches the blunders (>= 95 %) while
    rejecting < 2 % of all observations.
T3  EPOCH SCREENS recover the injected per-epoch error (corr >= 0.8) and
    lower the trend error after editing.
T4  PIECEWISE TREND: knots no closer than requested, window rate within
    0.05 m/yr of truth on an error-free linear stack, and the window-mean
    thickness equals the stack value at mid-window there.
T5  POOLING GEOMETRY: along-flow pooling (flow at 30 degrees, y-descending
    grid) keeps a field that varies across flow (>= 0.9 of its amplitude) and
    removes one that varies along flow (<= 0.05); isotropic pooling removes
    both.
T6  EPOCH BOOTSTRAP: serial and parallel replicates are identical and the
    per-pixel spread of a linear-trend slope matches OLS theory within 25 %.

Run::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    $PY tests/gate_stack_timeseries.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from stereo_melt import stack_timeseries as sts  # noqa: E402
from stereo_melt.kinematics import SECONDS_PER_YEAR, dh_dt  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILS.append(name)


def synthetic(seed=1):
    rng = np.random.default_rng(seed)
    K, ny, nx = 60, 60, 60
    t = pd.to_datetime("2012-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 12 * 365.25, K)), unit="D")
    ty = (t - t[0]).days.values / 365.25
    xx = np.mgrid[0:ny, 0:nx][1]
    rate = -2.0
    cube = (50 + 0.1 * xx)[None] + rate * ty[:, None, None]
    scr = np.stack([ndimage.gaussian_filter(rng.normal(0, 1, (ny, nx)), 8) * 30 for _ in range(K)])
    obs = cube + scr + rng.normal(0, 0.3, cube.shape)
    mask = np.zeros(obs.shape, bool)
    for k in range(K):
        y0, x0 = rng.integers(0, 30, 2)
        mask[k, y0:y0 + 40, x0:x0 + 40] = True
    obs = np.where(mask, obs, np.nan)
    bl = (rng.uniform(0, 1, obs.shape) < 0.003) & mask
    obs[bl] += rng.choice([-1, 1], bl.sum()) * rng.uniform(15, 40, bl.sum())
    coords = {"time": t, "y": np.arange(ny)[::-1] * 250.0, "x": np.arange(nx) * 250.0}
    return xr.DataArray(obs, dims=("time", "y", "x"), coords=coords), rate, scr, bl, mask, ty


def rate_rmse(da, rate):
    r = dh_dt(da, min_count=5, robust=True)["slope"].values * SECONDS_PER_YEAR
    return float(np.sqrt(np.nanmean((r - rate) ** 2)))


def main() -> int:
    da, rate, scr, bl, mask, ty = synthetic()
    raw = rate_rmse(da, rate)
    print(f"synthetic: {int(np.isfinite(da.values).sum())} obs, {int(bl.sum())} blunders; raw trend rmse {raw:.3f} m/yr")

    print("T1 scaled-residual editing")
    e, de = sts.scaled_residual_edit(da, verbose=False)
    caught = int((de.flags.values & bl).sum())
    check("catches >= 95 % of blunders", caught >= 0.95 * bl.sum(), f"{caught}/{int(bl.sum())}")
    check("lowers the trend error", rate_rmse(e, rate) < raw, f"{rate_rmse(e, rate):.3f} < {raw:.3f}")
    r = de.roughness.values
    check("roughness finite and >= 0", bool(np.all(np.isfinite(r)) and np.all(r >= 0)))

    print("T2 neighbour-consistency editing")
    n, dn = sts.neighbour_consistency_edit(da, verbose=False)
    caught = int((dn.flags.values & bl).sum())
    frac = float(dn.flags.sum() / np.isfinite(da.values).sum())
    check("catches >= 95 % of blunders", caught >= 0.95 * bl.sum(), f"{caught}/{int(bl.sum())}")
    check("rejects < 2 % of observations", frac < 0.02, f"{frac * 100:.2f}%")

    print("T3 epoch screens")
    s, ds = sts.epoch_screens(e, sigma_px=6.0, verbose=False)
    sv = ds.screens.values
    ok = np.isfinite(sv) & mask
    c = float(np.corrcoef(sv[ok], scr[ok])[0, 1])
    check("screens recover the injected per-epoch error", c >= 0.8, f"corr {c:.2f}")
    check("screens lower the trend error after editing", rate_rmse(s, rate) < rate_rmse(e, rate),
          f"{rate_rmse(s, rate):.3f} < {rate_rmse(e, rate):.3f}")

    print("T4 piecewise trend")
    t = da.time
    tt = (t.values - t.values[0]) / np.timedelta64(1, "D") / 365.25
    clean = xr.DataArray(50.0 + rate * tt[:, None, None] * np.ones((1, 20, 20)), dims=("time", "y", "x"),
                         coords={"time": t, "y": np.arange(20)[::-1] * 250.0, "x": np.arange(20) * 250.0})
    fit = sts.piecewise_trend(clean, knot_spacing_yr=2.4, sigma_curv=10.0, verbose=False)
    m, rr = sts.window_mean_terms(fit)
    k = fit.knot_yr.values
    check("knot spacing >= requested", float(np.min(np.diff(k))) >= 2.4 * 0.9, f"{np.min(np.diff(k)):.2f} yr")
    check("window rate exact on a linear stack", float(np.nanmax(np.abs(rr.values - rate))) < 0.05,
          f"max err {np.nanmax(np.abs(rr.values - rate)):.4f}")
    mid = 50.0 + rate * 0.5 * (k[-1] + k[0])
    check("window mean = mid-window value on a linear stack", float(np.nanmax(np.abs(m.values - mid))) < 0.05,
          f"max err {np.nanmax(np.abs(m.values - mid)):.4f}")

    print("T5 pooling geometry")
    ny = nx = 120
    x = np.arange(nx) * 250.0
    y = np.arange(ny)[::-1] * 250.0
    X, Y = np.meshgrid(x, y)
    th = np.deg2rad(30.0)
    ex, ey = np.cos(th), np.sin(th)
    kk = 2 * np.pi / 2000.0
    co = {"y": y, "x": x}
    f_across = xr.DataArray(np.cos(kk * (-X * ey + Y * ex)), dims=("y", "x"), coords=co)
    f_along = xr.DataArray(np.cos(kk * (X * ex + Y * ey)), dims=("y", "x"), coords=co)
    u = xr.DataArray(np.full((ny, nx), 1000 * ex), dims=("y", "x"), coords=co)
    v = xr.DataArray(np.full((ny, nx), 1000 * ey), dims=("y", "x"), coords=co)
    cs = slice(30, 90)

    def kept(f, **kw):
        p = sts.pool_reference_surface(f, 4.0, **kw)
        return float(np.std(p.values[cs, cs]) / np.std(f.values[cs, cs]))

    a1, a2, a3 = kept(f_across, flow=(u, v)), kept(f_along, flow=(u, v)), kept(f_across)
    check("along-flow pooling keeps across-flow structure", a1 >= 0.9, f"{a1:.3f}")
    check("along-flow pooling removes along-flow structure", a2 <= 0.05, f"{a2:.3f}")
    check("isotropic pooling removes both", a3 <= 0.05, f"{a3:.3f}")

    print("T6 epoch bootstrap")
    rng = np.random.default_rng(3)
    K = 40
    tb = pd.to_datetime("2012-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 12 * 365.25, K)), unit="D")
    tyb = (tb - tb[0]).days.values / 365.25
    obs = 50 - 2.0 * tyb[:, None, None] + rng.normal(0, 1.0, (K, 30, 30))
    db = xr.DataArray(obs, dims=("time", "y", "x"),
                      coords={"time": tb, "y": np.arange(30)[::-1] * 250.0, "x": np.arange(30) * 250.0})

    def fn(idx):
        return dh_dt(db.isel(time=idx), min_count=5, robust=True)["slope"].values * SECONDS_PER_YEAR

    b1 = sts.epoch_bootstrap(fn, K, n_boot=16, n_jobs=1)
    b4 = sts.epoch_bootstrap(fn, K, n_boot=16, n_jobs=4)
    theory = 1.0 / (np.sqrt(K) * tyb.std())
    sd = float(np.median(b4.std(0)))
    check("serial == parallel", bool(np.allclose(b1, b4, equal_nan=True)))
    check("spread matches OLS theory within 25 %", abs(sd / theory - 1) < 0.25, f"{sd:.3f} vs {theory:.3f}")

    if FAILS:
        print(f"GATE FAILED: {FAILS}")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
