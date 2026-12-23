"""The Takahe lakes driver: what is left out, and what is recovered."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

os.environ.setdefault("TAKAHE_LAKES_ROOT", "/nonexistent")
sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from stereo_melt.coregister.tilt import apply_tilt, fit_tilt_stack  # noqa: E402
from takahe_lakes import align_strips, common, config, destripe, lake_series  # noqa: E402

NAME = "SETSM_s2s041_WV02_20180114_103001_103002_2m_lsf_seg1"


def test_levels_from_strips_that_cover_different_parts():
    rng = np.random.default_rng(0)
    cells = 5 * np.sin(np.arange(400) / 30)
    want = np.array([0.0, -3.5, -3.0, -2.0, -1.5])
    z = want[:, None] + cells + rng.normal(0, 0.1, (5, 400))
    z[1, 250:] = z[3, :150] = np.nan
    a, s = lake_series.levels(z)
    assert np.allclose(a - a[0], want - want[0], atol=0.05)
    assert np.allclose(s - s.mean(), cells - cells.mean(), atol=0.35)


def test_block_means_need_half_a_block():
    z = np.arange(16.0).reshape(1, 4, 4)
    assert np.isclose(lake_series.coarse(z)[0, 0, 0], 7.5)
    z[0, :2] = np.nan
    assert np.isclose(lake_series.coarse(z)[0, 0, 0], 11.5)
    z[0, 2, 0] = np.nan
    assert np.isnan(lake_series.coarse(z)[0, 0, 0])


def test_bands_are_uneven_and_noise_or_a_lake_is_not():
    rng = np.random.default_rng(2)
    ring = np.ones((120, 120), bool)
    ring[45:75, 45:75] = False
    noise = rng.normal(0, 0.5, ring.shape)
    bands = 2.0 * np.sign(np.sin(np.arange(120) / 9.0))
    assert lake_series.uneven(noise - 3.0 * ~ring, ring) < 0.1
    assert lake_series.uneven(noise + bands, ring) > lake_series.MAX_UNEVEN_M


def test_nearest_is_false_outside_and_reads_either_y_direction():
    m = np.array([[True, False], [False, True]])
    x, y = np.array([0.0, 500.0]), np.array([500.0, 0.0])
    got = common.nearest(m, x, y, [10, 490, 10, 5000], [490, 10, 10, 0])
    assert got.tolist() == [True, True, False, False]


def test_control_is_near_in_time_slow_and_off_the_lakes(tmp_path):
    path = tmp_path / (NAME + ".tif")
    z = np.full((100, 100), 900.0, "float32")
    with rasterio.open(path, "w", driver="GTiff", width=100, height=100, count=1,
                       dtype="float32", nodata=-9999,
                       transform=from_origin(0, 1000, 10, 10)) as f:
        f.write(z, 1)
    t = pd.Timestamp("2018-10-22")
    pts = pd.DataFrame({
        "x": [500.0, 500, 500, 500, 5000], "y": 500.0, "h": 902.0,
        "time": [t, t + pd.Timedelta(200, "D"), t, t, t],
        "speed": [5.0, 5, 50, 5, 5], "off": [True, True, True, False, True]})
    p, d = align_strips.control_for(path, pts)
    assert list(p.index) == [0] and np.allclose(d, 2.0)


def test_the_tilt_fit_keeps_a_lake_that_falls():
    """Tilted, offset strips over ice that thins, with a lake that drops."""
    rng = np.random.default_rng(1)
    x = y = np.arange(0, 40e3, 500.0)
    X, Y = np.meshgrid(x, y)
    lake = np.hypot(X - 20e3, Y - 20e3) < 3e3
    t = pd.date_range("2018-01-14", periods=10, freq="180D")
    years = (t - t[0]).days.to_numpy() / 365.25
    drop = np.where(np.arange(10) < 4, 0.0, -3.0)
    tilt = rng.normal(0, 2e-6, (10, 2))
    dz = rng.normal(0, 0.1, 10)
    z = np.stack([900 + 1e-3 * X - 0.3 * years[k] + drop[k] * lake
                  + tilt[k, 0] * (X - 20e3) + tilt[k, 1] * (Y - 20e3) + dz[k]
                  + rng.normal(0, 0.1, X.shape) for k in range(10)])
    s = xr.DataArray(z, dims=("time", "y", "x"), coords={"time": t, "y": y, "x": x})
    p, _ = fit_tilt_stack(s, control_mask=~lake, Ez=0.1, min_width=10e3)
    out = np.stack([apply_tilt(s.isel(time=k), *(float(p[n][k]) for n in
                    ("tilt_dx", "tilt_dy", "tilt_dz", "xref", "yref"))).values
                    for k in range(10)])
    change = out - out[0]                       # cell by cell: the ice slopes
    rel = [np.median(q[lake]) - np.median(q[~lake]) for q in change]
    assert np.allclose(rel, drop, atol=0.05)


def test_config_keeps_only_strips_icesat2_can_control():
    first = pd.Timestamp("2018-10-22")
    gap = first - pd.Timestamp(config.START)
    assert gap.days == config.IS2_TIME_WINDOW_DAYS
    assert pytest.approx(config.HALF * 2) == config.AOI[2] - config.AOI[0]


def test_stripes_are_found_and_a_hidden_lake_is_kept():
    """Ripple at 65 deg and bands at 160 deg, with a lake the fit may not
    see: the stripes go, the lake's 2 m stay."""
    rng = np.random.default_rng(3)
    a = np.arange(-15e3, 15e3, 100.0)
    x, y = np.meshgrid(a + config.CENTRE[0], a + config.CENTRE[1])
    u, v = destripe.across(x, y, 65.0), destripe.across(x, y, 160.0)
    made = 0.6 * np.sin(2 * np.pi * u / 900) + 1.5 * np.sin(2 * np.pi * v / 7000)
    r = np.hypot(x - config.CENTRE[0], y - config.CENTRE[1])
    d = made + 2.0 * (r < 3e3) + rng.normal(0, 0.3, x.shape)
    see = r > 5e3
    prof = destripe.fit(x[see], y[see], d[see])
    ways = sorted(p[0] % 180 for p in prof)
    assert np.allclose(ways, [65, 160], atol=1.0)
    left = d - destripe.stripes(prof, x, y)
    assert np.std(left[see]) < 0.36
    assert abs(left[r < 3e3].mean() - left[see].mean() - 2.0) < 0.1


def test_a_moved_mask_keeps_its_shape_and_does_not_wrap():
    m = np.zeros((10, 10), bool)
    m[1:3, 1:4] = True
    assert destripe.moved(m, 5, 4).sum() == 6
    assert destripe.moved(m, 5, 4)[6:8, 5:8].all()
    assert destripe.moved(m, -2, 0).sum() == 3
