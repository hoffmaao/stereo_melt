"""Radar thickness over a shelf from the IceBridge flights on disk (:mod:`shelves.fetch_irmcr2`), for the epoch graph's thickness nodes; every flight's clock is checked first.

    $PY -m shelves.radar_irmcr2 --shelf dotson_crosson

IRMCR2 holds the picks of Open Polar Radar's ``csv_good`` files, number for number (compared on 11 Pine Island flights), so the columns are those of :mod:`stereo_melt.io.opr`.
One flight (23 October 2012) is known to run 12.5 s off its positions, 1.5 km along the track. The check: on slow grounded ice the radar's own surface is read against the REMA mosaic
where the aircraft was ``lag`` seconds later; a flight that fits clearly better away from 0 s has its positions moved (some of 2010 by 2 s, 250 m). Writes ``<shelf>/data/opr_picks.parquet`` and ``radar_clock.csv``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from scipy import ndimage

from pig.fetch_strips import floating_part
from shelves import config

STORE = config.recipe.DATA_DIR / "IRMCR2"
MOSAIC = config.recipe.DATA_DIR / "REMA" / "mosaic"
STEP, GAP, BROAD = 0.5, 3.0, 40.0                              # s: step of the comparison, break between passes, waves longer than this are left out (5 km)
LAGS = np.arange(-30.0, 30.0 + STEP, STEP)


def read(path) -> pd.DataFrame:
    """One flight: time, x, y, surface, base, thickness (nan without a bottom pick), quality, frame."""
    d = pd.read_csv(path).rename(columns={"UTCTIMESOD": "TIME"})
    d = d[(d.ELEVATION > -900) & (d.SURFACE > -900)]
    x, y = Transformer.from_crs(4326, 3031, always_xy=True).transform(d.LON.to_numpy(), d.LAT.to_numpy())
    name = path.stem.split("_")[1]
    ok = (d.THICK > 0) & (d.BOTTOM > -900)
    return pd.DataFrame(dict(time=pd.Timestamp(name) + pd.to_timedelta(d.TIME.to_numpy(), unit="s"), x=x, y=y, surface=(d.ELEVATION - d.SURFACE).to_numpy(), base=(d.ELEVATION - d.BOTTOM).where(ok).to_numpy(),
                             thickness=d.THICK.where(ok).to_numpy(), quality=d.QUALITY.fillna(3).astype(int).to_numpy(), frame=d.FRAME.astype("int64").astype(str).to_numpy(),
                             collection=f"{name[:4]}_Antarctica_IceBridge", product="irmcr2"))


def ground(shelf, x, y) -> np.ndarray:
    """The mosaic's surface (160 m means) at the points on slow grounded ice, nan elsewhere."""
    import xarray as xr
    out = np.full(x.size, np.nan)
    with xr.open_dataset(config.recipe.BEDMACHINE_NC) as b:
        bx, by = b.x.values, b.y.values
        i, j = np.rint((x - bx[0]) / (bx[1] - bx[0])).astype(int), np.rint((y - by[0]) / (by[1] - by[0])).astype(int)
        w = slice(j.min(), j.max() + 1), slice(i.min(), i.max() + 1)
        on = b.mask[w].values[j - j.min(), i - i.min()] == 2
    for r, c in {(int(p), int(q)) for p, q in zip(31 + np.floor(y[on] / 1e5), 31 + np.floor(x[on] / 1e5))}:
        f = next((d / f"{r}_{c}_32m_v2.0_dem.tif" for d in (shelf.root / "data" / "rema_mosaic", MOSAIC) if (d / f"{r}_{c}_32m_v2.0_dem.tif").exists()), None)
        if f is None:
            continue
        k = np.flatnonzero(on & (np.floor(y / 1e5) + 31 == r) & (np.floor(x / 1e5) + 31 == c))
        with rasterio.open(f) as s:
            a = s.read(1).astype(np.float32)
            a[a < -500] = np.nan
            t = s.transform
        out[k] = ndimage.map_coordinates(ndimage.uniform_filter(a, 5), [(y[k] - t.f) / t.e - 0.5, (x[k] - t.c) / t.a - 0.5], order=1, cval=np.nan)
    return out


def clock(shelf, p: pd.DataFrame) -> dict:
    """Lag (s) at which one segment's surface fits the ground best: correlations of the waves shorter than :data:`BROAD`."""
    p = p.sort_values("time")
    dem = ground(shelf, p.x.to_numpy(), p.y.to_numpy())
    t = (p.time - p.time.iloc[0]).dt.total_seconds().to_numpy()
    n, reach, sums = int(BROAD / STEP), int(LAGS[-1] / STEP), np.zeros((LAGS.size, 6))
    for k in np.split(np.arange(t.size), np.flatnonzero(np.diff(t) > GAP) + 1):
        if t[k[-1]] - t[k[0]] < 4 * BROAD:
            continue
        s = np.arange(t[k[0]], t[k[-1]], STEP)
        a, b = np.interp(s, t[k], p.surface.to_numpy()[k]), np.interp(s, t[k], dem[k])      # nan spreads to the neighbours: fine
        have = np.isfinite(b)
        w = np.maximum(ndimage.uniform_filter1d(have.astype(float), n), 1e-9)
        a, b = (np.where(have, v - ndimage.uniform_filter1d(np.where(have, np.nan_to_num(v), 0.0), n) / w, np.nan) for v in (a, b))
        near = ndimage.binary_erosion(have, iterations=n // 2)
        a, b = np.where(near & (np.abs(a - b) < 200), a, np.nan), np.where(near, b, np.nan)
        for q in range(-reach, reach + 1):
            u, v = (a[: a.size - q], b[q:]) if q >= 0 else (a[-q:], b[: b.size + q])
            ok = np.isfinite(u) & np.isfinite(v)
            u, v = u[ok], v[ok]
            sums[q + reach] += ok.sum(), u.sum(), v.sum(), (u * u).sum(), (v * v).sum(), (u * v).sum()
    m, u, v, uu, vv, uv = sums.T
    with np.errstate(all="ignore"):
        r = (uv - u * v / m) / np.sqrt((uu - u * u / m) * (vv - v * v / m))
    if not np.isfinite(r).any():
        return dict(minutes=0.0, at_0=np.nan, best=np.nan, lag=0.0)
    q = int(np.nanargmax(r))
    return dict(minutes=float(m[reach] * STEP / 60), at_0=float(r[reach]), best=float(r[q]), lag=float(LAGS[q]))


def moved(p: pd.DataFrame, lag: float) -> pd.DataFrame:
    """Positions read ``lag`` seconds later along the pass; what falls off its end is dropped."""
    p = p.sort_values("time").copy()
    t = (p.time - p.time.iloc[0]).dt.total_seconds().to_numpy()
    x, y, keep = p.x.to_numpy(float).copy(), p.y.to_numpy(float).copy(), np.ones(t.size, bool)
    for k in np.split(np.arange(t.size), np.flatnonzero(np.diff(t) > GAP) + 1):
        x[k], y[k] = np.interp(t[k] + lag, t[k], x[k]), np.interp(t[k] + lag, t[k], y[k])
        keep[k] = (t[k] + lag <= t[k[-1]]) & (t[k] + lag >= t[k[0]])
    return p.assign(x=x, y=y)[keep]


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    shelf = floating_part(P.shelf.aoi()).buffer(2000.0)
    wide = shelf.buffer(100e3).bounds
    flights = pd.read_csv(STORE / "flights.csv")
    picks, report = [], []
    flights = flights[(flights.shelf == P.shelf.name) & (flights.date >= str(P.shelf.window[0])[:10]) & (flights.date < str(P.shelf.window[1])[:10])]
    for name in flights.flight:
        d = read(STORE / name)
        d = d[(d.x > wide[0]) & (d.x < wide[2]) & (d.y > wide[1]) & (d.y < wide[3])]
        d["segment"] = d.frame.str.slice(0, 10)
        for segment, p in d.groupby("segment"):
            on = shapely.contains_xy(shelf, p.x.to_numpy(), p.y.to_numpy()) & np.isfinite(p.thickness.to_numpy()) & (p.quality <= 2).to_numpy()
            if on.sum() < 20:
                continue
            c = clock(P.shelf, p)
            off = c["minutes"] >= 5 and c["best"] >= 0.5 and abs(c["lag"]) >= 1.5 and c["at_0"] <= c["best"] - 0.05
            if off:
                p = moved(p, c["lag"])
                on = shapely.contains_xy(shelf, p.x.to_numpy(), p.y.to_numpy()) & np.isfinite(p.thickness.to_numpy()) & (p.quality <= 2).to_numpy()
            report.append(dict(segment=segment, picks=int(on.sum()), **c, moved=off))
            print(f"  {segment}: {on.sum():6d} picks on the shelf; clock: {c['minutes']:4.0f} min on the ground, r {c['at_0']:.2f} at 0 s, best {c['best']:.2f} at {c['lag']:+.1f} s{'  -> positions moved' if off else ''}", flush=True)
            picks.append(p[on].drop(columns="segment"))
    if not picks:
        print(f"{P.shelf.title}: no flight crosses the shelf\nRADAR_DONE")
        return 0
    out = pd.concat(picks, ignore_index=True)
    out.to_parquet(P.data / "opr_picks.parquet")
    pd.DataFrame(report).to_csv(P.data / "radar_clock.csv", index=False)
    print(out.groupby("collection").agg(points=("thickness", "size"), first=("time", "min"), median_m=("thickness", "median")).to_string())
    print(f"{P.shelf.title}: {len(report)} segments, {len(out)} picks -> {P.data / 'opr_picks.parquet'}\nRADAR_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
