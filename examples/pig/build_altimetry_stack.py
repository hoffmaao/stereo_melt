"""PIG: altimetry passes as stack epochs on the DEM stack's grid (opt-in data source).

``--source eolis``: CryoTEMPO-EOLIS CryoSat-2 swath points, zone ANTICESHF
(the ice shelves), fetched over FTP-over-TLS into ``data/EOLIS/<YYYY>/<MM>/``.
``--source is2``: ICESat-2 ATL06-SR land-ice segments (SlideRule) over the
floating domain's convex hull + 2 km, cached per month in
``data/IS2_shelf/<YYYY-MM>.parquet``; segments with ``h_sigma`` above
``--max-uncertainty`` (default 0.5 m for IS2) are dropped.
``--source atm``: IceBridge ATM lidar, ILATM2 blocks (every swath segment) from the
shared granule store ``<MAIN_DIR>/data/ATM/granules`` (no fetch here: ``pig.cache_atm
--prefetch-only`` fills it); one epoch per flight day.
``--source lvis``: IceBridge LVIS lidar, ILVIS2 centroid elevations from
``<MAIN_DIR>/data/LVIS/granules``; one epoch per flight day.
``--source ctempo``: CryoSat-2 POCA points of the CryoTEMPO Land Ice product
(grounded and floating) from ``<MAIN_DIR>/data/CS2/tempo_li``, points with
``uncertainty`` above ``--max-uncertainty`` (default 3 m) dropped; one epoch per
granule (a pass); granules that miss the grid are skipped on their lat/lon alone.
``--source is2grid``: ICESat-2 as ``is2`` but over the whole grid (grounded ice too),
cached in ``data/IS2_grid``.
Each pass (CryoSat L1b pass; ICESat-2 RGT x cycle; IceBridge flight) becomes one epoch: points are corrected for ocean tide
(CATS2008) and the inverse-barometer response (ERA5) at their own times inside
the strips' feathered floating mask (``stereo_melt.altimetry_stack``), gridded
onto the tilt-corrected DEM stack's grid (median per cell), then given the
strips' MDT and geoid corrections, so the result matches the DEM stack after
stage 5 and can be merged into it ahead of the melt solvers.

EOLIS heights are ellipsoidal and the product does not document its tide
handling, so ``--tide-test`` runs the check that decides it: per pass, the
median departure from the per-cell median over the period (raw, nothing
applied), regressed on the pass's mean tide + IBE. A slope near 1 means the
tide is still in the data (apply it); near 0 means it was already removed
(build with ``--no-tide-ibe``). ICESat-2, whose heights are known to carry the
tide, is the positive control for the test's power.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -u -m pig.build_altimetry_stack --source eolis --start 2019-01 --end 2019-12 --tide-test
    nohup $PY -u -m pig.build_altimetry_stack --source eolis --start 2010-12 --end 2024-01 > pig/logs/alt_eolis.log 2>&1 &

Writes ``processed/pig_altstack_250m_<tag>_<source>[_notide]_<start>_<end>.nc``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, f"{_REPO}/examples")
sys.path.insert(0, f"{_REPO}/src")

from stereo_melt import envsetup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from pig import config  # noqa: E402
from stereo_melt import altimetry_stack as alt  # noqa: E402
from stereo_melt.io import eolis  # noqa: E402
from stereo_melt.io.esa_cs2_ftp import EsaCryoSatFtpClient  # noqa: E402
from stereo_melt.pipeline import apply_geoid_to_stack, apply_mdt_to_stack  # noqa: E402
from stereo_melt.stack import save_stack  # noqa: E402

TAG = "is2ctempo_sheltilt_qcey"
EOLIS_DIR = config.BASIN_DIR / "data" / "EOLIS"
IS2_DIR = config.BASIN_DIR / "data" / "IS2_shelf"
ATM_DIR = config.MAIN_DIR / "data" / "ATM" / "granules"
LVIS_DIR = config.MAIN_DIR / "data" / "LVIS" / "granules"
CTEMPO_DIR = config.MAIN_DIR / "data" / "CS2" / "tempo_li"
IS2_GRID_DIR = config.BASIN_DIR / "data" / "IS2_grid"

RES = 250                       # grid resolution (m) in file names; --res sets it


def months(start: str, end: str) -> list[tuple[int, int]]:
    p = pd.period_range(start, end, freq="M")
    return [(q.year, q.month) for q in p]


def dem_grid(tag: str, path=None):
    """x, y of the tilt-corrected DEM stack the altimetry must land on (``path`` overrides the window's stack, e.g.
    the canon stack's grid for passes past its window)."""
    path = Path(path) if path else (config.PROCESSED_DIR
                                    / f"pig_stack_{RES}m_{tag}_tilt_corrected_{config.START_TIME}_{config.END_TIME}.nc")
    ds = xr.open_dataset(path)
    return ds.x.values.astype(float), ds.y.values.astype(float), path


def fetch_eolis(mlist, bbox, jobs: int) -> dict[tuple[int, int], list[Path]]:
    def one(ym):
        with EsaCryoSatFtpClient() as c:
            return ym, eolis.fetch_month(c, ym[0], ym[1], bbox, EOLIS_DIR)
    out = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for i, (ym, paths) in enumerate(ex.map(one, mlist)):
            out[ym] = paths
            print(f"  [fetch] {ym[0]}-{ym[1]:02d}: {len(paths)} tiles  ({i + 1}/{len(mlist)}, {time.time() - t0:.0f}s)",
                  flush=True)
    return out


def shelf_hull(gx, gy):
    """Convex hull (+2 km) of the DEM stack's floating domain, the ICESat-2 query polygon."""
    import affine
    import rasterio.features
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from stereo_melt.altimetry_stack import floating_weight_at
    X, Y = np.meshgrid(gx, gy)
    fl = (floating_weight_at(X.ravel(), Y.ravel(), gx, gy, config.BEDMACHINE_NC) > 0).reshape(X.shape)
    tr = affine.Affine(gx[1] - gx[0], 0, gx[0] - (gx[1] - gx[0]) / 2, 0, gy[1] - gy[0], gy[0] - (gy[1] - gy[0]) / 2)
    parts = [shape(g) for g, v in rasterio.features.shapes(fl.astype(np.uint8), mask=fl, transform=tr) if v == 1]
    return unary_union(parts).convex_hull.buffer(2000).simplify(500)


def fetch_is2(mlist, hull, cache_dir: Path = IS2_DIR) -> dict[tuple[int, int], Path]:
    from stereo_melt.io.icesat2 import fetch_atl06sr
    out = {}
    t0 = time.time()
    for i, (y, m) in enumerate(mlist):
        path = cache_dir / f"{y:04d}-{m:02d}.parquet"
        if not path.exists():
            last = (pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
            df = fetch_atl06sr(hull, f"{y:04d}-{m:02d}-01", last)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path)
        out[(y, m)] = path
        print(f"  [fetch] {y}-{m:02d}: cached ({i + 1}/{len(mlist)}, {time.time() - t0:.0f}s)", flush=True)
    return out


def atm_granules(mlist) -> dict[tuple[int, int], list[Path]]:
    return {(y, m): sorted(ATM_DIR.glob(f"ILATM2_{y:04d}{m:02d}[0-3][0-9]_*.csv")) for y, m in mlist}


def read_atm(paths, bbox) -> pd.DataFrame:
    """ILATM2 blocks (WGS84 ellipsoid heights) inside ``bbox``; ``pass_id`` = the granule's flight day."""
    from pyproj import Transformer
    to3031 = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    x0, x1, y0, y1 = bbox
    parts = []
    for f in paths:
        a = np.loadtxt(f, delimiter=",", comments="#", ndmin=2)
        if a.size == 0:
            continue
        day = pd.Timestamp(f.name.split("_")[1])
        x, y = to3031.transform(a[:, 2], a[:, 1])
        k = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & np.isfinite(a[:, 3])
        if k.any():
            parts.append(pd.DataFrame({"time": day + pd.to_timedelta(a[k, 0], unit="s"), "x": x[k], "y": y[k],
                                       "elevation": a[k, 3], "pass_id": f"{day:%Y%m%d}"}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def lvis_granules(mlist) -> dict[tuple[int, int], list[Path]]:
    return {(y, m): sorted(LVIS_DIR.glob(f"ILVIS2_AQ{y:04d}_{m:02d}[0-3][0-9]_*.TXT")) for y, m in mlist}


LVIS_STRIDE = 10                 # every 10th footprint: still hundreds per 250 m cell for the median


def read_lvis(paths, bbox) -> pd.DataFrame:
    """ILVIS2 centroid elevations (WGS84 ellipsoid) inside ``bbox``, every ``LVIS_STRIDE``-th footprint;
    ``pass_id`` = the flight day."""
    from pyproj import Transformer
    to3031 = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    x0, x1, y0, y1 = bbox
    parts = []
    for f in paths:
        a = pd.read_csv(f, comment="#", sep=r"\s+", header=None, usecols=[2, 3, 4, 5],
                        engine="c").to_numpy(float)[::LVIS_STRIDE]
        if a.size == 0:
            continue
        _, yyyy, mmdd = f.name.split("_")[:3]
        day = pd.Timestamp(f"{yyyy[2:]}-{mmdd[:2]}-{mmdd[2:]}")
        x, y = to3031.transform(a[:, 1], a[:, 2])
        k = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & np.isfinite(a[:, 3])
        if k.any():
            parts.append(pd.DataFrame({"time": day + pd.to_timedelta(a[k, 0], unit="s"), "x": x[k], "y": y[k],
                                       "elevation": a[k, 3], "pass_id": f"{day:%Y%m%d}"}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def ctempo_granules(mlist) -> dict[tuple[int, int], list[Path]]:
    return {(y, m): sorted(CTEMPO_DIR.glob(f"CS_OFFL_SIR_TDP_LI_ANTARC_{y:04d}{m:02d}*.nc")) for y, m in mlist}


def _ctempo_one(args):
    path, bbox, ll_box, max_unc = args
    import netCDF4 as ncf
    from pyproj import Transformer
    with ncf.Dataset(str(path)) as f:
        v = f.variables
        lat = np.ma.filled(v["latitude"][:], np.nan).astype(float)
        lon = np.ma.filled(v["longitude"][:], np.nan).astype(float)
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        near = ((lat >= ll_box[1]) & (lat <= ll_box[3]) & (lon >= ll_box[0]) & (lon <= ll_box[2]))
        if not near.any():
            return None
        h = np.ma.filled(v["elevation"][:], np.nan).astype(float)[near]
        unc = np.ma.filled(v["uncertainty"][:], np.nan).astype(float)[near]
        t = np.ma.filled(v["time"][:], np.nan).astype(float)[near]
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True).transform(lon[near], lat[near])
    x0, x1, y0, y1 = bbox
    k = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & np.isfinite(h) & (unc <= max_unc)
    if not k.any():
        return None
    return pd.DataFrame({"time": np.datetime64("2000-01-01T00:00:00", "ns") + (t[k] * 1e9).astype("timedelta64[ns]"),
                         "x": x[k], "y": y[k], "elevation": h[k], "pass_id": Path(path).name[26:41]})


def read_ctempo(paths, bbox, max_unc: float, jobs: int = 16) -> pd.DataFrame:
    """CryoTEMPO-LI POCA points inside ``bbox`` with ``uncertainty <= max_unc``; ``pass_id`` = the granule."""
    from concurrent.futures import ProcessPoolExecutor
    from pyproj import Transformer
    to_ll = Transformer.from_crs("EPSG:3031", "EPSG:4326", always_xy=True)
    x0, x1, y0, y1 = bbox
    lon, lat = to_ll.transform([x0, x1, x1, x0], [y0, y0, y1, y1])
    ll_box = (min(lon) - 0.5, min(lat) - 0.2, max(lon) + 0.5, max(lat) + 0.2)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        parts = [d for d in ex.map(_ctempo_one, [(p, bbox, ll_box, max_unc) for p in paths], chunksize=16)
                 if d is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_month(source: str, ym, tiles, bbox, max_unc) -> pd.DataFrame:
    """One month of points in a common schema: time, x, y, elevation (ellipsoidal), pass_id."""
    if source == "eolis":
        return eolis.read_points(tiles.get(ym, []), bbox=bbox, max_uncertainty=max_unc)
    if source == "atm":
        return read_atm(tiles.get(ym, []), bbox)
    if source == "lvis":
        return read_lvis(tiles.get(ym, []), bbox)
    if source == "ctempo":
        return read_ctempo(tiles.get(ym, []), bbox, 3.0 if max_unc is None else max_unc)
    path = tiles.get(ym)
    if path is None or not Path(path).exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if df.empty:
        return df
    df = df.rename(columns={"h": "elevation"})
    df = df[np.isfinite(df.elevation) & (df.h_sigma <= (0.5 if max_unc is None else max_unc))]
    x0, x1, y0, y1 = bbox
    return df[(df.x >= x0) & (df.x < x1) & (df.y >= y0) & (df.y < y1)].reset_index(drop=True)


def tide_test(raw: xr.DataArray, pass_tide: pd.DataFrame, tag: str) -> None:
    """Regress each pass's offset against the DEM network on its mean tide + IBE.

    ``raw`` holds the passes with NOTHING applied but MDT and geoid (freeboard
    units, tide still in if the product carries it). The reference is the
    tilt-corrected DEM stack's robust per-pixel line, independent of the
    pass and tide-corrected, so a slope near 1 means the tide is in the
    altimetry and near 0 that it was already removed. (Referencing each pass
    to the per-cell median of the passes themselves is NOT independent: with
    a few repeats per cell the median absorbs the pass's own tide -- ICESat-2,
    the positive control, read 0.25 that way.)
    """
    from pig.run_melt import load_stack
    dem = load_stack(f"pig_stack_{RES}m_{tag}")
    _, diag = alt.reference_passes(raw, dem, min_shared=200)
    off = pd.Series(diag.offset.values, index=[str(d) for d in diag.dem_id.values]).dropna()
    per = pass_tide.join(off.rename("dep"), how="inner")
    for label, xcol in (("tide + IBE", per.tide + per.ibe), ("tide only", per.tide)):
        A = np.vstack([xcol.to_numpy(), np.ones(len(per))]).T
        coef, *_ = np.linalg.lstsq(A, per.dep.to_numpy(), rcond=None)
        resid = per.dep.to_numpy() - A @ coef
        se = np.sqrt(np.sum(resid ** 2) / max(len(per) - 2, 1) / np.sum((xcol - xcol.mean()) ** 2))
        print(f"  [tide-test] {len(per)} passes vs the DEM network: offset = {coef[0]:.2f} (± {se:.2f}) × "
              f"({label}) {coef[1]:+.2f}; corr {np.corrcoef(xcol, per.dep)[0, 1]:+.2f}", flush=True)
    print("  [tide-test] slope ≈ 1: tide still in the data -> apply it; slope ≈ 0: already removed -> --no-tide-ibe",
          flush=True)


def pair_test(h: xr.DataArray, tau: xr.DataArray, tide: xr.DataArray, gx, gy, *, max_days: float = 30.0,
              min_shared: int = 200, slow_myr: float = 500.0, n_boot: int = 300) -> None:
    """Crossover test: elevation difference vs tide difference between passes <= max_days apart.

    Over the cells two passes share on the slow deep shelf, the difference of
    their raw elevations equals the difference of their tides (+ IBE) if the
    product still carries them, and is independent of it if they were
    removed; geoid, MDT, reference-DEM errors and (on slow ice over a month)
    real change cancel in the difference. The slope's uncertainty comes from
    a bootstrap over passes (pairs that share a pass are not independent).
    """
    from pig.run_melt import load_velocity_on_grid
    vx, vy, _ = load_velocity_on_grid(h)
    spd = np.hypot(vx, vy)
    spd = (spd.mean("time") if "time" in spd.dims else spd).values
    X, Y = np.meshgrid(gx, gy)
    fw = alt.floating_weight_at(X.ravel(), Y.ravel(), gx, gy, config.BEDMACHINE_NC).reshape(X.shape)
    region = (spd < slow_myr) & (fw >= 0.99)
    H, T, TO = h.values, tau.values, tide.values
    t = h.time.values.astype("datetime64[s]").astype(float) / 86400.0
    cells = [np.flatnonzero(np.isfinite(H[k]) & region) for k in range(H.shape[0])]
    rows = []
    for a in range(H.shape[0]):
        for b in range(a + 1, H.shape[0]):
            if t[b] - t[a] > max_days:
                break
            c = np.intersect1d(cells[a], cells[b], assume_unique=True)
            if c.size < min_shared:
                continue
            Ha, Hb = H[a].ravel()[c], H[b].ravel()[c]
            rows.append((a, b, np.median(Ha - Hb), np.median(T[a].ravel()[c] - T[b].ravel()[c]),
                         np.median(TO[a].ravel()[c] - TO[b].ravel()[c])))
    if len(rows) < 20:
        print(f"  [pair-test] only {len(rows)} usable pairs -- inconclusive", flush=True)
        return
    r = np.array(rows)
    rng = np.random.default_rng(0)
    passes = np.unique(r[:, :2].astype(int))
    for label, col in (("tide + IBE", 3), ("tide only", 4)):
        def fit(sel):
            A = np.vstack([r[sel, col], np.ones(sel.sum())]).T
            return np.linalg.lstsq(A, r[sel, 2], rcond=None)[0]
        coef = fit(np.ones(len(r), bool))
        boots = []
        for _ in range(n_boot):
            keep = set(rng.choice(passes, passes.size, replace=True).tolist())
            sel = np.array([(int(i) in keep) and (int(j) in keep) for i, j in r[:, :2]])
            if sel.sum() > 10:
                boots.append(fit(sel)[0])
        print(f"  [pair-test] {len(r)} pairs over {passes.size} passes (<= {max_days:g} d apart, slow deep shelf): "
              f"Δh = {coef[0]:.2f} (± {np.std(boots):.2f}) × Δ({label}) {coef[1]:+.2f}; "
              f"corr {np.corrcoef(r[:, col], r[:, 2])[0, 1]:+.2f}", flush=True)
    print("  [pair-test] slope ≈ 1: the product still carries the tide -> apply it; ≈ 0: already removed", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("eolis", "is2", "is2grid", "atm", "lvis", "ctempo"), default="eolis")
    ap.add_argument("--start", default="2010-12")
    ap.add_argument("--end", default="2024-01")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--grid", default=None, help="stack file whose x/y grid to use (default: the tag's tilt-corrected "
                    "stack in the config window)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel FTP sessions")
    ap.add_argument("--max-uncertainty", type=float, default=None)
    ap.add_argument("--no-tide-ibe", action="store_true", help="the product already removes tide + IBE")
    ap.add_argument("--tide-test", action="store_true", help="run the tide-status regression and stop")
    ap.add_argument("--pair-test", action="store_true", help="run the crossover (pass-pair) tide test and stop")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--res", type=int, default=250, help="grid resolution (m) in the stack/graph file names")
    args = ap.parse_args()
    global RES
    RES = args.res
    t0 = time.time()

    gx, gy, grid_src = dem_grid(args.tag, args.grid)
    pad = 5_000.0
    bbox = (gx.min() - pad, gx.max() + pad, gy.min() - pad, gy.max() + pad)
    mlist = months(args.start, args.end)
    print(f"[alt/{args.source}] {len(mlist)} months {args.start}..{args.end}; grid {gy.size}x{gx.size} from "
          f"{grid_src.name}", flush=True)
    if args.source == "eolis":
        tiles = fetch_eolis(mlist, bbox, args.jobs)
        print(f"[alt/{args.source}] fetched {sum(len(v) for v in tiles.values())} tiles ({time.time() - t0:.0f}s)",
              flush=True)
    elif args.source == "atm":
        tiles = atm_granules(mlist)
        print(f"[alt/{args.source}] {sum(len(v) for v in tiles.values())} ILATM2 granules in the store", flush=True)
    elif args.source == "lvis":
        tiles = lvis_granules(mlist)
        print(f"[alt/{args.source}] {sum(len(v) for v in tiles.values())} ILVIS2 granules in the store", flush=True)
    elif args.source == "ctempo":
        tiles = ctempo_granules(mlist)
        print(f"[alt/{args.source}] {sum(len(v) for v in tiles.values())} CryoTEMPO-LI granules in the store "
              "(Antarctic-wide; most miss the grid)", flush=True)
    elif args.source == "is2grid":
        from shapely.geometry import box
        grid_box = box(gx.min() - 2000, gy.min() - 2000, gx.max() + 2000, gy.max() + 2000)
        tiles = fetch_is2(mlist, grid_box, IS2_GRID_DIR)
    else:
        tiles = fetch_is2(mlist, shelf_hull(gx, gy))
    if args.fetch_only:
        return 0

    stacks = []
    pass_tide = []
    taus, tides = [], []
    src = args.source.upper()
    for ym in mlist:
        pts = load_month(args.source, ym, tiles, bbox, args.max_uncertainty)
        if pts.empty:
            continue
        pts = alt.correct_tide_ibe(pts, grid_x=gx, grid_y=gy, bedmachine_path=config.BEDMACHINE_NC,
                                   climate_cache_path=config.ERA5_CACHE_NC, tide_model=config.TIDE_MODEL,
                                   tide_model_dir=config.TIDE_MODEL_DIR,
                                   apply=not (args.no_tide_ibe or args.tide_test or args.pair_test), verbose=True)
        if args.tide_test:
            deep = pts[(pts.float_w > 0.99) & pts.tide_valid]
            pt = deep.groupby("pass_id")[["tide", "ibe"]].mean()
            pt.index = [f"{src}_{p}" for p in pt.index]
            pass_tide.append(pt)
        stacks.append(alt.grid_passes(pts, gx, gy, source=src, min_cells=50 if args.source == "eolis" else 20))
        if args.pair_test:
            pts = pts.assign(tau=pts.tide + pts.ibe)
            taus.append(alt.grid_passes(pts, gx, gy, source=src, z="tau", verbose=False,
                                        min_cells=50 if args.source == "eolis" else 20))
            tides.append(alt.grid_passes(pts, gx, gy, source=src, z="tide", verbose=False,
                                         min_cells=50 if args.source == "eolis" else 20))
        print(f"  [{ym[0]}-{ym[1]:02d}] {stacks[-1].sizes['time']} passes  ({time.time() - t0:.0f}s)", flush=True)

    stack = xr.concat(stacks, dim="time").sortby("time")
    if args.pair_test:
        pair_test(stack, xr.concat(taus, dim="time").sortby("time"), xr.concat(tides, dim="time").sortby("time"), gx, gy)
        return 0
    print(f"[alt/{args.source}] {stack.sizes['time']} epochs; applying MDT and geoid (stage 5b/5c)...", flush=True)
    stack = apply_mdt_to_stack(stack, mdt_path=config.DTU22_MDT_XYZ, bedmachine_mask_path=config.BEDMACHINE_NC)
    stack = apply_geoid_to_stack(stack, bedmachine_path=config.BEDMACHINE_NC)
    if args.tide_test:
        tide_test(stack, pd.concat(pass_tide), args.tag)
        return 0
    stack.attrs.update(source={"eolis": "CryoTEMPO-EOLIS swath points, ANTICESHF",
                               "is2": "ICESat-2 ATL06-SR land-ice segments (SlideRule), floating-domain hull",
                               "is2grid": "ICESat-2 ATL06-SR land-ice segments (SlideRule), the whole grid",
                               "atm": "IceBridge ATM ILATM2 blocks, all swath segments, one epoch per flight day",
                               "lvis": "IceBridge LVIS ILVIS2 centroids, one epoch per flight day",
                               "ctempo": "CryoSat-2 POCA, CryoTEMPO Land Ice, one epoch per granule"}
                       [args.source],
                       tide_ibe="not applied (product)" if args.no_tide_ibe else "CATS2008 + ERA5 IBE per point",
                       grid_from=grid_src.name)
    sfx = "_notide" if args.no_tide_ibe else ""
    out = config.PROCESSED_DIR / f"pig_altstack_{RES}m_{args.tag}_{args.source}{sfx}_{args.start}_{args.end}.nc"
    save_stack(stack, out)
    print(f"wrote {out}  ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PIG_VELOCITY", "fused")
    raise SystemExit(main())
