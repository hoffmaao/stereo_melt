"""Altimetry passes as stack epochs on a shelf's DEM grid, one source per run.

Pine Island's stage (:mod:`pig.build_altimetry_stack`, whose readers are used as they are) for a registry shelf: each pass
becomes an epoch, corrected for the tide (CATS2008) and the inverse barometer (ERA5) at the points' own times (except the
sources of ``OWN_TIDE``, whose product has taken both out already), gridded by cell median, then given the strips' mean
dynamic topography and geoid. Sources: ``eolis`` (CryoSat-2 swath, fetched from
ESA into ``data/EOLIS``), ``ctempo`` (CryoTEMPO land-ice points), ``atm``, ``lvis`` (IceBridge lidars, read from the
workspace stores that ``shelves.cache_control`` fills), ``is2grid`` (ICESat-2 over the whole grid, from the store of
``shelves.fetch_atl06``), ``is2ground``
(the ICESat-2 points cached to align the strips, slow grounded ice only: :mod:`shelves.is2_control_points`) and ``glas``
(ICESat-1 of 2009 from the GLAH12 store, with the ocean tide the product removes put back)::

    $PY -m shelves.build_altimetry_stack --shelf thwaites --tag all --source ctempo --workers 4

Writes ``processed/<shelf>_altstack_<res>m_<tag>_<source>_<start>_<end>.nc`` on the grid of the tag's raw stack.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import xarray as xr

from pig import build_altimetry_stack as pig
from shelves import config
from stereo_melt import altimetry_stack as alt
from stereo_melt.io import atl06, eolis
from stereo_melt.io.esa_cs2_ftp import EsaCryoSatFtpClient
from stereo_melt.pipeline import apply_geoid_to_stack, apply_mdt_to_stack
from stereo_melt.stack import save_stack

# months each source can hold, and what PIG says of it in the product
SOURCES = {"eolis": ("2010-07", "2024-12", "CryoTEMPO-EOLIS swath points, ANTICESHF"),
           "ctempo": ("2010-07", "2024-12", "CryoSat-2 POCA, CryoTEMPO Land Ice, one epoch per granule"),
           "atm": ("2010-01", "2019-12", "IceBridge ATM ILATM2 blocks, all swath segments, one epoch per flight day"),
           "lvis": ("2010-01", "2019-12", "IceBridge LVIS ILVIS2 centroids, one epoch per flight day"),
           "is2grid": ("2018-10", "2024-12", "ICESat-2 ATL06 release 007 land-ice segments, quality summary 0, the whole grid"),
           "is2ground": ("2018-10", "2024-12", "ICESat-2 ATL06-SR points cached for the strips' alignment, slow grounded ice only"),
           "glas": ("2009-01", "2009-12", "ICESat-1 GLAH12 release 34, saturation-corrected, ocean tide put back, one epoch per crossing")}
# CryoTEMPO Land Ice comes with the ocean tide and the barometer taken out over floating ice. Taking ours out as well put the tide back in upside down: height differences between passes
# over one cell within 30 days, regressed on our tide: +0.06 +- 0.02 as the product gives them, -0.94 +- 0.02 with ours removed too (ICESat-1, tide put back: 0.99 +- 0.18; 24 Dec 2026).
OWN_TIDE = {"ctempo"}
MIN_CELLS = {"eolis": 50}                                     # cells a pass must fill (others: 20)


def fetch_eolis(months, bbox, jobs: int) -> dict:
    def one(ym):
        with EsaCryoSatFtpClient() as c:
            return ym, eolis.fetch_month(c, *ym, bbox, config.EOLIS_DIR)
    out = {}
    with ThreadPoolExecutor(jobs) as ex:
        for i, (ym, tiles) in enumerate(ex.map(one, months), start=1):
            out[ym] = tiles
            if i % 12 == 0 or i == len(months):
                print(f"  [fetch] {i}/{len(months)} months, {sum(map(len, out.values()))} tiles", flush=True)
    return out


def ctempo_near(months, bbox) -> dict:
    """Granules per month whose extent reaches ``bbox``, from the granule index."""
    from stereo_melt.coregister.cache_cryotempo import index_granule_bounds
    b = index_granule_bounds(config.CRYOTEMPO_GRANULES, config.CRYOTEMPO_INDEX)
    near = set(b.index[(b.x_max >= bbox[0]) & (b.x_min <= bbox[1]) & (b.y_max >= bbox[2]) & (b.y_min <= bbox[3])])
    return {ym: [p for p in g if p.name in near] for ym, g in pig.ctempo_granules(months).items()}


def crossings(t, gap_s: float = 100.0) -> np.ndarray:
    """Pass ids from the points' times alone: a new pass after ``gap_s`` without a point; named by its first second."""
    t = np.asarray(t, "datetime64[ns]")
    o = np.argsort(t, kind="stable")
    start = np.concatenate([[True], np.diff(t[o]) > np.timedelta64(int(gap_s * 1e9), "ns")])
    first = t[o][start][np.cumsum(start) - 1]
    out = np.empty(t.size, dtype=object)
    out[o] = pd.DatetimeIndex(first).strftime("%Y%m%dT%H%M%S").to_numpy()
    return out


def read_glas(paths, ym, bbox) -> pd.DataFrame:
    """GLAH12 shots inside ``bbox`` in one month (WGS84, saturation-corrected, the reader's quality gates), ocean tide put back:
    the strips and every other source get CATS2008 instead of the product's TPXO7.1."""
    import h5py

    from stereo_melt.io.altimetry import from_glah12
    x0, x1, y0, y1 = bbox
    parts = []
    for f in paths:
        d = from_glah12(f)
        t = np.asarray(d.t, "datetime64[ns]")
        k = (d.x >= x0) & (d.x < x1) & (d.y >= y0) & (d.y < y1) & ~np.isnat(t) & (t.astype("datetime64[M]") == np.datetime64(f"{ym[0]:04d}-{ym[1]:02d}"))
        if not k.any():
            continue
        with h5py.File(f, "r") as h:
            ts, oc = h["Data_40HZ/DS_UTCTime_40"][()], h["Data_40HZ/Geophysical/d_ocElv"][()]
        shot = np.datetime64("2000-01-01T12:00:00", "ns").astype("int64") + np.where(np.abs(ts) < 1e12, ts * 1e9, 0).astype("int64")
        o = np.argsort(shot)
        j = o[np.clip(np.searchsorted(shot[o], t[k].astype("int64") - 1000), 0, o.size - 1)]      # the reader rounds to ~0.2 microseconds
        if np.abs(shot[j] - t[k].astype("int64")).max() > 1000:
            raise ValueError(f"{f}: shot times of the reader and the file disagree")
        tide = np.where(np.isfinite(oc[j]) & (np.abs(oc[j]) < 10), oc[j], np.nan)
        parts.append(pd.DataFrame(dict(time=t[k], x=d.x[k], y=d.y[k], elevation=d.h[k] + np.nan_to_num(tide), tide_removed=tide)))
    if not parts:
        return pd.DataFrame()
    p = pd.concat(parts, ignore_index=True).sort_values("time", ignore_index=True)
    p["pass_id"] = crossings(p.time.values)
    return p


def read_atl06(store, ym, bbox) -> pd.DataFrame:
    """A month of ICESat-2 segments inside ``bbox`` from the sector's store, with PIG's limit on the segment's error (0.5 m)."""
    first = pd.Timestamp(*ym, 1)
    p = atl06.read_store(store, (bbox[0], bbox[2], bbox[1], bbox[3]), first, first + pd.offsets.MonthBegin(1) - pd.Timedelta("1ns"),
                         columns=["time", "x", "y", "h", "h_sigma", "rgt", "cycle", "gt", "pass_id"])
    return p[p.h_sigma <= 0.5].rename(columns={"h": "elevation"}).reset_index(drop=True)


def one_task(yms, *, source, files, bbox, gx, gy, era5):
    """The passes of the months ``yms`` on the grid, corrected together: the tide model loads twice a call, half a minute each time."""
    parts = []
    for ym in yms:
        f = files.get(ym)
        if source == "glas":
            pts = read_glas(f or [], ym, bbox)
        elif source == "is2grid":
            pts = read_atl06(f, ym, bbox) if f else pd.DataFrame()
        elif source == "is2ground":
            pts = pd.read_parquet(f) if f else pd.DataFrame()
        else:
            pts = pig.read_ctempo(f, bbox, 3.0, jobs=1) if source == "ctempo" and f else pig.load_month(source, ym, files, bbox, None)
        if not pts.empty:
            parts.append(pts)
    if not parts:
        return None
    pts = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    R = config.recipe
    if source not in OWN_TIDE:
        pts = alt.correct_tide_ibe(pts, grid_x=gx, grid_y=gy, bedmachine_path=R.BEDMACHINE_NC, climate_cache_path=era5,
                                   tide_model=R.TIDE_MODEL, tide_model_dir=R.TIDE_MODEL_DIR, spline_step_m=2000.0, apply=True, verbose=False)
    out = alt.grid_passes(pts, gx, gy, source=source.upper(), min_cells=MIN_CELLS.get(source, 20), verbose=False)
    return out if out.sizes["time"] else None                        # flights that only graze the shelf


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--source", choices=tuple(SOURCES), required=True)
    ap.add_argument("--tag", required=True, help="raw stack whose grid to use")
    ap.add_argument("--out-tag", default=None, help="tag of the output (default: --tag)")
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--start", default=None, help="first month (default: the source's)")
    ap.add_argument("--end", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=1, help="months a worker corrects together (12: far fewer loads of the tide model)")
    ap.add_argument("--fetch-only", action="store_true")
    a = ap.parse_args()
    P, t0, R = config.paths(a.shelf, a.root), time.time(), config.recipe
    start, end, label = SOURCES[a.source]
    start, end = a.start or start, a.end or end
    raw = P.stack(a.tag, a.res)
    with xr.open_dataset(raw) as ds:
        gx, gy = ds.x.values.astype(float), ds.y.values.astype(float)
    bbox = (gx.min() - 5e3, gx.max() + 5e3, gy.min() - 5e3, gy.max() + 5e3)
    months = pig.months(start, end)
    if a.source == "eolis":
        files = fetch_eolis(months, bbox, a.workers)
    elif a.source == "is2grid":
        files = {ym: P.atl06_store for ym in months if (P.atl06_store / "tiles" / f"{ym[0]:04d}-{ym[1]:02d}" / "granules.txt").exists()}
        if len(files) < len(months):
            raise SystemExit(f"{len(months) - len(files)} of {len(months)} months are not in {P.atl06_store}: run shelves.fetch_atl06 first")
    elif a.source == "is2ground":
        files = {ym: g for ym in months if (g := P.data / "IS2_control" / f"{ym[0]:04d}-{ym[1]:02d}.parquet").exists()}
    elif a.source == "glas":
        from stereo_melt.coregister.cache_glas import build_granule_index
        store = config.recipe.DATA_DIR / "GLAS" / "granules"
        g = build_granule_index(store)
        files = {ym: [store / n for n in g.name[(g.t0 < pd.Timestamp(*ym, 1) + pd.offsets.MonthBegin(1)) & (g.t1 >= pd.Timestamp(*ym, 1))]] for ym in months}
    else:
        files = {"atm": pig.atm_granules, "lvis": pig.lvis_granules}[a.source](months) if a.source != "ctempo" else ctempo_near(months, bbox)
    print(f"[{P.shelf.title} {a.source}] {len(months)} months {start}..{end}, "
          f"{sum(len(f) if isinstance(f, list) else 1 for f in files.values())} files ({time.time() - t0:.0f} s)", flush=True)
    if a.fetch_only:
        return 0
    work = partial(one_task, source=a.source, files=files, bbox=bbox, gx=gx, gy=gy, era5=P.era5_nc)
    parts = []
    with ProcessPoolExecutor(a.workers, mp_context=config.FRESH) as ex:
        for i, s in enumerate(ex.map(work, [months[k:k + a.chunk] for k in range(0, len(months), a.chunk)]), start=1):
            parts += [s] if s is not None else []
            n = min(i * a.chunk, len(months))
            if n % 12 == 0 or n == len(months):
                print(f"  {n}/{len(months)} months, {sum(p.sizes['time'] for p in parts)} passes ({time.time() - t0:.0f} s)", flush=True)
    parts = [p.assign_coords({c: p[c].astype(object) for c in p.coords if p[c].dtype.kind == "U"}) for p in parts if p.sizes["time"]]
    if not parts:
        raise SystemExit(f"no {a.source} pass fills {MIN_CELLS.get(a.source, 20)} cells of the grid")
    stack = xr.concat(parts, dim="time").sortby("time")
    if P.shelf.mdt:
        stack = apply_mdt_to_stack(stack, mdt_path=R.DTU22_MDT_XYZ, bedmachine_mask_path=R.BEDMACHINE_NC)
    stack = apply_geoid_to_stack(stack, bedmachine_path=R.BEDMACHINE_NC)
    stack.attrs.update(source=label, tide_ibe="the product's own" if a.source in OWN_TIDE else "CATS2008 + ERA5 IBE per point", grid_from=raw.name)
    out = P.stack(f"{a.out_tag or a.tag}_{a.source}", a.res, "altstack", f"{start}_{end}")
    save_stack(stack, out)
    print(f"wrote {out}: {stack.sizes['time']} epochs, {pd.Timestamp(stack.time.values[0]):%Y-%m-%d} to "
          f"{pd.Timestamp(stack.time.values[-1]):%Y-%m-%d} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
