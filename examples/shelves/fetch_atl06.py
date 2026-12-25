"""ICESat-2 land-ice heights over every shelf of the program, once, into the point store the shelves share.

Lists NASA's ATL06 granules over the shelves' outlines + buffer (:mod:`stereo_melt.io.atl06`), downloads each once with the
Earthdata login of ``~/.netrc``, keeps the segments over the shelves (outline + buffer, and the Pine Island stack) and those on
grounded ice up to 120 km around them (strips reach that far inland for control), and deletes the file. Then sorts the months
into tiles for reading. Takes the place of the SlideRule queries of ``cache_control --source is2`` and of the ``is2grid`` epochs::

    $PY -m shelves.fetch_atl06 --workers 4                       # every shelf, in the registry's order
    $PY -m shelves.fetch_atl06 --shelves thwaites dotson_crosson
    $PY -m shelves.fetch_atl06 --sector ross_j9                  # another sector, its own store

Resumable: granules in the store are skipped. Stops below ``config.MIN_FREE_GB`` free (exit code 2). About 12,100 granules,
430 GB of downloads and some 30 GB kept for the Amundsen and Bellingshausen shelves.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from shelves import config
from shelves.registry import SHELVES
from stereo_melt.io import atl06

WINDOW = ("2018-10-01", "2024-12-31")
GROUNDED_REACH = 120e3                                        # m around an outline, grounded ice only
PINE_ISLAND = (-1717500.0, -363250.0, -1537000.0, -142000.0)  # its stack, for comparison with the SlideRule segments there
_mask = None                                                  # one per worker


def region(names) -> dict:
    """Where segments are kept, on BedMachine's 500 m cells: ``keep, x0, y1`` (north-up)."""
    import geopandas as gpd
    import xarray as xr
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import box
    outline = {n: SHELVES[n].outline() for n in names}
    near = [SHELVES[n].aoi() for n in names]
    if "thwaites" in names:
        near.append(box(*PINE_ISLAND))
    far = [o.buffer(GROUNDED_REACH) for o in outline.values()]
    x0, y0, x1, y1 = gpd.GeoSeries(far + near).total_bounds
    with xr.open_dataset(config.recipe.BEDMACHINE_NC) as b:
        m = b.mask.sel(x=slice(x0, x1), y=slice(y1, y0)).load()
    tr = from_origin(float(m.x[0]) - 250, float(m.y[0]) + 250, 500, 500)
    burn = [rasterize([(p, 1) for p in ps], m.shape, transform=tr, all_touched=True).astype(bool) for ps in (near, far)]
    return dict(keep=burn[0] | (burn[1] & np.isin(m.values, (1, 2))), x0=tr.c, y1=tr.f)


def _start(path) -> None:
    global _mask, _session, _store
    import requests
    _mask, _session, _store = dict(np.load(path)), requests.Session(), path.parent


def _inside(x, y):
    i, j = np.floor((_mask["y1"] - y) / 500).astype(int), np.floor((x - _mask["x0"]) / 500).astype(int)
    k = (i >= 0) & (j >= 0) & (i < _mask["keep"].shape[0]) & (j < _mask["keep"].shape[1])
    k[k] = _mask["keep"][i[k], j[k]]
    return k


def _fetch(job):
    for wait in (5, 30, 120, None):
        try:
            return *job, atl06.fetch_to_store(*job, _store, _inside, session=_session), ""
        except Exception as exc:  # noqa: BLE001 - a dropped connection must not stop the rest
            if wait is None:
                return *job, 0, f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(wait)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sector", default="ase", choices=sorted({s.sector for s in SHELVES.values()}))
    ap.add_argument("--shelves", nargs="+", default=None, choices=tuple(SHELVES), help="default: every shelf of the sector")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tile-only", action="store_true", help="only bring the tiles up to date")
    a = ap.parse_args()
    everything = [n for n, s in SHELVES.items() if s.sector == a.sector]
    a.shelves = a.shelves or everything
    STORE = config.paths(everything[0]).atl06_store
    REGION = STORE / "region_500m.npz"
    STORE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not a.tile_only:
        if not REGION.exists():
            r = region(everything)
            np.savez_compressed(REGION, **r)
            print(f"region kept: {r['keep'].sum() * 0.25:,.0f} km2 ({time.time() - t0:.0f} s)", flush=True)
        lists = []
        for n in a.shelves:
            g = atl06.list_granules(SHELVES[n].aoi(), *WINDOW)
            lists.append(g.assign(shelf=n))
            print(f"{SHELVES[n].title}: {len(g)} granules, {g.mb.sum() / 1e3:.0f} GB", flush=True)
        g = pd.concat(lists).drop_duplicates("granule").reset_index(drop=True)
        g.to_csv(STORE / "granules.csv", index=False)
        todo = g[[not atl06.store_file(STORE, n).exists() for n in g.granule]][: a.limit]
        print(f"{len(g)} granules in all, {len(todo)} to fetch, {todo.mb.sum() / 1e3:.0f} GB", flush=True)
        size, n, mb, kept, failed, t1 = todo.set_index("granule").mb.to_dict(), 0, 0.0, 0, [], time.time()
        with ProcessPoolExecutor(a.workers, mp_context=config.FRESH, initializer=_start, initargs=(REGION,)) as ex:
            for i in range(0, len(todo), 200):
                free = shutil.disk_usage(STORE).free / 1e9
                if free < config.MIN_FREE_GB:
                    print(f"STOP: {free:.0f} GB free, below {config.MIN_FREE_GB:.0f}", flush=True)
                    return 2
                part = todo.iloc[i:i + 200]
                for f in as_completed([ex.submit(_fetch, (r.granule, r.url)) for r in part.itertuples()]):
                    name, _, k, err = f.result()
                    n, mb, kept = n + 1, mb + size[name], kept + max(k, 0)
                    if err:
                        failed.append(name)
                        print(f"  FAILED {name}: {err}", flush=True)
                s = time.time() - t1
                print(f"  {n}/{len(todo)} granules ({part.shelf.iloc[-1]}), {mb / 1e3:.1f} GB at {mb / s:.0f} MB/s, {kept / 1e6:.1f} million segments kept, "
                      f"{len(failed)} failed, about {(len(todo) - n) * s / max(n, 1) / 3600:.1f} h left", flush=True)
        if failed:
            print(f"{len(failed)} granules failed; run the same line again for them", flush=True)
    months = sorted(p.name for p in (STORE / "granules").iterdir())
    with ProcessPoolExecutor(min(a.workers, 4), mp_context=config.FRESH) as ex:
        for m, k in zip(months, ex.map(atl06.tile_month, [STORE] * len(months), months)):
            if k:
                print(f"  tiles {m}: {k:,} segments", flush=True)
    print(f"ATL06_DONE ({(time.time() - t0) / 60:.0f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
