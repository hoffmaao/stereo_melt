"""Download every PGC STAC strip over a shelf's outline + buffer that is not on disk yet.

Lists the catalog over the shelf AOI (:meth:`shelves.registry.Shelf.aoi`) for the window, writes the listing to
``<shelf>/strips_catalog.csv`` (the ledger's universe), keeps the strips not on disk under either id form
(``strip_pair_seg``) and downloads them into the shelf's strip folder (``Shelf.strips_dir``), which all shelves of one pixel
size share: the 2 m strips (:func:`stereo_melt.io.rema.download_stac_strips`) or, by default, the 16 m versions inside PGC's
files (:func:`stereo_melt.io.rema.fetch_strip_overview`), bitmask applied, with matchtag, bitmask and the times file::

    $PY -m shelves.fetch_strips --shelf thwaites --workers 8 [--dry-run]
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

from shelves import config
from shelves.registry import START_TIME, get
from stereo_melt.io.rema import download_stac_strips, fetch_strip_overview, list_rema_strips_stac, strip_pair_seg


def on_disk(folder) -> set:
    with os.scandir(folder) as it:
        return {strip_pair_seg(e.name) for e in it
                if e.name.endswith(".tif") and not e.name.endswith(("_matchtag.tif", "_bitmask.tif"))} - {None}


def _fetch(job):
    row, folder, res = job
    if res == 2:
        return row.dem_id, "" if download_stac_strips(row.to_frame().T, folder) else "failed"
    for wait in (5, 60, None):
        try:
            fetch_strip_overview(row, folder, res)
            return row.dem_id, ""
        except Exception as exc:  # noqa: BLE001 - one bad strip must not stop the fetch
            if wait is None:
                return row.dem_id, f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(wait)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shelf", required=True)
    ap.add_argument("--start", default=START_TIME)
    ap.add_argument("--end", default="2024-12-31", help="last acquisition date (inclusive)")
    ap.add_argument("--min-km2", type=float, default=5.0, help="minimum AOI overlap (km2)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    shelf = get(a.shelf)
    folder, res = shelf.strips_dir, shelf.strip_res
    for d in (shelf.root, folder):
        d.mkdir(parents=True, exist_ok=True)
    gdf = list_rema_strips_stac(shelf.aoi(), a.start, a.end, min_overlap_km2=a.min_km2, timeout=300)
    gdf.drop(columns="geometry").to_csv(shelf.root / "strips_catalog.csv", index=False)
    have = on_disk(folder)
    todo = gdf[~gdf.dem_id.map(strip_pair_seg).isin(have)]
    print(f"{shelf.title}: STAC over the outline + {shelf.buffer_km:g} km [{a.start}, {a.end}], >= {a.min_km2:g} km2: "
          f"{len(gdf)} strips ({len(gdf) - len(todo)} on disk at {res} m); to download {len(todo)}", flush=True)
    if a.dry_run or todo.empty:
        return 0
    t0, failed = time.time(), []
    jobs = [(r, folder, res) for _, r in todo.drop(columns="geometry").iterrows()]
    with ProcessPoolExecutor(a.workers, mp_context=config.FRESH) as ex:
        for i in range(0, len(jobs), 100):                    # in batches, so the disk floor is checked on the way
            free = shutil.disk_usage(folder).free / 1e9
            if free < config.MIN_FREE_GB:
                print(f"STOP: {free:.0f} GB free, below {config.MIN_FREE_GB:.0f}; {len(jobs) - i} strips left", flush=True)
                return 2
            for d, err in ex.map(_fetch, jobs[i:i + 100]):
                if err:
                    failed.append(d)
                    print(f"  FAILED {d}: {err}", flush=True)
            n = min(i + 100, len(jobs))
            print(f"  {n}/{len(jobs)} strips ({time.time() - t0:.0f} s, {len(failed)} failed)", flush=True)
    miss = sorted(set(todo.dem_id.map(strip_pair_seg)) - on_disk(folder))
    print(f"downloaded {len(jobs) - len(failed)} strips; still missing {len(miss)}: {[str(m) for m in miss[:20]]}", flush=True)
    return int(bool(miss))


if __name__ == "__main__":
    raise SystemExit(main())
