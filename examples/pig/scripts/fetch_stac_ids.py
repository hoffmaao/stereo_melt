"""PIG: download PGC STAC strips over the stack AOI, optionally only the ids in a list, in parallel.

Lists the catalog over ``config.PIG_AOI_SHP`` (the full stack grid, not the shelf) for the window,
keeps the strips not on disk under either id form (``strip_pair_seg``), restricted to ``--dem-id``
when given, and downloads them with :func:`stereo_melt.io.rema.download_stac_strips` (DEM with its
bitmask applied + matchtag/bitmask/mdf/readme) into ``config.STRIPS_DIR``, ``--workers`` at a time.

Run (from ``examples/``)::

    $PY -m pig.scripts.fetch_stac_ids --dem-id @pig/scripts/ground_strips_216.txt --workers 4
    $PY -m pig.scripts.fetch_stac_ids --workers 4          # every AOI strip still missing
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fiona
from shapely.geometry import shape

from stereo_melt.io.rema import download_stac_strips, list_rema_strips_stac, strip_pair_seg

from pig import config


def _ids(spec: str) -> set:
    vals = Path(spec[1:]).read_text().split() if spec.startswith("@") else spec.split(",")
    return {strip_pair_seg(v) for v in vals} - {None}


def _worker(chunk):
    return download_stac_strips(chunk, config.STRIPS_DIR)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dem-id", default=None, help="ids (comma list or @FILE); default every missing AOI strip")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--min-km2", type=float, default=5.0, help="minimum AOI overlap (km2)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with fiona.open(config.PIG_AOI_SHP) as src:
        aoi = shape(next(iter(src))["geometry"])
    gdf = list_rema_strips_stac(aoi, a.start, a.end, min_overlap_km2=a.min_km2)
    with os.scandir(config.STRIPS_DIR) as it:
        have = {strip_pair_seg(e.name) for e in it if e.name.endswith(".tif") and not e.name.endswith(("_matchtag.tif", "_bitmask.tif"))} - {None}
    key = gdf.dem_id.map(strip_pair_seg)
    todo = gdf[~key.isin(have)]
    if a.dem_id:
        want = _ids(a.dem_id)
        listed = set(key) & want
        todo = todo[todo.dem_id.map(strip_pair_seg).isin(want)]
        print(f"--dem-id: {len(want)} ids, {len(listed)} found in the AOI listing, {len(want & have)} on disk already",
              flush=True)
        if len(listed) < len(want):
            print(f"  NOT in the AOI listing: {sorted(str(k) for k in want - listed)[:20]}", flush=True)
    print(f"STAC over the stack AOI [{a.start}, {a.end}], >= {a.min_km2:g} km2: {len(gdf)} strips; to download "
          f"{len(todo)}", flush=True)
    if a.dry_run or todo.empty:
        return 0
    chunks = [todo.iloc[i::a.workers] for i in range(a.workers) if len(todo.iloc[i::a.workers])]
    with ProcessPoolExecutor(len(chunks)) as ex:
        done = sum((list(r) for r in ex.map(_worker, chunks)), [])
    with os.scandir(config.STRIPS_DIR) as it:
        now = {strip_pair_seg(e.name) for e in it if e.name.endswith(".tif") and not e.name.endswith(("_matchtag.tif", "_bitmask.tif"))} - {None}
    miss = sorted(set(todo.dem_id.map(strip_pair_seg)) - now)
    print(f"downloaded {len(done)} strips; still missing {len(miss)}: {[str(m) for m in miss[:20]]}", flush=True)
    return int(bool(miss))


if __name__ == "__main__":
    raise SystemExit(main())
