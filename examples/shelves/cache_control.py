"""Control caches of a shelf's strips: ICESat-2, CryoTEMPO, ATM or LVIS points within reach of each strip's date.

One wrapper over the library's four cache drivers (``stereo_melt.coregister.cache_{icesat2,cryotempo,airborne}``) with
Pine Island's filter constants. Strips come from the shelf's catalog, restricted to the eras whose alignment reads the
source (:data:`shelves.config.ERAS`). Output: ``<shelf>/data/ASP/{icesat2,cryotempo,atm,lvis}_data``; cached strips are
skipped, so a rerun resumes. Granules go to the workspace-wide stores under ``data/``::

    $PY -m shelves.cache_control --shelf thwaites --source cryotempo --prefetch-only     # granules + extent index, once
    $PY -m shelves.cache_control --shelf thwaites --source cryotempo --no-prefetch --lane 0/2
    $PY -m shelves.cache_control --shelf thwaites --source is2 --lane 0/2                # from the store of shelves.fetch_atl06

The library's own flags (``--dem-id``, ``--limit``, ``--overwrite``, ``--workers`` ...) pass through.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys

from shelves import config
from stereo_melt.coregister import cache_airborne, cache_cryotempo, cache_icesat2

LIBRARY = {"is2": cache_icesat2, "cryotempo": cache_cryotempo, "atm": cache_airborne, "lvis": cache_airborne}


def main() -> int:
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--source", choices=tuple(LIBRARY), required=True)
    source = first.parse_known_args()[0].source
    ap = config.shelf_arguments(LIBRARY[source]._build_argparser(__doc__.splitlines()[0]))
    ap.add_argument("--source", choices=tuple(LIBRARY), required=True)
    ap.add_argument("--era", choices=tuple(config.ERAS), action="append", help="only strips of these eras (repeatable)")
    ap.add_argument("--lane", default=None, metavar="I/N", help="every N-th strip starting at I")
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    eras = [e for e in config.ERAS.values() if source in e.sources()]
    if a.dem_id is None:
        cat = P.catalog()
        a.dem_id = cat.dem_id[cat.era.isin([k for k in a.era or config.ERAS if source in config.ERAS[k].sources()])]
    a.dem_id = config.select(a.dem_id, a.lane)
    print(f"{P.shelf.title}: {source} control for {len(a.dem_id)} strips" + (f" (lane {a.lane})" if a.lane else ""), flush=True)
    R = config.recipe
    common = dict(aoi_polygon=P.shelf.aoi(), strips_dir=P.strips_dir, bedmachine_path=R.BEDMACHINE_NC,
                  velocity_path=R.MEASURES_PHASE_NC, start_time=min(e.start for e in eras),
                  end_time=max(e.end for e in eras), args=a)
    if source == "is2":
        return cache_icesat2.run_cache_icesat2_main(
            grounding_line_shp=R.GROUNDING_LINE_SHP, cache_dir=P.asp_root / "icesat2_data",
            time_window_days=R.IS2_TIME_WINDOW_DAYS, displacement_budget_m=R.IS2_DISPLACEMENT_BUDGET_M,
            max_speed_myr=R.IS2_MAX_SPEED_MYR, store=P.atl06_store if (P.atl06_store / "tiles").exists() else None, **common)
    if source == "cryotempo":
        return cache_cryotempo.run_cache_cryotempo_main(
            cache_dir=P.asp_root / "cryotempo_data", granule_dir=config.CRYOTEMPO_GRANULES, hdr_dir=config.CS2_HDRS,
            time_window_days=R.CRYOTEMPO_TIME_WINDOW_DAYS, displacement_budget_m=R.CRYOTEMPO_DISPLACEMENT_BUDGET_M,
            granule_index=config.CRYOTEMPO_INDEX, store=P.cryotempo_store if P.cryotempo_store.exists() else None, **common)
    return cache_airborne.run_cache_airborne_main(
        source=source, cache_dir=P.asp_root / f"{source}_data", granule_dir=config.AIRBORNE_GRANULES[source], **common)


if __name__ == "__main__":
    sys.exit(main())
