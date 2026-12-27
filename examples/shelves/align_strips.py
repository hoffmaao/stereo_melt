"""ASP alignment of a shelf's strips to their cached control, one era at a time.

Wraps :func:`stereo_melt.coregister.align_driver.run_align_strips_main` with the era's production flags
(:data:`shelves.config.ERAS`) and the shelf's catalog. Aligned DEMs, transforms and residuals go to
``<shelf>/data/ASP``; strips already aligned or quarantined there are skipped, so a rerun resumes. No strip starts
while the disk has less than ``config.MIN_FREE_GB`` free (exit code 2)::

    $PY -m shelves.align_strips --shelf thwaites --era preis2 --parallel 8

``--mosaic-dir`` swaps the rock-control tiles (to repeat another basin's alignment). Other flags are the library's.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import sys

from shelves import config
from stereo_melt.coregister import align_driver


def main() -> int:
    ap = config.shelf_arguments(align_driver._build_argparser(__doc__.splitlines()[0], "shelves", "cryotempo"))
    ap.add_argument("--era", choices=tuple(config.ERAS), required=True)
    ap.add_argument("--mosaic-dir", default=None)
    a = ap.parse_args()
    P, era = config.paths(a.shelf, a.root), config.ERAS[a.era]
    a.control, a.use_atm, a.use_lvis, a.start, a.end = era.control, era.airborne, era.airborne, era.start, era.end
    cat = P.catalog()
    wanted = set(cat.dem_id[cat.era == a.era])
    whole_era = not a.dem_id and a.limit is None
    a.dem_id = sorted(wanted & set(a.dem_id) if a.dem_id else wanted)
    if not a.dem_id:
        raise SystemExit(f"no {a.era} strip to align")
    R = config.recipe
    rc = align_driver.run_align_strips_main(
        basin="shelves", aoi_shp=P.aoi_shp, grounding_line_shp=R.GROUNDING_LINE_SHP, strips_dir=P.strips_dir,
        canonical_asp_root=P.asp_root, mosaic_dir=a.mosaic_dir or P.mosaic_dir, rock_shapefile=R.ROCK_POLYGONS_SHP,
        tide_model=R.TIDE_MODEL, start_time=era.start, end_time=era.end, args=a, min_free_gb=config.MIN_FREE_GB)
    if whole_era and rc != 2:
        (P.asp_root / f"align_done_{a.era}").touch()          # every strip of the era had its turn (shelves.strip_ledger)
    return rc


if __name__ == "__main__":
    sys.exit(main())
