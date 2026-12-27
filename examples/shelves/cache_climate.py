"""Hourly ERA5 surface pressure at a shelf's centroid over the window, for the inverse-barometer correction.

Same call as ``pig.cache_climate``: one point series for the whole AOI, pulled once from the Climate Data Store into
``<shelf>/data/climate`` and read from disk by every later stage::

    $PY -m shelves.cache_climate --shelf thwaites
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
from types import SimpleNamespace

from shelves import config
from stereo_melt.pipeline import populate_climate_cache


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    populate_climate_cache(SimpleNamespace(SHELF=P.shelf.title, START_TIME=P.shelf.window[0], END_TIME=P.shelf.window[1],
                                           SHELF_AOI_SHP=P.aoi_shp, ERA5_CACHE_NC=P.era5_nc), overwrite=a.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
