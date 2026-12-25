"""CryoSat-2 land-ice points (CryoTEMPO) over every shelf of the program as one point store, for the strips' control.

``cache_control --source cryotempo`` opens every granule that passes a strip within half a year, and loads the velocity and bed
maps for each: about 30 s per strip. With this store it reads the points of the strip's box in one go::

    $PY -m shelves.store_cryotempo --workers 8 [--sector ase]

Reads the granules on disk (``shelves.config.CRYOTEMPO_GRANULES``), keeps the points of the region of :mod:`shelves.fetch_atl06`
(run that first), writes ``data/CS2/tempo_li_shelves/<month>.parquet``. Months in the store are kept; ``--rebuild`` writes them all
again (after ``shelves.fetch_cryotempo`` brought new granules), into a folder beside the old store that then takes its place.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import shutil
import sys

import numpy as np

from shelves import config
from shelves.registry import SHELVES
from stereo_melt.coregister.cache_cryotempo import build_point_store


class Region:
    """``region(x, y)``: is a point inside the region the point stores keep? Read from the 500 m mask of ``fetch_atl06``."""

    def __init__(self, path):
        with np.load(path) as z:
            self.keep, self.x0, self.y1 = z["keep"], float(z["x0"]), float(z["y1"])

    @property
    def bounds(self):
        return self.x0, self.y1 - 500 * self.keep.shape[0], self.x0 + 500 * self.keep.shape[1], self.y1

    def __call__(self, x, y):
        i, j = np.floor((self.y1 - y) / 500).astype(int), np.floor((x - self.x0) / 500).astype(int)
        k = (i >= 0) & (j >= 0) & (i < self.keep.shape[0]) & (j < self.keep.shape[1])
        k[k] = self.keep[i[k], j[k]]
        return k


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--sector", default="ase")
    a = ap.parse_args()
    P = next(config.paths(n) for n, s in SHELVES.items() if s.sector == a.sector)
    r, root = Region(P.atl06_store / "region_500m.npz"), P.cryotempo_store
    new = root.with_name(root.name + "_new") if a.rebuild and root.exists() else root
    build_point_store(config.CRYOTEMPO_GRANULES, config.CRYOTEMPO_INDEX, new, r, r.bounds, workers=a.workers)
    if new != root:
        root.rename(root.with_name(root.name + "_old"))
        new.rename(root)
        shutil.rmtree(root.with_name(root.name + "_old"))
    print("CRYOTEMPO_STORE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
