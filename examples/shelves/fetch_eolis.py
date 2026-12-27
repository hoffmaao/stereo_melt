"""CryoSat-2 swath tiles (CryoTEMPO-EOLIS, 100 km, one file a month) of several shelves at once, into the store that ``build_altimetry_stack --source eolis`` reads.

    $PY -m shelves.fetch_eolis getz cosgrove abbot venable stange bach george_vi wilkins --leave thwaites dotson_crosson --workers 6

``--leave``: shelves whose tiles another process is fetching (two at one file would spoil it). What is on disk is skipped. Last line: EOLIS_DONE.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from pig.build_altimetry_stack import months
from shelves import config, registry
from shelves.build_altimetry_stack import SOURCES
from stereo_melt.io import eolis
from stereo_melt.io.esa_cs2_ftp import EsaCryoSatFtpClient


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shelves", nargs="+", choices=tuple(registry.SHELVES))
    ap.add_argument("--leave", nargs="*", default=[], choices=tuple(registry.SHELVES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--months", nargs=2, default=SOURCES["eolis"][:2], metavar=("FIRST", "LAST"), help="YYYY-MM; two runs side by side need months of their own")
    a = ap.parse_args()

    def box(s):
        b = registry.get(s).aoi().bounds
        return b[0] - 6e3, b[2] + 6e3, b[1] - 6e3, b[3] + 6e3                 # build_altimetry_stack: the grid and 5 km
    want, leave, t0 = [box(s) for s in a.shelves], [box(s) for s in a.leave], time.time()

    def one(ym):
        root, out = f"{eolis.ROOT}/{ym[0]:04d}/{ym[1]:02d}/ANTICESHF", config.EOLIS_DIR / f"{ym[0]:04d}" / f"{ym[1]:02d}"
        with EsaCryoSatFtpClient() as c:
            names = c.list_names(root)
            need = {n for b in want for n in eolis.tiles_for_bbox(names, *b)} - {n for b in leave for n in eolis.tiles_for_bbox(names, *b)}
            return len(need), sum(c.download(f"{root}/{n}", out / n) for n in sorted(need))

    todo, tiles, size = months(*a.months), 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (n, b) in enumerate(ex.map(one, todo), start=1):
            tiles, size = tiles + n, size + b
            if i % 6 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} months, {tiles} tiles, {size / 1e9:.1f} GB fetched ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print("EOLIS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
