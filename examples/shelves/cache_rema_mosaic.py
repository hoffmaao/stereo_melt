"""REMA v2 32 m mosaic tiles over a shelf's AOI, the source of the rock-outcrop control heights.

Tiles land in ``<shelf>/data/rema_mosaic``; one that the workspace already holds (``data/REMA/mosaic``) is linked, not
downloaded. Each shelf keeps its own folder because the alignment reads every tile it finds there::

    $PY -m shelves.cache_rema_mosaic --shelf thwaites
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import os

from shelves import config
from stereo_melt.io.rema import download_tiles, list_rema_v2_tiles


def main() -> int:
    a = config.shelf_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)).parse_args()
    P = config.paths(a.shelf, a.root)
    tiles = list_rema_v2_tiles(P.shelf.aoi(), config.recipe.MOSAIC_INDEX_SHP, prefix="rema/mosaics/v2.0/32m")
    if not tiles:
        raise SystemExit(f"no REMA mosaic tile intersects the {P.shelf.title} AOI")
    todo = []
    for t in tiles:
        name = os.path.basename(str(t))
        out, shared = P.mosaic_dir / name, config.recipe.MOSAIC_DIR / name
        if out.exists():
            continue
        if shared.exists():
            out.symlink_to(shared)
        else:
            todo.append(t)
    print(f"{P.shelf.title}: {len(tiles)} mosaic tiles over the AOI, {len(todo)} to download", flush=True)
    if todo:
        download_tiles(todo, str(P.mosaic_dir))
    got = sorted(p.name for p in P.mosaic_dir.glob("*_dem.tif"))
    print(f"{len(got)} tiles in {P.mosaic_dir}: {', '.join(g[:5] for g in got)}", flush=True)
    return int(len(got) < len(tiles))


if __name__ == "__main__":
    raise SystemExit(main())
