"""Radar-sounder thickness picks over a shelf from Open Polar Radar, for the epoch graph's thickness nodes.

Pine Island's pull (:mod:`pig.fetch_opr_radar`) for a registry shelf: every OPR frame over the AOI's floating ice (+ 2 km)
in the window, its quality-screened picks (``CSARP_layer`` where the csv export lacks the frame), from the public
CReSIS server into the shared ``data/OPR`` store::

    $PY -m shelves.fetch_opr_radar --shelf thwaites

Writes ``<shelf>/data/opr_picks.parquet`` and ``opr_frames.parquet``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys

import pandas as pd

from pig.fetch_strips import floating_part
from shelves import config
from stereo_melt.io import opr

STORE = config.recipe.DATA_DIR / "OPR"


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    shelf = floating_part(P.shelf.aoi()).buffer(2000.0)
    cols = opr.list_collections("south")
    year = cols.collection.str.slice(0, 4).astype(int)
    cols = cols[(year >= int(config.START_TIME[:4])) & (year < int(config.END_TIME[:4]))]
    frames = opr.frames_over(shelf, opr.fetch_catalogs(cols, STORE / "catalog"), config.START_TIME, config.END_TIME)
    if frames is None:
        print(f"{P.shelf.title}: no radar frame crosses the shelf")
        return 0
    frames.drop(columns=["geometry"]).to_parquet(P.data / "opr_frames.parquet")
    csv = opr.fetch_picks(frames, STORE / "csv_good")
    have = {p.name[:len("Data_YYYYMMDD_SS_FFF")] for p in csv}
    tags = [opr.frame_tag(d, s, f) for d, s, f in zip(frames.date, frames["opr:segment"], frames["opr:frame"])]
    layers = opr.fetch_layers(frames[[t not in have for t in tags]], STORE / "layer")
    picks = pd.concat([opr.read_picks(csv, polygon=shelf), opr.read_layers(layers, polygon=shelf)], ignore_index=True)
    picks.to_parquet(P.data / "opr_picks.parquet")
    print(picks.groupby(["collection", "product"]).agg(points=("thickness", "size"), first=("time", "min"),
                                                       median_m=("thickness", "median")).to_string())
    print(f"{P.shelf.title}: {len(frames)} frames, {len(picks)} picks -> {P.data / 'opr_picks.parquet'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
