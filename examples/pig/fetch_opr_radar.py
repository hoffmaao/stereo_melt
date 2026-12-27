"""PIG: Open Polar Radar sounder picks over the floating shelf (``stereo_melt.io.opr``).

Finds every OPR frame whose track crosses the AOI's floating part in the window
(the OPR STAC catalog, public), downloads its quality-screened ``csv_good`` picks
from the CReSIS data server (public HTTPS, no VPN) -- or, for frames picked after
the csv export (all of 2018 over the shelf), the ``CSARP_layer`` file -- and writes
the points inside the shelf to ``data/OPR/pig_shelf_picks.parquet`` (time, x, y,
surface and base elevation WGS84, thickness, quality, frame, campaign, product)
with the frame inventory next to it. An explicit cache pull, run once::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -u -m pig.fetch_opr_radar
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, f"{_REPO}/examples")
sys.path.insert(0, f"{_REPO}/src")

from stereo_melt import envsetup  # noqa: F401,E402

import fiona  # noqa: E402
import pandas as pd  # noqa: E402
from shapely.geometry import shape  # noqa: E402

from pig import config  # noqa: E402
from pig.fetch_strips import floating_part  # noqa: E402
from stereo_melt.io import opr  # noqa: E402

OUT = config.DATA_DIR / "OPR"
END = os.environ.get("PIG_OPR_END", "2025-01-01")          # radar past END_TIME is kept, flagged by time


def main() -> int:
    with fiona.open(str(config.PIG_AOI_SHP)) as src:
        aoi = shape(next(iter(src))["geometry"])
    shelf = floating_part(aoi).buffer(2000.0)               # a margin across the grounding line
    cols = opr.list_collections("south")
    years = cols.collection.str.slice(0, 4).astype(int)
    cols = cols[(years >= int(config.START_TIME[:4])) & (years < int(END[:4]))]
    print(f"OPR: {len(cols)} southern campaigns in {config.START_TIME[:4]}..{int(END[:4]) - 1}", flush=True)
    files = opr.fetch_catalogs(cols, OUT / "catalog")
    frames = opr.frames_over(shelf, files, config.START_TIME, END)
    if frames is None:
        print("no OPR frame crosses the shelf")
        return 0
    inv = frames.groupby("collection").agg(frames=("id", "size"), km=("km_inside", "sum"),
                                           first=("date", "min"), last=("date", "max"),
                                           flights=("opr:date", "nunique"))
    print(inv.round(0).to_string(), flush=True)
    frames.drop(columns=["geometry"]).to_parquet(OUT / "pig_shelf_frames.parquet")
    paths = opr.fetch_picks(frames, OUT / "csv_good")
    have = {p.name[:len("Data_YYYYMMDD_SS_FFF")] for p in paths}
    tags = [opr.frame_tag(d, s, f) for d, s, f in zip(frames.date, frames["opr:segment"], frames["opr:frame"])]
    rest = frames[[t not in have for t in tags]]
    layers = opr.fetch_layers(rest, OUT / "layer")
    picks = pd.concat([opr.read_picks(paths, polygon=shelf), opr.read_layers(layers, polygon=shelf)],
                      ignore_index=True)
    picks.to_parquet(OUT / "pig_shelf_picks.parquet")
    by = picks.groupby(["collection", "product"]).agg(points=("thickness", "size"), first=("time", "min"),
                                                      thickness_median=("thickness", "median"))
    print(by.to_string(), flush=True)
    print(f"wrote {OUT / 'pig_shelf_picks.parquet'}: {len(picks)} picks", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
