"""PIG: date a raw strip stack at the strips' acquisition times (2026-10-31).

``build_stack`` dated strips at 00:00 UTC of their file-name date until 2026-10-31; it now reads each strip's
acquisition time from its PGC metadata file (:func:`stereo_melt.io.strip.acquisition_times`). A raw stack holds
nothing but the reprojected DEMs, so an existing one is brought up to date by rewriting its ``time`` coordinate
(and re-sorting) instead of re-reprojecting 17 h of strips. The old file is kept as ``<tag>_filedate``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_END_TIME=2025-01-01 $PY -u -m pig.scripts.restamp_stack_times --tag is2ctempo_all4
"""
from __future__ import annotations

import argparse
import time

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import pandas as pd

from pig import config
from stereo_melt.io.strip import acquisition_times
from stereo_melt.stack import load_stack, save_stack

W = f"{config.START_TIME}_{config.END_TIME}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--res", type=int, default=250)
    a = ap.parse_args()
    t0 = time.time()
    src = config.PROCESSED_DIR / f"pig_stack_{a.res}m_{a.tag}_{W}.nc"
    keep = config.PROCESSED_DIR / f"pig_stack_{a.res}m_{a.tag}_filedate_{W}.nc"
    st = load_stack(src)
    old = pd.to_datetime(st.time.values)
    if (old != old.normalize()).any():
        raise SystemExit(f"{src.name} already carries times of day; nothing to do")
    times = acquisition_times([str(d) for d in st.dem_id.values], config.STRIPS_DIR)
    new = pd.DatetimeIndex(times)
    same_day = (new.normalize() == old.normalize()).mean()
    print(f"{len(new)} epochs: acquisition minus file-name date median "
          f"{np.median((new - old).total_seconds()) / 3600:.1f} h; {same_day:.1%} on the file-name date "
          f"(the rest are cross-date stereo pairs, dated at the pair's midpoint)", flush=True)
    st = st.assign_coords(time=("time", new.to_numpy())).sortby("time")
    st.attrs["time_source"] = "acquisition time from the PGC strip metadata (avgAcqTime1/2 midpoint)"
    print("loading ...", flush=True)
    st.load()
    src.rename(keep)
    save_stack(st, src)
    print(f"wrote {src} (old file kept as {keep.name}; {time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
