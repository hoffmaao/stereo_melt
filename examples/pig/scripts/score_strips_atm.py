"""PIG: strips near an IceBridge flight vs the ATM lidar freeboard on the shelf.

The reference is the ATM nadir block nearest each OPR radar pick (same pass) with
tide, IBE, MDT and geoid applied at the pick -- ``pig.compare_radar_thickness``'s
(C) freeboard, read back from its parquet (``fb = H_hydro_C / r + d_prior``). Every
strip within ``--max-days`` of a pick is sampled at the picks' 250 m cells. A strip
whose median is metres off carries a datum error over the shelf that neither the
control-residual QC nor the static-domain tilt can see: their control sits on
grounded ice, often in one corner of the strip. Picks are restricted to the
window-minimum shelf extent (``--all-floating`` keeps the calved sector, where a
strip after a calving sees water under an ATM point that saw ice).

Writes ``results/pig_strips_vs_atm_<tag>.csv``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.scripts.score_strips_atm --tag is2ctempo_sheltilt_qcey
"""
from __future__ import annotations

import argparse
import os

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import pandas as pd
import xarray as xr

os.environ.pop("PIG_ALT_STACKS", None)

from pig import config  # noqa: E402
from pig.compare_radar_thickness import R, cell_index  # noqa: E402
from pig.run_melt import load_stack  # noqa: E402

PICKS_TAG = "is2ctempo_sheltilt_qcey_graph_tilt_tidetime"


def nmad(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", nargs="+", default=[PICKS_TAG], help="stack tag(s) to score")
    ap.add_argument("--picks-tag", default=PICKS_TAG, help="compare_radar_thickness run holding the ATM freeboard")
    ap.add_argument("--max-days", type=float, default=45.0)
    ap.add_argument("--min-picks", type=int, default=50)
    ap.add_argument("--flag-m", type=float, default=3.0, help="print strips whose median is off by more")
    ap.add_argument("--all-floating", action="store_true", help="do not restrict to the window-minimum extent")
    args = ap.parse_args()

    p = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{args.picks_tag}.parquet")
    p = p[np.isfinite(p.H_hydro_C)].reset_index(drop=True)
    fb_atm = (p.H_hydro_C / R + p.d_prior).to_numpy()
    t_p = p.time.values.astype("datetime64[s]").astype(float) / 86400.0
    for tag in args.tag:
        st = load_stack(f"pig_stack_250m_{tag}")
        gx, gy = st.x.values, st.y.values
        row, col, ok = cell_index(p.x.to_numpy(), p.y.to_numpy(), gx, gy)
        row, col = row.clip(0, gy.size - 1), col.clip(0, gx.size - 1)
        if not args.all_floating:
            f = config.PROCESSED_DIR / f"pig_min_extent_250m_{tag}_{config.START_TIME}_{config.END_TIME}.nc"
            with xr.open_dataset(f) as ds:
                ok &= ds["min_extent_mask"].values.astype(bool)[row, col]
        print(f"{tag}: {ok.sum()} ATM-matched picks{'' if args.all_floating else ' inside the window-minimum extent'}",
              flush=True)
        t_s = st.time.values.astype("datetime64[s]").astype(float) / 86400.0
        rows = []
        for j in range(st.sizes["time"]):
            near = ok & (np.abs(t_p - t_s[j]) <= args.max_days)
            if near.sum() < args.min_picks:
                continue
            v = st.isel(time=j).values[row[near], col[near]] - fb_atm[near]
            good = np.isfinite(v)
            if good.sum() < args.min_picks:
                continue
            v = v[good]
            rows.append({"dem_id": str(st.dem_id.values[j]), "time": str(st.time.values[j])[:10], "n": int(v.size),
                         "median_m": float(np.median(v)), "nmad_m": nmad(v),
                         "dt_days_median": float(np.median(t_p[near][good] - t_s[j])),
                         "flights": ",".join(sorted(set(p.time[near][good].dt.strftime("%Y-%m-%d"))))})
        t = pd.DataFrame(rows)
        out = config.RESULTS_DIR / f"pig_strips_vs_atm_{tag}.csv"
        t.to_csv(out, index=False)
        bad = t[t.median_m.abs() > args.flag_m]
        print(f"  {len(bad)} of {len(t)} strips off by > {args.flag_m:g} m (stack minus ATM freeboard):", flush=True)
        show = bad.assign(dem_id=bad.dem_id.str.slice(13, 60))[["time", "dem_id", "n", "median_m", "nmad_m"]]
        print(show.round(2).to_string(index=False), flush=True)
        print(f"  wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
