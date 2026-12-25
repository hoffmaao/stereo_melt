"""PIG: score any corrected stack's strips against ICESat-2 on the slow shelf.

For every strip of each stack tag and every ICESat-2 pass of the epoch graph (``is2grid``/``is2`` nodes, their
observed elevations) within ``--max-days``, the median of strip minus ICESat-2 over the shared cells of the slow,
fully floating shelf (< ``--slow`` m/yr), where no grounded control reaches and the surface barely moves in days.
The spread (NMAD) of those pair medians is the datum error the stack leaves on the shelf; the share of pairs off by
more than 1 m counts the strips a melt solver would read wrong. The same pairs are scored for every tag, so stacks
are compared on common ground (a strip a tag dropped simply has no pairs there). Writes
``results/pig_stack_is2_scores.json``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_END_TIME=2025-01-01 $PY -u -m pig.scripts.score_stack_is2 --tag TAG1 TAG2
"""
from __future__ import annotations

import argparse
import json

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import pandas as pd

from pig import config
from pig.run_melt import load_velocity_on_grid

W = f"{config.START_TIME}_{config.END_TIME}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", nargs="+", required=True)
    ap.add_argument("--graph", default="pig_epoch_graph_250m_is2ctempo_all3_tidetime_alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane")
    ap.add_argument("--max-days", type=float, default=10.0)
    ap.add_argument("--slow", type=float, default=500.0)
    ap.add_argument("--min-cells", type=int, default=20)
    a = ap.parse_args()
    from stereo_melt.stack import load_stack
    G = config.PROCESSED_DIR / a.graph
    nodes = pd.read_parquet(G / "nodes.parquet")
    ob = np.load(G / "observations.npz")
    px = np.load(G / "pixels.npz")
    zref = px["z_ref"]
    src = nodes["source"].astype(str).to_numpy()
    is2 = np.flatnonzero(np.isin(src, ["is2grid", "is2"]))
    tn = pd.to_datetime(nodes["time"]).to_numpy()
    sel = np.isin(ob["node"], is2)
    o_node, o_pix = ob["node"][sel], ob["pixel"][sel]
    o_val = ob["value"][sel].astype(float) + zref[o_pix]
    o_flat = px["flat_index"][o_pix]
    order = np.argsort(o_node, kind="stable")
    o_node, o_flat, o_val = o_node[order], o_flat[order], o_val[order]
    starts = np.searchsorted(o_node, is2)
    ends = np.searchsorted(o_node, is2, side="right")
    print(f"  {is2.size} ICESat-2 passes, {sel.sum()} observations", flush=True)
    out, slow_mask = {}, None
    for tag in a.tag:
        st = load_stack(config.PROCESSED_DIR / f"pig_stack_250m_{tag}_tilt_corrected_{W}.nc")
        if slow_mask is None:
            vx, vy, _ = load_velocity_on_grid(st)
            spd = np.hypot(vx.mean("time", skipna=True) if "time" in vx.dims else vx,
                           vy.mean("time", skipna=True) if "time" in vy.dims else vy).values
            slow_mask = (spd < a.slow).ravel()                 # NaN speed (grounded / ocean) fails the test
        t = st.time.values
        ids = st.dem_id.values.astype(str)
        rows = []
        for k in range(st.sizes["time"]):
            dt = np.abs((tn[is2] - t[k]) / np.timedelta64(1, "D"))
            near = np.flatnonzero(dt <= a.max_days)
            if near.size == 0:
                continue
            img = st.isel(time=k).values.ravel()
            for j in near:
                fl, vv = o_flat[starts[j]:ends[j]], o_val[starts[j]:ends[j]]
                ok = slow_mask[fl] & np.isfinite(img[fl])
                if ok.sum() < a.min_cells:
                    continue
                d = img[fl[ok]] - vv[ok]
                rows.append((ids[k], str(nodes["dem_id"].iloc[is2[j]]), float(dt[j]), int(ok.sum()), float(np.median(d))))
        df = pd.DataFrame(rows, columns=["strip", "pass", "dt_days", "cells", "median_m"])
        med = df.median_m.to_numpy()
        res = {"pairs": int(len(df)), "strips": int(df.strip.nunique()), "median_m": float(np.median(med)),
               "nmad_m": float(1.4826 * np.median(np.abs(med - np.median(med)))),
               "rms_m": float(np.sqrt(np.mean(med ** 2))), "frac_off_1m": float(np.mean(np.abs(med) > 1.0)),
               "frac_off_3m": float(np.mean(np.abs(med) > 3.0))}
        out[tag] = res
        print(f"  {tag[-60:]:60s} {res['pairs']} pairs / {res['strips']} strips: strip - IS2 median {res['median_m']:+.2f}, "
              f"NMAD {res['nmad_m']:.2f}, rms {res['rms_m']:.2f} m; off > 1 m {res['frac_off_1m']:.1%}, > 3 m "
              f"{res['frac_off_3m']:.1%}", flush=True)
        df.to_csv(config.RESULTS_DIR / f"pig_stack_is2_pairs_{tag}.csv", index=False)
    f = config.RESULTS_DIR / "pig_stack_is2_scores.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **out}, indent=1))
    print(f"wrote {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
