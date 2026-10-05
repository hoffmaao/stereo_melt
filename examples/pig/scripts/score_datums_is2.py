"""PIG: score strip-datum solutions on the shelf against ICESat-2.

Every solution of the strips' datums (the canon tilt fit, epoch-graph adjustments)
is applied to the same pre-tilt stack, with the strips' tide + IBE re-timed to
their acquisition times (``pig.scripts.retime_strip_tides``) so the 00:00 tide
error does not mask datum differences. For each strip and each ICESat-2 pass
within ``--max-days`` on the slow deep shelf (< 500 m/yr, fully floating), the
median of strip minus ICESat-2 over shared cells; the robust scatter (NMAD) of
those differences across pairs measures the datum error left on the shelf --
where the melt solvers use the strips, and where no grounded control reaches.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_VELOCITY=fused $PY -u -m pig.scripts.score_datums_is2 \\
        --graph tilt tilt_hat2y_c2 ...
"""
from __future__ import annotations

import argparse
import json

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import pandas as pd
import xarray as xr

from pig import config
from pig.build_epoch_graph import pre_tilt_inputs
from pig.run_melt import load_basin_stack_file, load_velocity_on_grid
from stereo_melt import altimetry_stack as alt

W = f"{config.START_TIME}_{config.END_TIME}"
MIN_SHARED = 15


def nmad(v):
    v = np.asarray(v)
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def planes_from_params(params) -> pd.DataFrame:
    fit = params.fit_xy.values
    return pd.DataFrame({"dem_id": params.dem_id.values.astype(str), "dz": params.tilt_dz.values,
                         "dx": np.where(fit, params.tilt_dx.values, 0.0), "dy": np.where(fit, params.tilt_dy.values, 0.0),
                         "xbar": params.xref.values, "ybar": params.yref.values, "group_bias": 0.0})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="is2ctempo_sheltilt_qcey")
    ap.add_argument("--graph", nargs="*", default=[], help="epoch-graph run labels (processed/pig_epoch_graph_250m_<tag>_<label>)")
    ap.add_argument("--max-days", type=float, default=10.0)
    args = ap.parse_args()
    pre, params, _ = pre_tilt_inputs(args.tag)
    # re-time the strips' tides (the diagnostic stack differs from the canon corrected stack by exactly that)
    retimed = config.PROCESSED_DIR / f"pig_stack_250m_{args.tag}_tidetime_tilt_corrected_{W}.nc"
    canon = config.PROCESSED_DIR / f"pig_stack_250m_{args.tag}_tilt_corrected_{W}.nc"
    if retimed.exists():
        delta = load_basin_stack_file(retimed).values - load_basin_stack_file(canon).values
        pre = pre.copy(data=pre.values + delta)
        print("  strip tides re-timed to acquisition (pig.scripts.retime_strip_tides)", flush=True)
    sols = {"canon tilt (LSMR)": planes_from_params(params)}
    for lab in args.graph:
        d = config.PROCESSED_DIR / f"pig_epoch_graph_250m_{args.tag}_{lab}"
        sols[f"graph {lab}"] = pd.read_parquet(d / "solution_nodes.parquet")
    files = sorted(config.PROCESSED_DIR.glob(f"pig_altstack_250m_{args.tag}_is2_[0-9]*.nc"))
    is2 = xr.concat([load_basin_stack_file(f) for f in files], dim="time").sortby("time")
    gx, gy = pre.x.values, pre.y.values
    vx, vy, _ = load_velocity_on_grid(pre)
    spd = np.hypot(vx, vy)
    spd = (spd.mean("time") if "time" in spd.dims else spd).values
    X, Y = np.meshgrid(gx, gy)
    fw = alt.floating_weight_at(X.ravel(), Y.ravel(), gx, gy, config.BEDMACHINE_NC).reshape(X.shape)
    regions = {"slow shelf": (spd < 500.0) & (fw >= 0.99), "whole shelf": fw >= 0.99}
    tc = pre.time.values.astype("datetime64[s]").astype(float) / 86400
    ta = is2.time.values.astype("datetime64[s]").astype(float) / 86400
    A = is2.values
    ids = pre.dem_id.values.astype(str)
    out = {}
    for name, sol in sols.items():
        s = sol.set_index("dem_id").reindex(ids)
        dz = s["dz"].to_numpy() + s["group_bias"].fillna(0).to_numpy()
        dz = dz - np.nanmean(dz)                                      # the common gauge is not a datum error
        res = {}
        for rname, region in regions.items():
            d = []
            for k in range(pre.sizes["time"]):
                js = np.flatnonzero(np.abs(ta - tc[k]) <= args.max_days)
                if js.size == 0:
                    continue
                plane = dz[k] + s["dx"].iloc[k] * (X - s["xbar"].iloc[k]) + s["dy"].iloc[k] * (Y - s["ybar"].iloc[k])
                zk = pre.values[k] - plane
                for j in js:
                    ok = region & np.isfinite(zk) & np.isfinite(A[j])
                    if ok.sum() >= MIN_SHARED:
                        d.append(float(np.median(zk[ok] - A[j][ok])))
            d = np.array(d)
            res[rname] = {"pairs": int(d.size), "median_m": float(np.median(d)), "nmad_m": nmad(d)}
        out[name] = res
        print(f"  {name:32s}: " + " | ".join(f"{r}: {v['pairs']} pairs, strip - IS2 median {v['median_m']:+.2f} m, "
                                             f"NMAD {v['nmad_m']:.3f} m" for r, v in res.items()), flush=True)
    f = config.RESULTS_DIR / f"pig_datum_scores_is2_{args.tag}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"wrote {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
