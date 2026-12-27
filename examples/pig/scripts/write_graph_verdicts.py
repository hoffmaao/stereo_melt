"""PIG: carry an epoch graph's robust verdicts into its corrected stack, where the graph's surface model is valid.

The alt-mode epoch graph (``pig.build_epoch_graph``) rejects observations by Tukey IRLS, but its corrected stack is
written without those verdicts, so the melt solvers still see strips the graph threw out (2026-10-23: the graph kept
1-9 % of the observations of every garbage strip -- 40-177 m of scatter on the slow shelf -- yet all of them sit in
the stack). The graph's surface model is a per-pixel function of time, which is right where the ice is slow and wrong
on the fast trunk, where topography moves several cells a year: there it rejected 26 % of strip observations against
4 % on the slow shelf, and a strip lying wholly on the trunk can lose almost all of them to model misfit. So:

- **cells**: an observation the IRLS rejected is blanked only where the ice is slower than ``--gate`` m/yr (fused
  velocity, record mean) or grounded;
- **strips**: a strip is dropped whole only when it has at least ``--min-slow`` observations on slow or grounded ice
  and the graph kept less than ``--drop-kept`` of them -- evidence where the model is valid.

Reads ``processed/pig_epoch_graph_250m_<graph-tag>_<label>/`` (nodes, observations, pixels, solution weights) and
the corrected stack ``pig_stack_250m_<stack-tag>_tilt_corrected_<window>.nc``; writes the tag
``<stack-tag>_vg<gate>`` (+ its min-extent link) and ``results/pig_graph_verdicts_<new tag>.csv``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_END_TIME=2025-01-01 $PY -u -m pig.scripts.write_graph_verdicts \\
        --graph-tag is2ctempo_all3_tidetime --label alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane
"""
from __future__ import annotations

import argparse
import os

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import pandas as pd

from pig import config
from pig.run_melt import load_velocity_on_grid

W = f"{config.START_TIME}_{config.END_TIME}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph-tag", default="is2ctempo_all3_tidetime")
    ap.add_argument("--label", default="alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane")
    ap.add_argument("--stack-tag", default=None, help="corrected stack to mask (default <graph-tag>_graph_<label>)")
    ap.add_argument("--gate", type=float, default=500.0, help="blank IRLS-rejected cells only below this speed (m/yr)")
    ap.add_argument("--min-slow", type=int, default=100, help="slow/grounded observations a strip needs to be judged")
    ap.add_argument("--drop-kept", type=float, default=0.2, help="drop a strip kept below this on slow/grounded ice")
    ap.add_argument("--res", type=int, default=250)
    a = ap.parse_args()
    from stereo_melt.stack import load_stack, save_stack
    G = config.PROCESSED_DIR / f"pig_epoch_graph_{a.res}m_{a.graph_tag}_{a.label}"
    stack_tag = a.stack_tag or f"{a.graph_tag}_graph_{a.label}"
    f_in = config.PROCESSED_DIR / f"pig_stack_{a.res}m_{stack_tag}_tilt_corrected_{W}.nc"
    st = load_stack(f_in).load()
    print(f"  stack {f_in.name}: {dict(st.sizes)}", flush=True)
    nodes = pd.read_parquet(G / "nodes.parquet")
    ob = np.load(G / "observations.npz")
    px = np.load(G / "pixels.npz")
    w = np.load(G / "solution_weights.npy")
    if w.size != ob["node"].size:
        raise SystemExit("solution weights and observations disagree")
    gx, gy = px["x"], px["y"]
    if not (np.allclose(gx, st.x.values) and np.allclose(gy, st.y.values)):
        raise SystemExit("graph pixel grid and stack grid differ")
    vx, vy, src = load_velocity_on_grid(st)
    spd = np.hypot(vx.mean("time", skipna=True) if "time" in vx.dims else vx,
                   vy.mean("time", skipna=True) if "time" in vy.dims else vy).values
    is_strip = nodes["source"].to_numpy() == "strip"
    node, flat = ob["node"], px["flat_index"][ob["pixel"]]
    s_obs = is_strip[node]
    v = spd.ravel()[flat]
    valid = s_obs & ~(v >= a.gate)                     # slow, or no velocity (grounded / off the shelf)
    rej = w == 0
    nn = len(nodes)
    n_valid = np.bincount(node[valid], minlength=nn)
    k_valid = np.bincount(node[valid & ~rej], minlength=nn)
    kept_valid = np.where(n_valid > 0, k_valid / np.maximum(n_valid, 1), np.nan)
    ids_graph = nodes["dem_id"].astype(str).to_numpy()
    drop = is_strip & (n_valid >= a.min_slow) & (kept_valid < a.drop_kept)
    ids_st = st.dem_id.values.astype(str)
    pos = {d: i for i, d in enumerate(ids_st)}
    data = st.values.astype(float, copy=True)
    ny, nx = data.shape[1:]
    blank = valid & rej & ~drop[node]
    ep = np.array([pos.get(d, -1) for d in ids_graph])[node[blank]]
    ok = ep >= 0
    before = int(np.isfinite(data).sum())
    data.reshape(data.shape[0], -1)[ep[ok], flat[blank][ok]] = np.nan
    blanked = before - int(np.isfinite(data).sum())
    keep_t = np.array([not drop[np.flatnonzero(ids_graph == d)[0]] if d in set(ids_graph[is_strip]) else True for d in ids_st])
    out = st.copy(data=data).isel(time=np.flatnonzero(keep_t))
    out.attrs["corrections"] = (str(st.attrs.get("corrections", "")) + f"; epoch-graph verdicts (gate {a.gate:g} m/yr, "
                                f"drop kept < {a.drop_kept:g} of >= {a.min_slow} slow obs)")
    new_tag = f"{stack_tag}_vg{a.gate:g}"
    f_out = config.PROCESSED_DIR / f"pig_stack_{a.res}m_{new_tag}_tilt_corrected_{W}.nc"
    save_stack(out, f_out)
    link = config.PROCESSED_DIR / f"pig_min_extent_{a.res}m_{new_tag}_{W}.nc"
    own = config.PROCESSED_DIR / f"pig_min_extent_{a.res}m_{stack_tag}_{W}.nc"
    if not link.exists():
        os.symlink(own if own.exists() else config.PROCESSED_DIR / f"pig_min_extent_{a.res}m_is2ctempo_sheltilt_qcey_{W}.nc", link)
    tab = pd.DataFrame({"dem_id": ids_graph[is_strip], "n_slow": n_valid[is_strip], "kept_slow": kept_valid[is_strip],
                        "dropped": drop[is_strip]})
    tab.to_csv(config.RESULTS_DIR / f"pig_graph_verdicts_{new_tag}.csv", index=False)
    print(f"  velocity {src[:50]}; gate {a.gate:g} m/yr: strip observations on slow/grounded ice {int(valid.sum())} of "
          f"{int(s_obs.sum())}, rejected there {int((valid & rej).sum())}", flush=True)
    print(f"  blanked {blanked} cells ({blanked / max(before, 1) * 100:.2f} % of the stack's finite cells); dropped "
          f"{int(drop.sum())} strips whole: " + ", ".join(sorted(ids_graph[drop])[:40]), flush=True)
    print(f"  wrote {f_out.name} (tag {new_tag}): {out.sizes['time']} epochs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
