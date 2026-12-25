"""PIG: move a corrected stack's strip datums onto a transport-model datum solve (graph_melt ``run_trunk.py``).

The alt epoch graph (``pig.build_epoch_graph``) sets every strip's plane against a per-pixel surface model -- right
on slow ice, wrong on the fast trunk, where topography moves cells a year. graph_melt's whole-shelf solve with
``--variant joint --strong`` re-solves the same planes (same priors, same observations) against an advected
thickness state instead. This script swaps each strip's graph plane for the transport plane:

    corrected_new = corrected + (graph plane - transport plane)

over the whole strip (planes are ``dz + dx (X - xbar) + dy (Y - ybar)``, the graph's parametrisation; strips the
run did not see keep their graph plane). With ``--blank-fast``, observations the transport model's robust IRLS
rejected (``strip_verdicts.npz``) are blanked where the ice is at least ``--gate`` m/yr -- the complement of
``write_graph_verdicts.py``, whose verdicts hold only on slow ice. Cells of a coarsened run map back to their
graph pixels one to one (the run keeps every 250 m observation as its own row).

Writes the tag ``<stack-tag>_td<label>`` (+ its min-extent link) and ``results/pig_transport_datums_<tag>.csv``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused $PY -u -m pig.scripts.write_transport_datums \\
        --run /wd2/projects/graph_melt/outputs/pig_full_joint_500m_dat_t4 --label t4 [--blank-fast]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import pandas as pd

from pig import config
from pig.run_melt import load_velocity_on_grid

W = f"{config.START_TIME}_{config.END_TIME}"
GRAPH_TAG = "is2ctempo_all3_tidetime"
GRAPH_LABEL = "alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="graph_melt run directory (result.npz, strip_verdicts.npz)")
    ap.add_argument("--label", required=True, help="suffix of the new tag: <stack-tag>_td<label>")
    ap.add_argument("--graph-tag", default=GRAPH_TAG)
    ap.add_argument("--graph-label", default=GRAPH_LABEL)
    ap.add_argument("--stack-tag", default=None, help="corrected stack to move (default <graph-tag>_graph_<label>_vg500)")
    ap.add_argument("--blank-fast", action="store_true", help="blank the run's rejected strip cells on fast ice")
    ap.add_argument("--gate", type=float, default=500.0, help="m/yr: --blank-fast acts at or above this speed")
    ap.add_argument("--res", type=int, default=250)
    a = ap.parse_args()
    from stereo_melt.stack import load_stack, save_stack
    G = config.PROCESSED_DIR / f"pig_epoch_graph_{a.res}m_{a.graph_tag}_{a.graph_label}"
    stack_tag = a.stack_tag or f"{a.graph_tag}_graph_{a.graph_label}_vg500"
    st = load_stack(config.PROCESSED_DIR / f"pig_stack_{a.res}m_{stack_tag}_tilt_corrected_{W}.nc").load()
    nodes = pd.read_parquet(G / "nodes.parquet")
    sol = pd.read_parquet(G / "solution_nodes.parquet")
    run = Path(a.run)
    res = np.load(run / "result.npz")
    used = res["epoch_nodes"]
    if res["offsets"].size == 0:                               # a --variant sequential run: graph planes held
        if not a.blank_fast:
            raise SystemExit(f"{run}: no datum columns (sequential run) -- only --blank-fast applies")
        print("  sequential run: strip planes stay the graph's; applying its fast-ice verdicts only", flush=True)
        used = used[:0]
        off = np.zeros((0, 3))
    else:
        off = res["offsets"].reshape(used.size, -1)
    if off.shape[1] != 3:
        raise SystemExit(f"{run}: expected plane datums (3 per epoch), found {off.shape[1]}")
    X, Y = np.meshgrid(st.x.values, st.y.values)
    ids_st = st.dem_id.values.astype(str)
    pos = {d: i for i, d in enumerate(ids_st)}
    data = st.values.astype(float, copy=True)
    rows = []
    for e, n in enumerate(used):
        if nodes.source.iloc[n] != "strip":
            continue
        k = pos.get(str(nodes.dem_id.iloc[n]))
        if k is None:                                          # dropped upstream (verdicts, BAD_STRIPS)
            continue
        xb, yb = float(nodes.xbar.iloc[n]), float(nodes.ybar.iloc[n])
        g = sol.iloc[n]
        d_dz = float(g.dz + g.group_bias) - off[e, 0]
        d_dx, d_dy = float(g.dx) - off[e, 1], float(g.dy) - off[e, 2]
        shift = d_dz + d_dx * (X - xb) + d_dy * (Y - yb)        # graph plane minus transport plane
        fin = np.isfinite(data[k])
        data[k] += shift
        rows.append((ids_st[k], float(g.dz + g.group_bias), off[e, 0], d_dx, d_dy,
                     float(np.median(shift[fin])) if fin.any() else np.nan,
                     float(np.abs(shift[fin]).max()) if fin.any() else np.nan))
    tab = pd.DataFrame(rows, columns=["dem_id", "dz_graph", "dz_transport", "d_dx", "d_dy", "shift_median_m",
                                      "shift_absmax_m"])
    blanked = 0
    if a.blank_fast:
        v = np.load(run / "strip_verdicts.npz")
        ob = np.load(G / "observations.npz")
        px = np.load(G / "pixels.npz")
        vx, vy, _ = load_velocity_on_grid(st)
        spd = np.hypot(vx.mean("time", skipna=True) if "time" in vx.dims else vx,
                       vy.mean("time", skipna=True) if "time" in vy.dims else vy).values.ravel()
        o = v["obs"]
        flat = px["flat_index"][ob["pixel"][o]]
        node = ob["node"][o]
        ep = np.array([pos.get(str(d), -1) for d in nodes.dem_id.to_numpy()])[node]
        rej = (v["robust"] == 0) & (spd[flat] >= a.gate) & (ep >= 0)
        before = int(np.isfinite(data).sum())
        data.reshape(data.shape[0], -1)[ep[rej], flat[rej]] = np.nan
        blanked = before - int(np.isfinite(data).sum())
        print(f"  fast-ice verdicts (>= {a.gate:g} m/yr): {int(((v['robust'] == 0) & (spd[flat] >= a.gate)).sum())} "
              f"rejected of {int((spd[flat] >= a.gate).sum())} fast strip observations; blanked {blanked} cells", flush=True)
    out = st.copy(data=data)
    out.attrs["corrections"] = (str(st.attrs.get("corrections", "")) + f"; transport-model strip datums ({run.name})"
                                + (f", fast-ice verdicts >= {a.gate:g} m/yr" if a.blank_fast else ""))
    new_tag = f"{stack_tag}_td{a.label}"
    f_out = config.PROCESSED_DIR / f"pig_stack_{a.res}m_{new_tag}_tilt_corrected_{W}.nc"
    save_stack(out, f_out)
    link = config.PROCESSED_DIR / f"pig_min_extent_{a.res}m_{new_tag}_{W}.nc"
    src = config.PROCESSED_DIR / f"pig_min_extent_{a.res}m_{stack_tag}_{W}.nc"
    if not link.exists():
        os.symlink(os.path.realpath(src), link)
    tab.to_csv(config.RESULTS_DIR / f"pig_transport_datums_{new_tag}.csv", index=False)
    s = tab.shift_median_m.abs()
    print(f"  {len(tab)} strips moved: |median shift| median {s.median():.2f} m, p90 {s.quantile(0.9):.2f}, "
          f"> 1 m {int((s > 1).sum())}, > 3 m {int((s > 3).sum())}; tilt change rms "
          f"{np.sqrt(np.mean(tab.d_dx ** 2 + tab.d_dy ** 2)) * 1e6:.1f} mm/km", flush=True)
    print(f"  wrote {f_out.name} (tag {new_tag}): {out.sizes['time']} epochs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
