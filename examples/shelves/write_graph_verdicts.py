"""Carry the epoch graph's robust verdicts into its corrected stack, where its surface model holds.

Pine Island's step (``pig/scripts/write_graph_verdicts.py``, tag ``_vg500``) for a registry shelf: an observation the
graph rejected is blanked on ice slower than ``--gate`` or without velocity; a strip kept below ``--drop-kept`` of at
least ``--min-slow`` such observations is dropped whole. On faster ice the graph's per-pixel surface misfits moving
topography, so its rejections there are not used::

    $PY -m shelves.write_graph_verdicts --shelf thwaites --tag all --label alt_eolis_ctempo_lvis_atm_hat1y_c2_v100_replane

Reads the graph folder and the stack ``<tag>_graph_<label>``; writes the stack ``..._vg<gate>`` and a table in ``results``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import os
import sys

import numpy as np
import pandas as pd

from shelves import config
from stereo_melt.stack import load_stack, save_stack

VELOCITY = {"ase_fused": "fused", "measures": "measures"}     # registry product -> pig.run_melt's PIG_VELOCITY


def speed(P, stack) -> np.ndarray:
    """Record-mean ice speed on the stack grid (m/yr) from the shelf's velocity product."""
    os.environ["PIG_VELOCITY"] = VELOCITY[P.shelf.velocity]
    from pig.run_melt import load_velocity_on_grid
    vx, vy, _ = load_velocity_on_grid(stack)
    vx, vy = (v.mean("time", skipna=True) if "time" in v.dims else v for v in (vx, vy))
    return np.hypot(vx, vy).transpose("y", "x").values


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--gate", type=float, default=500.0, help="speed below which rejected cells are blanked (m/yr)")
    ap.add_argument("--min-slow", type=int, default=100, help="slow observations a strip needs to be judged")
    ap.add_argument("--drop-kept", type=float, default=0.2, help="drop a strip kept below this fraction there")
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    G = P.processed / f"{P.shelf.name}_epoch_graph_{a.res}m_{a.tag}_{a.label}"
    tag = f"{a.tag}_graph_{a.label}"
    st = load_stack(P.stack(tag, a.res)).load()
    nodes, obs, pix = pd.read_parquet(G / "nodes.parquet"), np.load(G / "observations.npz"), np.load(G / "pixels.npz")
    rejected = np.load(G / "solution_weights.npy") == 0
    if rejected.size != obs["node"].size or not (np.allclose(pix["x"], st.x) and np.allclose(pix["y"], st.y)):
        raise SystemExit(f"{G.name} and the stack {tag} do not belong together")
    strip = (nodes.source == "strip").to_numpy()
    node, cell = obs["node"], pix["flat_index"][obs["pixel"]]
    slow = strip[node] & ~(speed(P, st).ravel()[cell] >= a.gate)
    n = np.bincount(node[slow], minlength=len(nodes))
    kept = np.bincount(node[slow & ~rejected], minlength=len(nodes)) / np.maximum(n, 1)
    drop = strip & (n >= a.min_slow) & (kept < a.drop_kept)
    ids = nodes.dem_id.astype(str).to_numpy()
    epoch = pd.Series(np.arange(st.sizes["time"]), index=st.dem_id.values.astype(str))
    data = st.values.astype(float, copy=True)
    blank = slow & rejected & ~drop[node]
    data.reshape(data.shape[0], -1)[epoch[ids[node[blank]]].to_numpy(), cell[blank]] = np.nan
    out = st.copy(data=data).isel(time=~np.isin(st.dem_id.values.astype(str), ids[drop]))
    out.attrs["corrections"] = (f"{st.attrs.get('corrections', '')}; epoch-graph verdicts (gate {a.gate:g} m/yr, "
                                f"drop kept < {a.drop_kept:g} of >= {a.min_slow} slow observations)")
    save_stack(out, P.stack(f"{tag}_vg{a.gate:g}", a.res))
    pd.DataFrame(dict(dem_id=ids, n_slow=n, kept_slow=kept, dropped=drop))[strip].to_csv(
        P.results / f"{P.shelf.name}_graph_verdicts_{a.res}m_{tag}_vg{a.gate:g}.csv", index=False)
    print(f"{P.shelf.title}: {int(slow.sum())} strip observations on slow or grounded ice, {int((slow & rejected).sum())} rejected; blanked "
          f"{int(blank.sum())}, dropped {int(drop.sum())} strips\nwrote {P.stack(f'{tag}_vg{a.gate:g}', a.res)} ({out.sizes['time']} epochs)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
