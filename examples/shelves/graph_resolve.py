"""A saved epoch graph solved again, with other heights or with one source's shared biases in two (stereo_melt's interpreter, from ``examples/``)::

    OMP_NUM_THREADS=8 $PY -u -m shelves.graph_resolve --graph <graph>_egm2_imau_dfirn_imau --label first
    OMP_NUM_THREADS=8 $PY -u -m shelves.graph_resolve --graph <graph> --fields <graph>_egm2_imau_dfirn_imau --split ctempo 2016-01-15 --label cs2split

``first``: the firn's change in time comes out of the heights (``firn_changes.py``) BEFORE the levels are solved. The graph wants every pixel's surface smooth in time and leaves the strips'
offsets free, so with the firn still in, a part of its ups and downs goes into the strips' datums; taking the model's whole change out of the levelled strips then takes that part out twice.
``--split``: every shared bias of the source (over the shelf and on grounded ice) becomes two, before and after a date, with the same prior: a sensor whose heights jump.

Rows, priors and the order of the epochs stay, and so do the settings of the first solve. ``--graph``: the heights to solve with; ``--fields``: the folder the melt solve is to read
(default: the same). Writes ``<fields>_<label>/``: links to its files, own tables of epochs and biases, own solution.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stereo_melt.graph import EpochGraph, hat_basis
from stereo_melt.graph.direct import adjust_direct

OWN = ("nodes.parquet", "groups.parquet", "summary.json")                # besides solution_*: written here, not linked


def split_groups(nodes: pd.DataFrame, groups: pd.DataFrame, source: str, at) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The tables with every shared bias of ``source`` (and ``<source>ground``) in two: epochs from ``at`` on belong to a new group ``<name>_from_<date>``."""
    nodes, groups = nodes.copy(), groups.copy()
    mine = nodes["source"].isin([source, f"{source}ground"]).to_numpy()
    late, grp = pd.to_datetime(nodes["time"]).to_numpy() >= np.datetime64(at), nodes["group"].to_numpy(int).copy()
    for g in np.unique(grp[mine & (grp >= 0)]):
        if (grp[~mine] == g).any():
            raise ValueError(f"group {groups['name'].iloc[g]} is shared with other sources")
        new = pd.DataFrame({"name": [f"{groups['name'].iloc[g]}_from_{at}"], "sigma": [groups["sigma"].iloc[g]]}, index=[len(groups)])
        groups = pd.concat([groups, new])
        grp[mine & late & (grp == g)] = len(groups) - 1
    nodes["group"] = grp
    return nodes, groups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--fields", type=Path, default=None)
    ap.add_argument("--split", nargs=2, default=None, metavar=("SOURCE", "DATE"))
    ap.add_argument("--label", required=True)
    ap.add_argument("--knot-years", type=float, default=1.0)
    ap.add_argument("--curv-sigma", type=float, default=2.0)
    ap.add_argument("--value-sigma", type=float, default=100.0)
    ap.add_argument("--irls", type=int, default=8)
    a = ap.parse_args()
    fields = a.fields or a.graph
    t0, out = time.time(), fields.with_name(f"{fields.name}_{a.label}")
    if out.exists():
        raise SystemExit(f"{out} exists")
    graph = EpochGraph.load(a.graph)
    if not np.array_equal(pd.read_parquet(fields / "nodes.parquet")["dem_id"].to_numpy(str), graph.nodes["dem_id"].to_numpy(str)):
        raise SystemExit("--graph and --fields have different epochs")
    if a.split:
        graph.nodes, graph.groups = split_groups(graph.nodes, graph.groups, *a.split)
    for i, g in graph.groups.iterrows():
        k = graph.nodes["group"].to_numpy() == i
        print(f"  {g['name']}: {int(k.sum())} passes, {graph.nodes['time'][k].min():%Y-%m-%d} to {graph.nodes['time'][k].max():%Y-%m-%d}, prior {g['sigma']:g} m", flush=True)
    basis, precision = hat_basis(graph.nodes["time"].to_numpy(), 365.25 * a.knot_years, a.curv_sigma, value_sigma=a.value_sigma)
    if not np.allclose(basis.knots, graph.time_basis.knots):
        raise SystemExit(f"{a.graph}: its knots are not every {a.knot_years:g} yr")
    sol = adjust_direct(graph, pixel_sigma=(10.0, 1.0), pixel_precision=precision, robust=True, robust_max_iter=a.irls, scale_by="source")
    tmp = out.with_name(f"{out.name}.part")
    tmp.mkdir()
    for f in fields.iterdir():
        if f.name not in OWN and not f.name.startswith("solution_"):
            os.symlink(f.resolve(), tmp / f.name)
    graph.nodes.to_parquet(tmp / "nodes.parquet", index=True)
    graph.groups.to_parquet(tmp / "groups.parquet", index=True)
    np.save(tmp / "solution_weights.npy", sol.weights.astype(np.float32))
    sol.groups.to_parquet(tmp / "solution_groups.parquet")
    sol.pixel_fields(graph).to_netcdf(tmp / "solution_pixels.nc")
    sol.nodes.to_parquet(tmp / "solution_nodes.parquet")
    summary = dict(graph=str(a.graph), fields=str(fields), split=a.split, groups=sol.groups.to_dict("records"), **{k: v for k, v in sol.info.items() if k != "scales"})
    (tmp / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    tmp.rename(out)
    print(sol.groups.to_string(), f"\nwrote {out} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
