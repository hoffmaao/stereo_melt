"""Are a firn model's changes in time in the heights? ICESat-2 (laser) and CryoSat-2 (radar) on the grounded ice around the Beardmore shelf against IMAU-FDM v1.2A and GEMB v1.5::

    PYTHONPATH=. $PY -W ignore shelves/scripts/firn_on_grounded_ice.py          # from examples/, one minute

height = level of its block + one trend + one yearly cycle + slope x the model's air at the height's place and time. Slope 1: the change is there in full, 0: not at all, 3: the model has a
third of it. No graph solve, no strip and no tide has a part in it. ICESat-2: the ATL06-SR points on slow grounded ice that the strips were aligned to (``is2_control_points.py``), as
medians of 250 m cells for every satellite pass, Oct 2018 to Jan 2024; blocks of 500 m (main) and 250 m. CryoSat-2: CryoTEMPO points of the passes' grounded part, 2 km blocks, 2010-2024.
Every pass counts once. sd: months (ICESat-2) or quarters of years (CryoSat-2) redrawn. Limits: grounded ice, not the shelf; five years of ICESat-2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TESTS = {"icesat2_grounded": ("is2ground", 2, 12), "icesat2_grounded_250m_blocks": ("is2ground", 1, 12), "cryosat2_grounded": ("ctempoground", 8, 4)}      # source, block (250 m cells), draws per year


def nmad(e):
    return 1.4826 * float(np.median(np.abs(e - np.median(e))))


def slopes(rows, when, draws=100) -> dict:
    """``rows(source)`` -> node, flat cell index, cells per row, height, {model: air}; ``when``: decimal year of every node."""
    out, rng = {}, np.random.default_rng(0)
    for lab, (source, block, per) in TESTS.items():
        node, flat, nx, v, air = rows(source)
        b = np.unique((flat // nx // block) * nx + flat % nx // block, return_inverse=True)[1]
        d = pd.DataFrame(dict(node=node, b=b, v=v) | air).groupby(["node", "b"]).median().reset_index()
        t, bl, w0 = when[d.node], d.b.to_numpy(), 1 / np.bincount(d.node)[d.node]
        q = np.unique(np.floor(t * per), return_inverse=True)[1]
        passes = np.bincount(bl)
        out |= {f"{lab}_block_m": 250 * block, f"{lab}_passes": int(np.unique(d.node).size), f"{lab}_blocks": int(passes.size), f"{lab}_blocks_with_two_or_more_passes": int((passes > 1).sum()),
                f"{lab}_block_heights": int(len(d)), f"{lab}_first_year": round(float(t.min()), 2), f"{lab}_last_year": round(float(t.max()), 2)}
        for m in air:
            a = d[m].to_numpy()

            def fit(w):
                s = np.maximum(np.bincount(bl, w), 1e-30)
                free = lambda c: c - (np.bincount(bl, w * c) / s)[bl]  # noqa: E731
                x, y = np.stack([free(c) for c in (a, t - 2017, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t))], 1), free(d.v.to_numpy())
                c = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * y))
                return c, y - x @ c
            keep = np.ones(len(d))
            for _ in range(6):
                c, e = fit(w0 * keep)
                keep = (np.abs(e) < 3.5 * nmad(e)) * 1.0
            K = q.max() + 1
            s = np.std([fit(w0 * keep * np.bincount(rng.integers(0, K, K), minlength=K)[q])[0] for _ in range(draws)], 0)
            out |= {f"{lab}_slope_on_{m}_air": float(c[0]), f"{lab}_slope_on_{m}_air_sd": float(s[0]), f"{lab}_trend_minus_{m}_air_m_yr": float(c[1]), f"{lab}_trend_minus_{m}_air_sd_m_yr": float(s[1])}
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    import beardmore_values as bv
    nodes = pd.read_parquet(bv.P.processed / bv.GRAPH0 / "nodes.parquet")
    print(json.dumps(slopes(lambda s: bv.shelf_rows(nodes, s, floating=False), bv.decimal_year(nodes)), indent=1))
