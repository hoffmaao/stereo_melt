"""Which recipe suits a shelf (:mod:`shelves.melt_tiles`): the one whose flotation run on wide cells predicts better the heights that no solve saw.

    $PY -m shelves.pick_recipe --shelf cosgrove --tag d16_imau         # compares <tag>fast and <tag>slow; the last line is the recipe

Unseen are CryoSat-2's points and the airborne laser (``--hold-out``). Squared misfits, capped at 3 m so that single bad heights do not decide, are compared pass by pass;
the errors are from resampling the passes. CryoSat-2 decides, because it covers the whole shelf in every year; the laser is printed beside it.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from shelves import config
from shelves.melt_tiles import folder

CAP = 3.0


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    both = {}
    for r in ("fast", "slow"):
        f = folder(P, argparse.Namespace(tag=a.tag + r), "floating_level", 500) / "heldout.npz"
        if f.exists():
            both[r] = pd.DataFrame({k: v for k, v in np.load(f).items() if k in ("node", "cell", "t", "z", "model")})
    if len(both) < 2:
        print(f"only {list(both)} ran\n{next(iter(both), 'none')}")
        return 0
    k = ["node", "cell", "t"]
    d = both["fast"].assign(n=both["fast"].groupby(k).cumcount()).merge(both["slow"].assign(n=both["slow"].groupby(k).cumcount()), on=[*k, "n"], suffixes=("_fast", "_slow"))
    graph = json.loads((P.processed / f"{P.shelf.name}_melt_{a.tag}fast.json").read_text())["graph"]
    d["source"] = pd.read_parquet(f"{graph}/nodes.parquet", columns=["source"]).source.to_numpy()[d.node]
    for r in ("fast", "slow"):
        d[r] = np.minimum((d[f"z_{r}"] - d[f"model_{r}"]) ** 2, CAP ** 2)
    d = d[np.isfinite(d.fast) & np.isfinite(d.slow)]
    rng, gain = np.random.default_rng(0), {}
    for s, g in d.groupby("source"):
        t = g.groupby("node")[["fast", "slow"]].sum().to_numpy()
        draw = t[rng.integers(0, len(t), (1000, len(t)))].sum(1)
        lo, hi = 100 * np.percentile(draw[:, 1] / draw[:, 0] - 1, (2.5, 97.5))
        gain[s] = 100 * (t[:, 1].sum() / t[:, 0].sum() - 1)
        nmad = [1.4826 * np.median(np.abs(g[f"z_{r}"] - g[f"model_{r}"])) for r in ("fast", "slow")]
        print(f"{P.shelf.title}, {s}: {len(g)} unseen heights of {len(t)} passes; slow against fast {gain[s]:+.1f} % [{lo:+.1f}, {hi:+.1f}] of the squared misfit; typical miss {nmad[0]:.3f} | {nmad[1]:.3f} m (fast | slow)")
    first = "ctempo" if "ctempo" in gain else next(iter(gain))
    print("slow" if gain[first] < 0 else "fast")
    return 0


if __name__ == "__main__":
    sys.exit(main())
