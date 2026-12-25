"""Two halves of a graph's strips that share no satellite image (stereo_melt's interpreter, from ``examples/``)::

    $PY -m shelves.image_halves --shelf beardmore_shelf --graph <epoch graph folder> --package <package.npz>

Strips made from a common image carry its errors together. ``run_trunk.py --split`` deals strips alternately in time, so a campaign of many pairs from few
images lands in both halves and its errors look like signal. Here strips linked through any image stay together and the groups are dealt in time so that
the heights balance; a group with more than ``--large`` of all heights is itself cut between images: every image goes to one side and the strips that
would join the two sides are left out of both halves (of 4000 random cuts the one that leaves most cells covered on both sides, then most heights).
Laser passes that enter the solve (``--also``) are dealt alternately in time. Writes ``processed/<shelf>_image_halves_{A,B}.npz``: the observations each half
leaves out, for ``run_trunk.py --drop-rows`` (with ``--split full``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import stereo_melt.envsetup  # noqa: F401
from shelves import config


def groups(ids):
    """Number of the linked group of every strip; ``ids``: the images of each."""
    images = {i: a for a, i in enumerate(sorted({i for q in ids for i in q}))}
    r = np.repeat(np.arange(len(ids)), [len(q) for q in ids])
    c = np.array([images[i] for q in ids for i in q]) + len(ids)
    n = len(ids) + len(images)
    return connected_components(coo_matrix((np.ones(r.size), (r, c)), shape=(n, n)), directed=False)[1][:len(ids)]


def cut(ids, cells, heights, tries=4000, seed=0):
    """Side (0, 1) of every strip of one linked group, -1 for the strips that would join the sides."""
    images = sorted({i for q in ids for i in q})
    pair = np.array([[images.index(i) for i in (q[0], q[-1])] for q in ids])
    n = max(int(c.max()) for c in cells) + 1
    M = np.zeros((len(ids), n), np.float32)
    for a, c in enumerate(cells):
        M[a, c] = 1
    seen = M.any(0)
    rng, best = np.random.default_rng(seed), (-1,)
    for _ in range(tries):
        side = rng.permutation(np.arange(len(images)) % 2)[pair]
        s = np.where(side[:, 0] == side[:, 1], side[:, 0], -1)
        cover = np.minimum(M[s == 0].sum(0), 3) + np.minimum(M[s == 1].sum(0), 3), (M[s == 0].any(0) & M[s == 1].any(0))[seen].mean()
        score = cover[1] + 0.1 * cover[0][seen].mean() / 6 + 0.1 * heights[s >= 0].sum() / heights.sum()
        if score > best[0]:
            best = (score, s, cover[1])
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shelf", required=True)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--large", type=float, default=0.1)
    ap.add_argument("--also", nargs="*", default=["glas"])
    a = ap.parse_args()
    P = config.paths(a.shelf)
    n = pd.read_parquet(a.graph / "nodes.parquet")
    o, pix, k = np.load(a.graph / "observations.npz"), np.load(a.graph / "pixels.npz"), np.load(a.package)
    r0, r1, c0, c1 = k["window"]
    ny, nx = pix["y"].size, pix["x"].size
    fl = np.zeros((ny, nx), bool)
    fl[r0:r1, c0:c1] = k["domain"]
    flat = pix["flat_index"][o["pixel"]]
    on = fl.ravel()[flat]
    node, flat = o["node"][on], flat[on]
    coarse = (flat // nx // 8) * (nx // 8 + 1) + flat % nx // 8                       # 2 km cells
    st = n[n.source == "strip"].copy()
    st["heights"] = np.bincount(node, minlength=len(n))[st.index]
    st = st[st.heights > 0].sort_values("time", kind="stable")
    ids = st.dem_id.str.findall(r"1[0-9A-F]{15}").tolist()
    st["group"], st["half"] = groups(ids), -1
    order = np.argsort(node, kind="stable")
    lo, hi = np.searchsorted(node[order], [st.index, st.index + 1])
    cells = [np.unique(coarse[order[p:q]]) for p, q in zip(lo, hi)]
    total, tot = st.heights.sum(), np.zeros(2)
    size = st.groupby("group").heights.sum()
    for g in size.index[size > a.large * total]:
        m = np.flatnonzero(st.group == g)
        s, both = cut([ids[i] for i in m], [cells[i] for i in m], st.heights.to_numpy()[m])
        st.iloc[m, st.columns.get_loc("half")] = s
        tot += [st.heights.to_numpy()[m][s == j].sum() for j in (0, 1)]
        print(f"group of {m.size} strips, {len({i for j in m for i in ids[j]})} images, {st.time.iloc[m].min():%b %Y}: cut into {(s == 0).sum()} + {(s == 1).sum()}, {(s < 0).sum()} left out "
              f"({st.heights.to_numpy()[m][s < 0].sum() / total:.0%} of all heights); {both:.0%} of its cells seen from both sides")
    for g in st[st.half < 0].drop_duplicates("group").group:
        if size[g] > a.large * total:
            continue
        m = st.group == g
        j = int(tot[1] < tot[0])
        st.loc[m, "half"] = j
        tot[j] += size[g]
    image = {s: {i for q, h in zip(ids, st.half) if h == j for i in q} for j, s in enumerate("AB")}
    print(f"{len(st)} strips on the shelf: A {(st.half == 0).sum()}, B {(st.half == 1).sum()}, neither {(st.half < 0).sum()}; heights A {tot[0] / total:.0%}, B {tot[1] / total:.0%}; images in both: {len(image['A'] & image['B'])}")
    side = np.full(len(n), -2)                                                       # -2: not a matter of the halves
    side[st.index] = st.half
    for q in a.also:
        i = n[n.source == q].sort_values("time", kind="stable").index
        side[i] = np.arange(i.size) % 2
    for j, s in enumerate("AB"):
        f = P.processed / f"{a.shelf}_image_halves_{s}.npz"
        np.savez(f, obs=np.flatnonzero(~np.isin(side[o["node"]], (-2, j))))
        print("wrote", f)
    st.groupby([st.time.dt.year, "half"]).heights.sum().unstack().fillna(0).astype(int).T.to_string(sys.stdout)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
