"""Floating ice a shelf kept through the whole window (cells it lost to calving are not shelf).

Pine Island's mask (:mod:`pig.build_min_extent_mask`): BedMachine floating ice, present in every Greene et al. (2022)
coastline of the window, and never read as open water (surface under 5 m) by two or more aligned strips::

    $PY -m shelves.build_min_extent_mask --shelf thwaites --tag all_corrected

``--no-ocean-test`` for a sector without a calving front: there a surface under 5 m is a bad strip. ``--tag`` names a stack of heights above the sea surface: the corrected one before the epoch graph has run, the graph's
own afterwards. Uncorrected strips (metres off before the graph) do not vote where aligned ones are there. In a stack of strips as PGC delivers them each one votes after its own offset
from the cells' medians has come out, and those more than 10 m off or with more than 8 m of scatter do not: raw, they took 440 km2 off Thwaites instead of 250, among it the trunk at the
grounding line. Writes ``<shelf>_min_extent_<res>m_<tag>_<window>.nc``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.colors import ListedColormap

from pig.run_melt import load_floating_mask
from shelves import config
from shelves.registry import get
from stereo_melt.io.greene import greene_min_extent_on_grid
from stereo_melt.shelf_extent import min_shelf_extent
from stereo_melt.stack import load_stack


MAX_OFFSET, MAX_SCATTER = 10.0, 8.0                            # m, strips as delivered: beyond these they do not vote


def own_offsets(z: np.ndarray, step: int = 3, least: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Median and scatter (NMAD) of every strip about the medians over the strips, on every ``step``-th cell seen by five or more; nan with fewer than ``least`` cells."""
    v = z[:, ::step, ::step].reshape(z.shape[0], -1)
    v = v[:, np.isfinite(v).sum(0) >= 5]
    med = np.concatenate([np.nanmedian(q, 0) for q in np.array_split(v, max(v.shape[1] // 20_000, 1), axis=1)]) if v.shape[1] else np.zeros(0)
    out = np.full((2, z.shape[0]), np.nan)
    for i, r in enumerate(v - med):
        r = r[np.isfinite(r)]
        if r.size >= least:
            out[:, i] = (m := np.median(r)), 1.4826 * np.median(np.abs(r - m))
    return out[0], out[1]


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--no-ocean-test", action="store_true")
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    stack = load_stack(P.stack(a.tag, a.res)).load()
    voters = stack.source_variant.values.astype(str) != "nocorr"
    if not voters.any() and not a.no_ocean_test:
        stack = stack.transpose("time", "y", "x")
        off, scatter = own_offsets(stack.values)
        voters = (np.abs(off) <= MAX_OFFSET) & (scatter <= MAX_SCATTER)
        q = np.nanpercentile(off, (5, 50, 95))
        print(f"strips as delivered: offsets from the cells' medians {q[0]:+.1f}/{q[1]:+.1f}/{q[2]:+.1f} m (5/50/95 %)", flush=True)
        stack = stack.copy(data=stack.values - np.nan_to_num(off)[:, None, None].astype(stack.dtype))
    floating = load_floating_mask(stack)
    greene = greene_min_extent_on_grid(stack, config.recipe.GREENE_ICEMASK_MAT, t0=P.shelf.window[0], t1=P.shelf.window[1])
    ext = min_shelf_extent(stack.isel(time=voters) if voters.any() else stack, floating, greene_extent=greene,
                           **({"min_hits": stack.sizes["time"] + 1} if a.no_ocean_test else {}))
    if P.shelf.parent:                                         # the shelf's ice beyond the part and its overlap is the neighbours' (shelves.parts)
        X, Y = np.meshgrid(stack.x.values, stack.y.values)
        other = shapely.contains_xy(get(P.shelf.parent).outline().buffer(-a.res), X, Y) & ~shapely.contains_xy(P.shelf.outline(), X, Y)
        ext = (ext.astype(bool) & ~other).assign_attrs(ext.attrs)
    km2 = (a.res / 1e3) ** 2
    ds = ext.astype(np.uint8).to_dataset(name="min_extent_mask")
    ds.min_extent_mask.attrs = dict(ext.attrs)
    out = P.stack(a.tag, a.res, "min_extent")
    ds.to_netcdf(out)
    at = ext.attrs
    print(f"{P.shelf.title}: floating {at['n_floating'] * km2:.0f} km2, lost to the ocean test {at['n_removed_ocean_test'] * km2:.0f}, to the "
          f"coastlines {at['n_removed_greene'] * km2:.0f}, kept {int(ext.sum()) * km2:.0f} km2 ({int(voters.sum())} strips vote)\nwrote {out}", flush=True)

    fl = np.asarray(floating, bool)
    cls = np.where(ext.values, 2, np.where(fl, 1, 0))
    x, y = stack.x.values / 1e3, stack.y.values / 1e3
    fig, ax = plt.subplots(figsize=(6.4, 7.4), layout="constrained")
    ax.imshow(cls, extent=(x[0], x[-1], y[-1], y[0]), cmap=ListedColormap(["0.92", "#c9432f", "#3465a8"]), vmin=-0.5, vmax=2.5)
    ax.set(title=f"{P.shelf.title}: floating through the window (blue), lost (red)", xlabel="x (km)", ylabel="y (km)")
    fig.savefig(P.figures / f"{P.shelf.name}_min_extent_{a.res}m_{a.tag}.png", dpi=200)
    return 0


if __name__ == "__main__":
    sys.exit(main())
