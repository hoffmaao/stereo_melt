"""Melt maps of a shelf side by side: runs of graph_melt and maps from elsewhere, raw cells, LADDIE colours (negative = melt)::

    $PY -m shelves.fig_melt_maps OUT.png --shelf beardmore_shelf --panels _floating _budget _layer --titles "floating" "production" "layer" \
        [--panels ... "Adusumilli=FILE:VAR:-1.0893"] [--columns 3] [--vmax 10] [--zoom x0 x1 y0 y1]

A panel is a run label (after ``<shelf>_full_sequential_<res>m``), ``LABEL@fixed`` (the fixed map the same run finds without a travelling part),
``LABEL@moving:YEAR`` (the part that travels with the ice, that year), ``LABEL@noise`` (half the difference of its half-stack runs, cell by cell),
``LABEL-LABEL2`` (their difference) or ``NAME=FILE:VAR[:SCALE]`` (any map in an xarray file, on the cells of the first run).
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion

from shelves import config
from shelves.score_melt import RHO_I, load, nmad
from stereo_melt.colormaps import add_melt_colorbar, melt_cmap, melt_norm


def panel(spec, base, first):
    """``(field, mask, x, y, kind)``; kind "melt" carries a flux in its title."""
    if "=" in spec:
        import xarray as xr
        path, var, *sc = spec.split("=", 1)[1].split(":")
        v = xr.open_dataset(path)[var].squeeze().interp(x=xr.DataArray(first["x"], dims="x"), y=xr.DataArray(first["y"], dims="y"), method="nearest").transpose("y", "x").values
        return v * (float(sc[0]) if sc else 1.0), first["mask"], first["x"], first["y"], "melt"
    lab, _, what = spec.partition("@")
    if "-" in lab.strip("-") and not what:
        p, q = (load(base + s) for s in lab.split("-", 1))
        return p["melt"] - q["melt"], p["mask"], p["x"], p["y"], "difference"
    r = load(base + lab)
    if r is None:
        raise SystemExit(f"no run {base + lab}")
    f, kind = r["melt"], "melt"
    if what == "fixed":
        f = r["fixed_only"]
    elif what.startswith("moving"):
        t = np.load(r["dir"] / "result.npz", allow_pickle=True)["knots"]
        f, kind = r["moving"][int(np.argmin(np.abs(t - float(what.split(":")[1]))))], "difference"
    elif what == "noise":
        f, kind = 0.5 * (load(base + lab + "_A")["melt"] - load(base + lab + "_B")["melt"]), "noise"
    return f, r["mask"], r["x"], r["y"], kind


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("out")
    ap.add_argument("--panels", nargs="+", required=True)
    ap.add_argument("--titles", nargs="*", default=[])
    ap.add_argument("--res", type=int, default=500)
    ap.add_argument("--columns", type=int, default=3)
    ap.add_argument("--vmax", type=float, default=10.0)
    ap.add_argument("--width", type=float, default=6.0, help="inches a panel")
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--zoom", type=float, nargs=4, default=None, help="x0 x1 y0 y1 (km)")
    ap.add_argument("--suptitle", default=None)
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    base = f"{P.shelf.name}_full_sequential_{a.res}m"
    first = load(base + next(p for p in a.panels if "=" not in p).split("@")[0].split("-")[0])
    X = [panel(p, base, first) for p in a.panels]
    jj, ii = np.nonzero(first["mask"])
    x, y = first["x"] / 1e3, first["y"] / 1e3
    lim = a.zoom or (x[ii].min() - 2, x[ii].max() + 2, y[jj].min() - 2, y[jj].max() + 2)
    n = min(a.columns, len(X))
    rows = int(np.ceil(len(X) / n))
    asp = (lim[3] - lim[2]) / (lim[1] - lim[0])
    fig, ax = plt.subplots(rows, n, figsize=(a.width * n + 1.1, rows * (a.width * asp + .5)), layout="constrained", squeeze=False)
    for q in ax.ravel()[len(X):]:
        q.set_axis_off()
    for i, (q, (f, m, xx, yy, kind)) in enumerate(zip(ax.ravel(), X)):
        dx = abs(float(xx[1] - xx[0]))
        ext = ((xx.min() - dx / 2) / 1e3, (xx.max() + dx / 2) / 1e3, (yy.min() - dx / 2) / 1e3, (yy.max() + dx / 2) / 1e3)
        g = np.where(m, f, np.nan)
        im = q.imshow(g if yy[0] > yy[-1] else g[::-1], cmap=melt_cmap(), norm=melt_norm(vmax=a.vmax), extent=ext, origin="upper", interpolation="nearest")
        q.set(xlim=lim[:2], ylim=lim[2:])
        q.set_facecolor("0.93")
        q.tick_params(labelsize=9)
        t = a.titles[i] if i < len(a.titles) else a.panels[i].strip("_")
        e = g[binary_erosion(m, iterations=2)]                                      # as score_melt.py: without the outermost two cells
        t += {"melt": f"\n{np.nansum(g) * dx ** 2 * RHO_I / 1e12:+.2f} Gt/yr, median {np.nanmedian(g):+.2f} m/yr",
              "noise": f"\nrms {np.sqrt(np.nanmean(e ** 2)):.2f}, NMAD {nmad(e):.2f} m/yr"}.get(kind, "")
        q.set_title(t, fontsize=12)
        if i % n:
            q.set_yticklabels([])
        if i + n < len(X):
            q.set_xticklabels([])
    add_melt_colorbar(fig, im, ax=ax, shrink=.8, pad=.01)
    if a.suptitle:
        fig.suptitle(a.suptitle, fontsize=13)
    fig.savefig(a.out, dpi=a.dpi)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
