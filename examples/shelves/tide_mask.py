"""Where the ice really floats: the share of the ocean tide that ICESat-2 sees in the surface (24 Dec 2026).

BedMachine's grounding line is out of date or wrong in places (at Beardmore by up to 9 km), and ice that stands on its bed reads as floating ice hundreds of metres too thick. ICESat-2 passes the same cells again and again, and
floating ice rides the tide, ice on its bed does not::

    h(cell, t) = a_cell + b_cell t + alpha tide(t),      alpha = 0 grounded ... 1 afloat, one smooth map (Gaussian neighbourhoods)

    $PY -m shelves.tide_mask --shelf NAME --tag d16 --package <package>.npz --tide <tide layer>.npz          # -> <package>_tide.npz: x, y, alpha, sd, grounded; --trim: also the package without the grounded cells

On fast, thinning ice the share is too noisy to say what floats. So the last line reads ``usable: yes`` only where floating ice shows the tide (median .8-1.2, middle half of the cells no wider than .4) and grounded ice does not
(median below .3); --trim writes the package only then.

``grounded``: cells the package calls floating, joined to grounded ice, where the tide shows less than ``--least``; ground_zone.py takes the file as ``--grounded``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time

import numpy as np
import xarray as xr
from scipy import ndimage

from shelves import config
from shelves.build_epoch_graph import altimetry


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True, help="tag of the ICESat-2 stack")
    ap.add_argument("--package", required=True)
    ap.add_argument("--tide", required=True, help="tide layer of the package's epochs (graph_melt's export_tide_layer.py)")
    ap.add_argument("--reach", type=float, default=1000.0, help="Gaussian neighbourhood (m)")
    ap.add_argument("--least", type=float, default=0.2, help="grounded where the surface follows less than this share of the tide")
    ap.add_argument("--passes", type=int, default=6, help="passes a cell needs")
    ap.add_argument("--trim", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0, P = time.time(), config.paths(a.shelf, a.root)
    s = altimetry(P, a.tag, 250, "is2grid")
    T = np.load(a.tide, allow_pickle=True)
    row = {str(q): k for k, q in enumerate(T["dem_id"])}
    ids = s.dem_id.values.astype(str)
    s = s.isel(time=np.flatnonzero([i in row for i in ids]))
    n = np.array([row[i] for i in ids if i in row])
    x, y = s.x.values, s.y.values
    k, i, j = np.nonzero(np.isfinite(s.values))
    h = s.values[k, i, j].astype(float)
    t = ((s.time.values - np.datetime64("2021-07-01")) / np.timedelta64(1, "D") / 365.25)[k]
    jt, it = np.round((x - T["x"][0]) / (T["x"][1] - T["x"][0])).astype(int), np.round((y - T["y"][0]) / (T["y"][1] - T["y"][0])).astype(int)
    jt, it = np.clip(jt, 0, T["x"].size - 1), np.clip(it, 0, T["y"].size - 1)
    hc = T["hc_re"] + 1j * T["hc_im"]
    has = np.isfinite(hc).all(0) & (np.abs(hc).max(0) > 0)     # the model has no tide under grounded ice: the nearest one
    q = ndimage.distance_transform_edt(~has, return_distances=False, return_indices=True)
    ph = (T["P_re"] + 1j * T["P_im"])[n]
    tide = T["ibe"][n][k].astype(float)
    for c in range(hc.shape[0]):
        tide += np.real(ph[k, c] * hc[c][q[0], q[1]][it[i], jt[j]])
    w = np.nan_to_num(T["w_float"][it[i], jt[j]])              # the share the stack's correction took out
    v = h + w * tide
    cell = i * x.size + j
    size = x.size * y.size
    ok = np.bincount(cell, minlength=size)[cell] >= a.passes
    k, cell, v, t, tide = k[ok], cell[ok], v[ok], t[ok], tide[ok]
    print(f"{ids.size} passes, {v.size} heights in {np.unique(cell).size} cells; tide sd {tide.std():.2f} m ({time.time() - t0:.0f} s)", flush=True)
    add = lambda u: np.bincount(cell, u, size)                 # noqa: E731
    sg = a.reach / abs(x[1] - x[0])
    smooth = lambda u: ndimage.gaussian_filter(u.reshape(y.size, x.size), sg, mode="constant", truncate=3.5)  # noqa: E731

    def partial(u, c):
        """``u`` less its own weighted line in time, cell by cell."""
        s0, s1, s2, u0, u1 = add(c), add(c * t), add(c * t * t), add(c * u), add(c * u * t)
        det = s0 * s2 - s1 ** 2
        good = det > 1e-6 * s0 ** 2
        b = np.where(good, (s0 * u1 - s1 * u0) / np.where(good, det, 1), 0.0)
        return u - ((u0 - b * s1) / np.maximum(s0, 1e-12))[cell] - b[cell] * t

    def share(c, keep=None):
        c = c if keep is None else c * keep
        vv, qq = partial(v, c), partial(tide, c)
        num, den = smooth(add(c * vv * qq)), smooth(add(c * qq * qq))
        return np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan), den, vv, qq

    c = np.ones(v.size)
    for _ in range(8):
        alpha, den, vv, qq = share(c)
        e = vv - np.nan_to_num(alpha).ravel()[cell] * qq
        m = add(np.abs(e)) / np.maximum(add(np.ones(e.size)), 1) * 1.25 + 0.03
        m = m[cell]
        c = np.minimum(1, 1.5 * m / np.maximum(np.abs(e), 1e-6)) / m ** 2
    part = np.random.default_rng(0).integers(0, 10, s.sizes["time"])[k]                   # whole passes left out: their errors are common to all their cells
    J = np.stack([share(c, part != g)[0] for g in range(10)])
    sd = np.sqrt(np.nansum((J - np.nanmean(J, 0)) ** 2, 0) * 9 / 10)
    z = np.load(a.package)
    X, Y, dom = z["x"], z["y"], z["domain"].astype(bool)
    ii, jj = np.round((Y - y[0]) / (y[1] - y[0])).astype(int), np.round((X - x[0]) / (x[1] - x[0])).astype(int)
    inside = np.ix_(np.clip(ii, 0, y.size - 1), np.clip(jj, 0, x.size - 1))
    A, D = np.where(den > 1e-6, alpha, np.nan)[inside], np.where(den > 1e-6, sd, np.nan)[inside]
    low = dom & (A < a.least) & (A > -0.3) & (D < 0.2) & (A + 1.65 * D < 0.5)             # a share far below 0 or badly known says that the ice under the passes changed, not that it stands
    with xr.open_dataset(config.recipe.BEDMACHINE_NC) as b:                               # grounded ice and rock; not the sea or the next part of the shelf
        gr = np.isin(b["mask"].sel(x=X, y=Y, method="nearest").values, (1, 2, 4)) & ~dom
    lab, _ = ndimage.label(low | gr, np.ones((3, 3)))
    ground = low & np.isin(lab, np.unique(lab[gr]))
    ground &= ndimage.binary_opening(ground | gr, np.ones((3, 3)))                        # no threads of one or two cells
    lab, m = ndimage.label(ground)
    area = np.bincount(lab.ravel()) / 16.0
    ground &= area[lab] >= 1.0
    print(f"share of the tide: floating cells {np.nanpercentile(A[dom], [5, 25, 50, 75, 95]).round(2)}, grounded cells {np.nanpercentile(A[gr], [5, 25, 50, 75, 95]).round(2)}; its sd, median {np.nanmedian(D[dom]):.2f}\n"
          f"grounded by the tide inside the floating mask: {ground.sum() / 16:.1f} of {dom.sum() / 16:.0f} km2; beyond the mask {((A > 0.8) & (A - 1.65 * D > 0.5) & ~dom).sum() / 16:.0f} km2 ride the tide ({time.time() - t0:.0f} s)")
    for g in np.argsort(-area[1:])[:8] + 1 if m else ():
        if area[g] >= 1:
            u, r = np.nonzero(lab == g)
            print(f"  {area[g]:6.1f} km2 at {X[r].mean() / 1e3:.1f}, {Y[u].mean() / 1e3:.1f} km: share {np.nanmedian(A[u, r]):.2f} +- {np.nanmedian(D[u, r]):.2f}")
    (lo, mid, hi), still = np.nanpercentile(A[dom], [25, 50, 75]), np.nanmedian(A[gr])
    usable = bool(0.8 < mid < 1.2 and hi - lo <= 0.4 and still < 0.3 and np.nanmedian(D[dom]) < 0.2)
    out = a.out or a.package.replace(".npz", "_tide.npz")
    np.savez_compressed(out, x=X, y=Y, grounded=ground, alpha=A.astype(np.float32), sd=D.astype(np.float32), least=a.least, usable=usable)
    print(f"wrote {out}")
    if a.trim and usable:
        d = {f: z[f] for f in z.files}
        d["domain"] = dom & ~ground
        np.savez(a.package.replace(".npz", "_afloat.npz"), **d)
        print(f"wrote {a.package.replace('.npz', '_afloat.npz')} ({time.time() - t0:.0f} s)")
    print(f"usable: {'yes' if usable else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
