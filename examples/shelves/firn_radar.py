"""Firn air content that lets the floating surface agree with the radar thickness (25 Dec 2026).

The thickness of floating ice is ``H = r (h - d)`` with ``r`` about 9.4: a metre too much air ``d`` and the ice is 9 m too thin. IMAU-FDM's mean air leaves the shelves of the Amundsen and
Bellingshausen Seas thinner than IceBridge's radar measured them, by 10-20 m (Getz, Cosgrove, Abbot, Venable) to 40-60 m (Dotson and Crosson, Thwaites, Bach, Beardmore's mouth). Where the ice comes in
with its true thickness that step stands along the grounding line as melt. So the model's field gets a smooth one on top, a mean and what departs from it over about 100 km, kriged from squares of 5 km
with radar; every flight has an error of its own. The parts of a big shelf share their squares (``--also``), so that the field has no step where they meet::

    $PY -m shelves.firn_radar --package <package>.npz --picks <shelf>/data/opr_picks.parquet            # -> <package>_rfirn.npz: firn and H_obs with the new field, everything else as it was

Two judges chose the smoothness. In blocks of 30 km without radar (ten shelves and the Ross) the thickness misses the radar by 24 m rms (IMAU-FDM as it is 37 m, moved by one number 29 m), and between 40
and 150 km no reach does better. On the Ross, where phase-sensitive radars measured the melt, a rough field (exponential, or 40 km) turns the flight lines into melt of tenths of a metre a year; from
60-100 km on the map agrees with the 18 sites as well as before (typically within 0.04-0.06 m/yr). BedMachine's own firn field fits the flights no better there and costs 0.2 m/yr: its nodes lie 10 km apart.

On the Ross itself, hundreds of km wide, the model's air is right far from the grounded margin and wrong next to it: within 20 km of grounded ice the radar asks for 4-7 m less (scatter 5-7 m), beyond 80 km for .3 m (1.5-2.4 m). There the
field's size falls with the distance from grounded ice (``--wide``): at the 18 sites the map then misses by .168 m/yr rms and .039 typically (same size everywhere .185 and .055, the model alone .179 and
.061), and unseen thickness is predicted as well as before.

The change of the firn with time (firn_changes.py) is in the heights and not touched here. ``--test`` writes no package.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")                  # small matrices: more threads only wait for each other
import stereo_melt.envsetup  # noqa: E402,F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from pig.compare_radar_thickness import N_ICE

EDGE = 3000.0                                                  # m: picks closer to the edge of the floating ice stay out (the ground, or the front, bends the surface there)
YEARS = 4.0                                                    # surface heights this many years around a flight give the surface at its time (a line, outliers out)
SQUARE, LEAST = 5000.0, 4                                      # m; cells with radar a square needs
REACH, FIELD, MEAN = 100.0, 4.0, 8.0                           # km, m, m: reach (Matern 3/2) and size of the field on top of the model's, prior width of its mean
WIDE = (1.0, 5.0, 40.0)                                        # with --wide: size of the field far from grounded ice and next to it (m), and the distance over which it falls (km)
FLIGHT, NOISE, PICK = 1.0, 1.8, 4.0                            # m of air: error a flight's year has everywhere; what a square misses in any case; per root of its cells


def demand(z, picks, edge=EDGE):
    """The air that would make surface and radar agree, cell by cell and flight year: ``(r h - T) / (r - 1/n)`` with the sounder's thickness ``T = H + d/n``."""
    x, y, t, m, H, firn = z["x"], z["y"], z["t_yr"], z["domain"].astype(bool), z["H_obs"], z["firn"]
    r, dx = float(z["rho_w"] / (z["rho_w"] - z["rho_i"])), abs(x[1] - x[0])
    p = pd.read_parquet(picks)
    p = p[np.isfinite(p.thickness) & (p.thickness > 30)]
    i, j = np.rint((p.y.to_numpy() - y[0]) / (y[1] - y[0])).astype(int), np.rint((p.x.to_numpy() - x[0]) / (x[1] - x[0])).astype(int)
    k = (i >= 0) & (i < y.size) & (j >= 0) & (j < x.size)
    k[k] = (ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * dx)[i[k], j[k]] > edge
    day = pd.DatetimeIndex(p.time)
    q = pd.DataFrame(dict(i=i, j=j, t=np.asarray(day.year + day.dayofyear / 365.25), T=p.thickness.to_numpy()))[k]
    q["year"] = np.round(q.t).astype(int)
    q = q.groupby(["i", "j", "year"]).median().reset_index()
    out = []
    for _, g in q.groupby("year"):
        ii, jj = g.i.to_numpy(), g.j.to_numpy()
        if t.size == 1:                                        # a package for altimetry alone holds the REMA mosaic
            out.append(g.assign(H=H[0][ii, jj], x=x[jj], y=y[ii], now=firn[ii, jj]))
            continue
        w = np.flatnonzero(np.abs(t - g.t.median()) < YEARS)
        if w.size < 10:
            continue
        h, tt = np.stack([H[n][ii, jj] for n in w]).astype(float), (t[w] - g.t.median())[:, None]
        mid = np.nanmedian(h, 0)
        h[np.abs(h - mid) > 3 * (1.4826 * np.nanmedian(np.abs(h - mid), 0) + 3)] = np.nan
        n, tb = np.isfinite(h).sum(0), np.where(np.isfinite(h), tt, np.nan)
        mt, mh = np.nanmean(tb, 0), np.nanmean(h, 0)
        fall = np.clip(np.nansum((tb - mt) * (h - mh), 0) / np.maximum(np.nansum((tb - mt) ** 2, 0), 1.0), -40, 40)
        out.append(g.assign(H=np.where(n >= 8, mh - fall * mt, np.nan), x=x[jj], y=y[ii], now=firn[ii, jj]))
    if not out:
        return pd.DataFrame(columns=["i", "j", "year", "T", "H", "x", "y", "now", "air"], dtype=float), r
    q = pd.concat(out)
    q = q[np.isfinite(q.H)]
    q["air"] = (r * (q.H / r + q.now) - q["T"]) / (r - 1 / N_ICE)
    return q[(q.air > -5) & (q.air < 45)], r


def squares(q, model):
    """Medians over 5 km squares and flight years: ``more``, the air the radar asks for on top of the model's."""
    q = q.assign(more=q.air - model[q.i.astype(int), q.j.astype(int)], ka=q.x // SQUARE, kb=q.y // SQUARE)
    c = q.groupby(["ka", "kb", "year"]).agg(more=("more", "median"), x=("x", "mean"), y=("y", "mean"), n=("x", "size")).reset_index()
    return c[c.n >= LEAST].reset_index(drop=True)


TO_GROUND = None                                               # km to grounded ice as a function of (y, x) in m, once ``wide`` was called


def wide():
    """Let the size of the field fall with the distance from grounded ice (BedMachine's mask, every 2 km)."""
    import xarray as xr

    from shelves import config
    global TO_GROUND
    with xr.open_dataset(config.recipe.BEDMACHINE_NC) as b:
        q = b["mask"][::4, ::4].load()
    step = abs(float(q.x[1] - q.x[0])) / 1e3
    TO_GROUND = RegularGridInterpolator((q.y.values[::-1].astype(float), q.x.values.astype(float)), ndimage.distance_transform_edt(~np.isin(q.values, (1, 2, 4)))[::-1] * step, bounds_error=False, fill_value=0.0)


def size(p):
    """Sd of the field at points in km."""
    if TO_GROUND is None:
        return np.full(len(p), FIELD)
    far, near, fall = WIDE
    return far + (near - far) * np.exp(-TO_GROUND(np.asarray(p)[:, ::-1] * 1e3) / fall)


def covariance(a, b):
    """Of the field with its mean, between points in km."""
    d = np.sqrt(3) / REACH * np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return size(a)[:, None] * size(b)[None] * (1 + d) * np.exp(-d) + MEAN ** 2


def precision(c):
    p, year = c[["x", "y"]].to_numpy() / 1e3, c.year.to_numpy()
    return np.linalg.inv(covariance(p, p) + FLIGHT ** 2 * (year[:, None] == year[None]) + np.diag(NOISE ** 2 + PICK ** 2 / c.n.to_numpy()))


def correction(c, at):
    """What the squares say about the model's air, at points (m)."""
    if not len(c):
        return np.zeros(len(at))
    w = precision(c) @ c.more.to_numpy()
    return np.concatenate([covariance(p, c[["x", "y"]].to_numpy() / 1e3) @ w for p in np.array_split(np.asarray(at) / 1e3, max(len(at) // 4000, 1))])


def unseen(c, groups):
    """What is left in each square when the squares of the other groups predict it."""
    Q = precision(c)
    v, out = Q @ c.more.to_numpy(), np.zeros(len(c))
    for g in np.unique(groups):
        k = np.flatnonzero(groups == g)
        out[k] = np.linalg.solve(Q[np.ix_(k, k)], v[k])
    return out


def clean(c):
    """Without the squares that their neighbours do not believe (wrong picks, ice that does not float)."""
    for _ in range(3):
        if len(c) < 6:
            break
        rest = unseen(c, np.arange(len(c)))
        far = np.abs(rest - np.median(rest)) > np.maximum(4 * 1.4826 * np.median(np.abs(rest - np.median(rest))), 4.0)
        if not far.any():
            break
        c = c[~far].reset_index(drop=True)
    return c


def main() -> int:
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--model", choices=("imau", "gemb"), default=None, help="this model's mean air under the field (default: the package's own firn, IMAU-FDM's on the shelves of registry.py)")
    ap.add_argument("--also", nargs="*", default=[], metavar="PACKAGE=PICKS", help="the other parts of the same shelf: with their radar too, all parts get one field")
    ap.add_argument("--wide", action="store_true", help="a shelf hundreds of km wide (the Ross): the field's size falls with the distance from grounded ice")
    ap.add_argument("--out", default=None)
    ap.add_argument("--field", default=None, help="also write the field and the squares here (npz)")
    ap.add_argument("--test", action="store_true", help="no new package")
    a = ap.parse_args()
    t0, k = time.time(), dict(np.load(a.package))
    if a.wide:
        wide()
    x, y, m, old = k["x"], k["y"], k["domain"].astype(bool), k["firn"].astype(float)

    def mean_air(z):
        if not a.model:
            return z["firn"].astype(float)
        from shelves.static_fields import firn_field
        return firn_field(a.model, z["x"], z["y"], z["firn"].astype(float))

    model = mean_air(k)
    q, r = demand(k, a.picks)
    c = [squares(q, model)]
    for other in a.also:
        z = np.load(other.split("=")[0])
        c.append(squares(demand(z, other.split("=")[1])[0], mean_air(z)))
    c = pd.concat(c).drop_duplicates(["ka", "kb", "year"]).reset_index(drop=True)
    n, c = len(c), clean(c)
    ys, xs = (np.unique(np.r_[np.arange(0, v.size, 4), v.size - 1]) for v in (y, x))
    f = correction(c, np.c_[np.tile(x[xs], ys.size), np.repeat(y[ys], xs.size)]).reshape(ys.size, xs.size)
    new = np.maximum(model + RegularGridInterpolator((ys, xs), f)(tuple(np.meshgrid(np.arange(y.size), np.arange(x.size), indexing="ij"))), 0.5)
    say = lambda v: f"{np.median(v):+.0f} m, rms {np.sqrt(np.mean(np.clip(v, -100, 100) ** 2)):.0f}" if len(v) else "none"      # noqa: E731
    miss = lambda field: ((q.air - field[q.i.astype(int), q.j.astype(int)]) * (r - 1 / N_ICE)).to_numpy()      # noqa: E731
    block = ((c.x // 30e3) * 100000 + c.y // 30e3).to_numpy()
    left = unseen(c, block) * (r - 1 / N_ICE) if np.unique(block).size > 2 else np.zeros(0)
    pc = lambda v: "|".join(f"{u:.1f}" for u in np.percentile(v[m], (5, 50, 95)))      # noqa: E731
    print(f"{len(q)} cells with radar ({', '.join(f'{int(u)}: {v}' for u, v in q.year.value_counts().sort_index().items())}), {n} squares{f' with those of {len(a.also)} other parts' if a.also else ''}, {n - len(c)} of them left out\n"
          f"thickness minus radar, median and rms: as it was {say(miss(old))}{f'; {a.model} as it is {say(miss(model))}' if a.model else ''}; new {say(miss(new))}; squares in blocks of 30 km not seen {say(left)}\n"
          f"firn air over the floating ice, 5|50|95 %: {pc(old)} -> {pc(new)} m; thickness changes by {pc(r * (old - new))} m")
    if a.field:
        np.savez_compressed(a.field, x=x, y=y, mask=m, old=old, model=model, firn=new, squares=c[["x", "y", "more", "year", "n"]].to_numpy())
    if a.test:
        return 0
    k["H_obs"] = k["H_obs"] - (r * (new - old)).astype(np.float32)[None]
    k["firn"] = new.astype(k["firn"].dtype)
    out = a.out or a.package.replace(".npz", "_rfirn.npz")
    np.savez(out + ".part.npz", **k)
    os.replace(out + ".part.npz", out)
    print(f"wrote {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
