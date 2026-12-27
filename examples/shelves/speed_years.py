"""Each year's speed for the shelves whose solve has one velocity map (25 Dec 2026).

MEaSUREs' phase map (NSIDC-0754) shows the pattern of the flow with the least noise, but one speed for all years, from images of 1996-2018. MEaSUREs' yearly maps (NSIDC-0720, 1 km, July to June) are too noisy
for the stretching and good enough for the speed. What the ice brings in and carries on grows with the speed, and so does the melt that balances it. So the velocity of a year becomes the phase map times a factor
that changes slowly from place to place and from year to year, kriged from squares of 10 km::

    $PY -m shelves.speed_years --package PACKAGE.npz [--also OTHER_PART.npz ...]            # -> PACKAGE_years.npz: vx, vy at every 1 January, everything else as it was

The factor of a square is the slope of the yearly velocity on the used one, ``sum(v . u) / sum(u . u)`` over its cells, so noise does not make the ice faster. The parts of a big shelf share their squares
(``--also``) and get one field. ``--test`` leaves each year out in turn and writes nothing.

The judge of the reach: Joughin's quarterly mosaics on Dotson and Crosson, 2016-2023, which had no part in this. The phase map alone misses their speed by 38 m/yr (typical; 70 rms) and their thickness times
divergence, over squares of 2, 5, 10 and 20 km, by .85, .59, .47, .32 m/yr. With the factor (50 km) it is 28 (51) m/yr and .80, .58, .52, .21. The squares themselves ask for 15-20 km (marginal likelihood on four
shelves), but such a factor carries the yearly maps' own errors into the melt: 1.15, .92, .64, .17. One factor per year for the whole shelf leaves the speed worse (48 m/yr). Years left out: the shelf's mean speed is
predicted within 1.1 % (Stange, George VI) to 1.6 % (Wilkins, Dotson and Crosson); the phase map alone misses it by 4-9 %.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
import stereo_melt.envsetup  # noqa: E402,F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve, lapack

from shelves import config
from shelves.velocity import measures

YEARLY = Path(config.recipe.MEASURES_PHASE_NC).parents[2] / "NSIDC-0720" / os.environ.get("YEARLY", "amundsen_bellingshausen")      # v_<year>.npz: July of that year to June of the next (regional_tools/yearly_velocity.py); or ross
SQUARE, LEAST, SLOW, AROUND = 10e3, 30, 50.0, 20e3             # m; cells of 1 km a square needs; m/yr, slower squares do not count; m around the grids
MEAN, PLACE, TIME, BOTH = 0.15, 0.06, 0.04, 0.04               # sd of the factor: one number for the shelf, what differs from place to place, from year to year, and both
REACH, SPAN = 50.0, 6.0                                        # km and years (Matern 3/2)
NOISE, ERROR, YEAR = 0.01, 10.0, 0.01                          # of a square's factor: in any case; m/yr over its speed; common to a year's map


def matern(d, reach):
    d = np.sqrt(3) * np.abs(d) / reach
    return (1 + d) * np.exp(-d)


def around(grids):
    """The cells of the yearly maps within ``AROUND`` of the floating ice of the grids ``(x, y, domain)``: their window in the maps, and which cells of it count."""
    with np.load(next(iter(sorted(YEARLY.glob("v_*.npz"))))) as z:
        X, Y = z["x"], z["y"]
    x0, x1, y0, y1 = (f(f(g[k]) for g in grids) + s * AROUND for k, f, s in ((0, min, -1), (0, max, 1), (1, min, -1), (1, max, 1)))
    j, i = np.flatnonzero((X >= x0) & (X <= x1)), np.flatnonzero((Y >= y0) & (Y <= y1))
    x, y, on = X[j], Y[i], np.zeros((i.size, j.size), bool)
    for gx, gy, m in grids:
        p, q = np.nonzero(m)
        k, n = np.rint((gy[p] - y[0]) / (y[1] - y[0])).astype(int), np.rint((gx[q] - x[0]) / (x[1] - x[0])).astype(int)
        ok = (k >= 0) & (k < y.size) & (n >= 0) & (n < x.size)
        on[k[ok], n[ok]] = True
    return x, y, np.s_[i[0]:i[-1] + 1, j[0]:j[-1] + 1], ndimage.distance_transform_edt(~on) * abs(x[1] - x[0]) <= AROUND


def squares(grids):
    """``x, y (m), t (year), factor, speed, cells`` of every square and year near the floating ice of the grids."""
    x, y, w, on = around(grids)
    u, v = measures(x, y)[:2]
    ka, kb = np.meshgrid(x // SQUARE, y // SQUARE)
    key = np.unique(ka * 1e5 + kb, return_inverse=True)[1].reshape(ka.shape)
    X, Y = np.meshgrid(x, y)
    out = []
    for f in sorted(YEARLY.glob("v_*.npz")):
        with np.load(f) as z:
            vx, vy = z["vx"][w].astype(float), z["vy"][w].astype(float)
        k = on & np.isfinite(vx * vy * u * v) & (np.hypot(vx, vy) > 0) & (np.hypot(u, v) > 0.5 * SLOW)
        s = lambda a: np.bincount(key[k], a[k], key.max() + 1)      # noqa: E731
        uu, uv, n = s(u ** 2 + v ** 2), s(vx * u + vy * v), np.bincount(key[k], minlength=key.max() + 1)
        g = (n >= LEAST) & (uu > n * SLOW ** 2)
        out.append(np.c_[s(X * (u ** 2 + v ** 2))[g] / uu[g], s(Y * (u ** 2 + v ** 2))[g] / uu[g], np.full(g.sum(), int(f.stem[2:]) + 1.0), uv[g] / uu[g], np.sqrt(uu[g] / n[g]), n[g]])
    return np.concatenate(out)


def covariance(a, b):
    """Of the factor between points (x, y in m, t in years)."""
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]) / 1e3
    s, t = matern(d, REACH), matern(a[:, None, 2] - b[None, :, 2], SPAN)
    return MEAN ** 2 + PLACE ** 2 * s + TIME ** 2 * t + BOTH ** 2 * s * t


def noise(c):
    return np.diag(NOISE ** 2 + (ERROR / c[:, 4]) ** 2) + YEAR ** 2 * (c[:, None, 2] == c[None, :, 2])


def clean(c, most=4.0):
    """Without the squares that the others do not believe."""
    C = covariance(c, c) + noise(c)
    for _ in range(4):
        L = lapack.dpotrf(C, lower=1)[0]
        r = cho_solve((L, True), c[:, 3] - 1) / np.sqrt(np.diag(lapack.dpotri(L, lower=1)[0]))      # what the others leave of each, over its sd
        bad = np.abs(r) > most * max(1.0, 1.4826 * np.median(np.abs(r)))
        if not bad.any():
            break
        c, C = c[~bad], C[np.ix_(~bad, ~bad)]
    return c


class Factor:
    """The factor at any place and time, with its sd."""
    def __init__(self, c):
        self.c, self.f = c, cho_factor(covariance(c, c) + noise(c), lower=True)
        self.w = cho_solve(self.f, c[:, 3] - 1)

    def __call__(self, p, years):
        """``(years, points)``: the space part of the covariance is the same for all years."""
        T = matern(np.asarray(years)[None] - self.c[:, 2:3], SPAN)
        w = self.w[:, None] * (PLACE ** 2 + BOTH ** 2 * T)
        q = [matern(np.hypot(k[:, None, 0] - self.c[None, :, 0], k[:, None, 1] - self.c[None, :, 1]) / 1e3, REACH) @ w for k in np.array_split(p, max(len(p) // 3000, 1))]
        return 1 + (np.concatenate(q) + self.w @ (MEAN ** 2 + TIME ** 2 * T)).T

    def mean_sd(self, p):
        """Sd of the mean over points."""
        a = np.concatenate([covariance(q, self.c) for q in np.array_split(p, max(len(p) // 3000, 1))]).mean(0)
        return float(np.sqrt(max(covariance(p, p).mean() - a @ cho_solve(self.f, a), 0.0)))


def left_out(c):
    """Every year from the others: rms of what is left of the squares' factors (weighted by their speed) and of the year's mean, with the map alone and with the kriged factor."""
    C, w, out = covariance(c, c) + noise(c), 1 / (NOISE ** 2 + (ERROR / c[:, 4]) ** 2), []
    for t in np.unique(c[:, 2]):
        a, b = c[:, 2] == t, c[:, 2] != t
        if a.sum() < 8:
            continue
        r = c[a, 3] - 1, c[a, 3] - 1 - C[np.ix_(a, b)] @ np.linalg.solve(C[np.ix_(b, b)], c[b, 3] - 1)
        out.append([np.average(q ** p, weights=w[a]) ** (2 / p) for p in (2, 1) for q in r])
    return np.sqrt(np.mean(out, 0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--also", type=Path, nargs="*", default=[], help="packages of the other parts of the same shelf: their squares count too, all parts get one field")
    ap.add_argument("--squares", type=Path, default=None, help="the good squares of the whole shelf (npz): read if it is there, else written, so that its parts need them only once")
    ap.add_argument("--first", type=int, default=2010)
    ap.add_argument("--last", type=int, default=2025)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--field", type=Path, default=None, help="also write the squares and the factor every 2 km here (npz)")
    ap.add_argument("--test", action="store_true", help="leave each year out in turn, no new package")
    a = ap.parse_args()
    t0, k, grids = time.time(), dict(np.load(a.package)), []
    if k["vx"].shape[0] != 1:
        raise SystemExit("this package carries a velocity that changes in time")
    if a.squares and a.squares.exists():
        with np.load(a.squares) as z:
            every, c = z["every"], z["good"]
    else:
        for f in (a.package, *a.also):
            with np.load(f) as z:
                grids.append((z["x"], z["y"], z["domain"].astype(bool)))
        every = squares(grids)
        c = clean(every)
        if a.squares:
            np.savez(a.squares, every=every, good=c)
    print(f"{len(every)} squares x years, {len(every) - len(c)} left out as wrong; median factor by year (July to June): "
          + ", ".join(f"{int(t) - 1} {np.average(c[c[:, 2] == t, 3], weights=1 / (NOISE ** 2 + (ERROR / c[c[:, 2] == t, 4]) ** 2)):.3f}" for t in np.unique(c[:, 2])))
    if a.test:
        r = left_out(c)
        print(f"years left out: the factor of a square misses by {r[0]:.3f} with the map alone, {r[1]:.3f} kriged; the mean of a year by {r[2]:.3f} and {r[3]:.3f} ({time.time() - t0:.0f} s)")
        return 0
    x, y, m, years = k["x"], k["y"], k["domain"].astype(bool), np.arange(a.first, a.last + 1, dtype=float)
    step = max(int(round(2000.0 / abs(x[1] - x[0]))), 1)
    ys, xs = (np.unique(np.r_[np.arange(0, v.size, step), v.size - 1]) for v in (y, x))
    P = np.c_[np.tile(x[xs], ys.size), np.repeat(y[ys], xs.size)]
    F = Factor(c)
    q = F(P, years).reshape(years.size, ys.size, xs.size)
    at = tuple(np.meshgrid(np.arange(y.size), np.arange(x.size), indexing="ij"))
    full = np.stack([RegularGridInterpolator((ys, xs), f)(at) for f in q]).astype(np.float32)
    H, u, v = np.maximum(np.nanmedian(k["H_obs"][:: max(1, len(k["H_obs"]) // 60)], 0), 0), k["vx"][0].astype(float), k["vy"][0].astype(float)
    flux = np.where(m & np.isfinite(H), H * np.hypot(u, v), 0.0)
    i, j = np.unravel_index(np.random.default_rng(3).choice(flux.size, 4000, p=flux.ravel() / flux.sum()), flux.shape)
    sd = F.mean_sd(np.c_[x[j], y[i], np.random.default_rng(4).uniform(a.first, a.last, i.size)])
    mean = full.mean(0)
    more = np.nan_to_num(H * (u * np.gradient(mean, x, axis=1) + v * np.gradient(mean, y, axis=0)))
    print("factor over the floating ice, weighted by thickness times speed: " + ", ".join(f"{int(t)} {np.sum(f * flux) / flux.sum():.3f}" for t, f in zip(years, full))
          + f"; all years {np.sum(mean * flux) / flux.sum():.3f} +- {sd:.3f}; 5|50|95 % of the cells {'|'.join(f'{p:.3f}' for p in np.percentile(mean[m], (5, 50, 95)))}\n"
          f"its gradient adds {np.sqrt(np.mean(more[m] ** 2)):.2f} m/yr rms, {np.median(np.abs(more[m])):.2f} typical to the melt")
    if a.field:
        np.savez_compressed(a.field, x=x[xs], y=y[ys], years=years, factor=q, squares=c)
    k["vx"], k["vy"], k["vt_yr"] = full * k["vx"][:1], full * k["vy"][:1], years
    out = a.out or a.package.with_name(a.package.stem + "_years.npz")
    np.savez(str(out) + ".part.npz", **k, speed_sd=sd)
    os.replace(str(out) + ".part.npz", out)
    print(f"wrote {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
