"""What velocity, firn, the thickness at the grounding line and the noise of the heights leave open in a melt map, over squares of 2 km (25 Dec 2026).

    $PY -m shelves.melt_error --shelf venable --tag d16_imau      # -> processed/venable_melt_d16_imau_layer_error.npz (velocity, firn, streaks, inflow, noise, total: sd in m of ice a year; settled), .json

**Velocity.** A change du moves a steady melt map by div(H du). (1) Two more velocity maps are smoothed the way the used one was and brought to its speed over 10 km, so that a real speed-up between the years is
no error: ITS_LIVE's mean over 2015, 2017 ... and over 2016, 2019 ... where the solve used MEaSUREs' phase map; MEaSUREs and ITS_LIVE (every year with the same weight) where it used the quarterly Amundsen mosaics. With errors that have nothing to
do with each other, the variances V of the three differences give the used map's own, (V01 + V02 - V12) / 2, here within a few km around every cell. What the two halves of ITS_LIVE share counts as the used map's
error, sometimes far too much. (2) So with MEaSUREs the law from the Ross stands beside it: 1.92 times the rms, over 10 km, of what the stretching times the thickness changes between a smoothing over 3 and
over 8 km (calibrated on the vertical strain that radar measured at 29 sites; stokes_ensemble detail/feedback/ross/velocity_error.py). It counts real changes of the stretching as error. The smaller one is taken.
At the 29 sites that gives .22 m/yr rms, as found.

**Firn.** Draws from what the radar leaves open in the mean firn air (firn_radar.py), each as div(u r d), with the thickness of the ice that comes off the ground left as it is.

**Streaks.** Beside that smooth field the thickness from the surface misses the radar's by some 14 m that flights of different years share (thirteen shelves and parts of shelves with IceBridge radar, 25 Dec 2026): streaks that stay for 10 km
along the flow and 3 km across it, most likely firn with more or less air than its surroundings. Ice that moves through them seems to thicken or thin by 2 m a km, which is false melt of the speed times that. No flight tells about
the streaks a few km beside it, so they cannot be taken out, only counted. They cannot make more pattern than the map has (between 2 and about 10 km), which is the limit on smooth, slow shelves (Beardmore's mouth: .7 m a km).

**Inflow.** The error of the thickness on the grounded side of the line (ground_zone.py) times the speed across it, spread over the first square.

**Noise.** Half the difference between the maps from halves of the strips and passes: of the map itself (``melt_tiles run --splits A B``) or, where these are not solved, of its flotation form on cells twice as
wide (``melt_tiles halves``). Over 2 km squares, first | second: three tiles of Pine Island 1.75 | 1.73 m/yr, Beardmore .13 | .18; over 4 km on Pine Island the second is a third too small.

``settled``: -1 melting, 1 freezing, 0 where the mean over 2 km is smaller than twice the error. Not in it: snowfall, the firn's change with time, real changes of the melt within the years.

**The total** of the shelf's own ice (``total_error`` in the .json, Gt/yr): the same, summed over the shelf (errors of the velocity from the two other maps, or, where these cannot
be used, as if squares of 10 km knew nothing of each other), and what only a total feels: how far the speeds of the velocity maps differ as a whole, a tenth of
the snowfall (assumed), and what the heights leave open about the firn's change with time (registry: ``firn_open``). With quarterly velocities the speeds and the total are compared with ITS_LIVE alone, year by year, because
MEaSUREs' map is older and the ice has sped up since.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
import stereo_melt.envsetup  # noqa: E402,F401  (PROJ fix before pyproj imports)

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline

from shelves import config
from shelves import firn_radar as fr
from shelves.melt_report import gt, outline_of
from shelves.melt_tiles import GM, paths
from shelves.registry import MAIN_DIR, PARTS_DIR, get
from shelves.velocity import around, measures, smoothed

ITSLIVE = sorted((MAIN_DIR / "data/ITsLIVE").glob("ITS_LIVE_velocity_120m_RGI19A_*.nc"))
YEARS = {int(f.stem.split("_")[-2]): f for f in ITSLIVE}
LAW = 1.92                                                     # error over unrest of MEaSUREs' stretching, from the 29 radar sites on the Ross
SQUARE, NEAR, SPEED = 2e3, 3e3, 10e3                           # m: squares the error is for; reach of the average that makes a variance; over which speeds are made equal
STREAK, SLOPE = 14.0, 2.0e-3                                   # m of ice that the thickness from the surface misses the radar's by for years; the slope along the flow this makes over a square (10 km long, 3 km wide)
FLOOR, DRAWS, SAME = 0.1, 40, 1.5                              # least share of the used map's error in what it differs from the others by; draws; speeds may differ by this factor


def together(P, c):
    """Thickness, velocity, floating ice and the grounded side of the solve's package (of the parts' packages, each between its cuts) on one grid: ``x, y, H, u, v, on, ground, sd, dates, who`` (number of the part)."""
    sets = c.get("parts", {P.shelf.name: c})
    zs = {n: np.load(q["package"]) for n, q in sets.items()}
    x0, x1, y0, y1 = (f(z[k][i] for z in zs.values()) for f, k, i in ((min, "x", 0), (max, "x", -1), (min, "y", -1), (max, "y", 0)))
    res = float(abs(next(iter(zs.values()))["x"][1] - next(iter(zs.values()))["x"][0]))
    x, y = np.arange(x0, x1 + 1, res), np.arange(y1, y0 - 1, -res)
    out, on, dates = np.full((3, y.size, x.size), np.nan, np.float32), np.zeros((y.size, x.size), bool), 1
    ground, sd, who = np.zeros(on.shape, bool), np.full(on.shape, np.nan, np.float32), np.zeros(on.shape, np.int8)
    g = json.loads((PARTS_DIR / f"{P.shelf.name}.json").read_text()) if "parts" in c else None
    for n, z in zs.items():
        h, m = z["H_obs"], z["domain"].astype(bool)
        h, dates = np.nanmedian(h[:: max(1, len(h) // 60)], 0), max(dates, 1 if "speed_sd" in z.files else z["vx"].shape[0])      # one map times each year's factor (speed_years.py) has one pattern
        i, j = int(round((y1 - z["y"][0]) / res)), int(round((z["x"][0] - x0) / res))
        s = np.s_[i:i + m.shape[0], j:j + m.shape[1]]
        put = ~np.isfinite(out[1][s])
        if g:
            k, edge = int(n.rsplit("_p", 1)[1]), [-np.inf, *g["cuts"], np.inf]
            X, Y = np.meshgrid(z["x"], z["y"])
            q = (X - g["centre"][0]) * g["axis"][0] + (Y - g["centre"][1]) * g["axis"][1]
            put |= (q >= edge[k - 1]) & (q < edge[k])
        for a, b in zip(out, (h, np.nanmean(z["vx"], 0), np.nanmean(z["vy"], 0))):
            a[s] = np.where(put, b, a[s])
        on[s], who[s] = np.where(put, m, on[s]), np.where(put, list(zs).index(n), who[s])
        if sets[n].get("ground"):
            with np.load(sets[n]["ground"]) as q:
                ground[s], sd[s] = np.where(put, q["grounded"] & ~m, ground[s]), np.where(put, q["thickness_sd"], sd[s])
    return x, y, *out.astype(float), on, ground, sd, dates, who


def itslive(x, y, files, step: int = 8):
    """Mean of the yearly mosaics around the grid, every cell weighted by its error, on ``step`` of their 120 m cells."""
    total, weight = 0.0, 0.0
    for f in files:
        with xr.open_dataset(f) as d:
            d = d[["vx", "vy", "v_error"]].sel(**around(x, y)).load()
        w = 1 / np.maximum(d.v_error, 5.0).where(np.isfinite(d.vx) & np.isfinite(d.vy)) ** 2
        s = lambda q: q.fillna(0).coarsen(x=step, y=step, boundary="trim").sum()      # noqa: E731
        total, weight = total + s(d[["vx", "vy"]] * w), weight + s(w)
    return (total / weight.where(weight > 0)).rename(vx="VX", vy="VY")


def box(f, on, res, size=SQUARE):
    """Mean over the square around each cell of ``on``, from the cells that have a value."""
    n, m = max(1, int(round(size / res))), on & np.isfinite(f)
    w = ndimage.uniform_filter(m.astype(float), n)
    return np.where(on & (w > 0.5 / n ** 2), ndimage.uniform_filter(np.where(m, f, 0.0), n) / np.maximum(w, 1e-6), np.nan)


def near(f, on, res, sd):
    """Gaussian mean of the cells of ``on`` that have a value; where none is near enough, the nearest one that has a mean."""
    m = on & np.isfinite(f)
    w = ndimage.gaussian_filter(m.astype(float), sd / res)
    out = ndimage.gaussian_filter(np.where(m, f, 0.0), sd / res) / np.maximum(w, 1e-6)
    return out[tuple(ndimage.distance_transform_edt(w <= 1e-6, return_distances=False, return_indices=True))] if (on & (w <= 1e-6)).any() and (w > 1e-6).any() else out


def carried(H, u, v, on, x, y):
    """div(H u) from the thickness on the floating ice alone (its edge takes the nearest cell's)."""
    fill = H[tuple(ndimage.distance_transform_edt(~(on & np.isfinite(H)), return_distances=False, return_indices=True))]
    return fill * (np.gradient(u, x, axis=1) + np.gradient(v, y, axis=0)) + u * np.gradient(fill, x, axis=1) + v * np.gradient(fill, y, axis=0)


def year_by_year(x, y, packages, rule):
    """ITS_LIVE's yearly mosaics averaged with equal weights, and the ratio of the packages' speed to theirs in each of the years (over the ice faster than 200 m/yr)."""
    ours = []
    for f in packages:
        with np.load(f) as z:
            t, vx, vy, i, j = z["vt_yr"], z["vx"], z["vy"], int(round((y[0] - z["y"][0]) / (y[0] - y[1]))), int(round((z["x"][0] - x[0]) / (x[1] - x[0])))
            m = z["domain"].astype(bool)
            by = {n: np.hypot(np.nanmean(vx[k], 0), np.nanmean(vy[k], 0)) for n in YEARS for k in [(t >= n) & (t <= n + 1) if "speed_sd" in z.files else np.floor(t) == n] if k.any()}      # factors stand at 1 January
            ours.append((np.s_[i:i + m.shape[0], j:j + m.shape[1]], m, by))
    p, q, ratio = [], [], {}
    for n, f in YEARS.items():
        a, b = smoothed(itslive(x, y, [f]), x, y, *rule)[:2]
        p.append(a)
        q.append(b)
        up = down = 0.0
        for w, m, by in ours:
            if n in by:
                theirs = np.hypot(a[w], b[w])
                k = m & np.isfinite(by[n]) & np.isfinite(theirs) & (by[n] > 200)
                up, down = up + by[n][k].sum(), down + theirs[k].sum()
        if down:
            ratio[n] = float(up / down)
    return np.nanmean(p, 0), np.nanmean(q, 0), ratio


def velocity(x, y, H, u, v, on, dates, own, of_total, packages=()):
    """Sd of the melt over the squares from the used velocity, and what each of the other two maps would change."""
    res = abs(x[1] - x[0])
    if dates == 1:
        rule = (3e3, 0.15, 12e3)
        others = {"ITS_LIVE 2015, 2017 ...": smoothed(itslive(x, y, ITSLIVE[::2]), x, y, *rule)[:2], "ITS_LIVE 2016, 2019 ...": smoothed(itslive(x, y, ITSLIVE[1::2]), x, y, *rule)[:2]}
    else:
        rule = (1e3, 0.0, 1e3)
        *mean, years = year_by_year(x, y, packages, rule)
        others = {"MEaSUREs": measures(x, y, *rule)[:2], "ITS_LIVE": mean}
    s0, d, ratio, whole = near(np.hypot(u, v), on, res, SPEED), [], [], gt(carried(H, u, v, on, x, y), own, res)
    for n, (p, q) in others.items():
        r = s0 / np.maximum(near(np.hypot(p, q), on, res, SPEED), 1.0)
        d.append(np.where(on, carried(H, p * r - u, q * r - v, on, x, y), np.nan))
        b = box(d[-1], on, res)
        ratio.append(np.nanmedian(r[on]))
        print(f"  velocity from {n}: speed ratio {ratio[-1]:.3f}; the melt over 2 km changes by {np.sqrt(np.nanmean(b ** 2)):.2f} m/yr rms, {np.nanmedian(np.abs(b)):.2f} typical, the total by {gt(d[-1], on, res):+.2f} Gt/yr")
    if dates > 1:
        print("  speed against ITS_LIVE's of the same year: " + ", ".join(f"{k} {q:.3f}" for k, q in years.items()))
        of_total["velocity pattern"] = abs(gt(d[1], own, res))
        of_total["speed"] = float(np.sqrt(np.mean([(1 / q - 1) ** 2 for q in years.values()])) * abs(whole))
    elif all(1 / SAME < q < SAME for q in ratio):
        of_total["velocity pattern"] = float(np.sqrt(np.mean([gt(f, own, res) ** 2 for f in d])))
        of_total["speed"] = float(np.mean([abs(1 / q - 1) for q in ratio]) * abs(whole))
        with np.load(packages[0]) as z:
            yearly = "speed_sd" in z.files
        if yearly:
            years = year_by_year(x, y, packages, rule)[2]
            print("  speed against ITS_LIVE's of the same year: " + ", ".join(f"{k} {q:.3f}" for k, q in years.items()))
            of_total["speed"] = float(np.sqrt(np.mean([(1 / q - 1) ** 2 for q in years.values()])) * abs(whole))
    V = [near(box(f, on, res) ** 2, on, res, NEAR) for f in (d[0], d[1], d[0] - d[1])]
    three = np.sqrt(np.maximum((V[0] + V[1] - V[2]) / 2, FLOOR * (V[0] + V[1]) / 2))
    if dates > 1:
        return three
    a, b = (measures(x, y, q, 0.0, q)[:2] for q in (3e3, 8e3))
    unrest = np.nan_to_num(H * (np.gradient(a[0] - b[0], x, axis=1) + np.gradient(a[1] - b[1], y, axis=0)))
    law = LAW * np.sqrt(near(unrest ** 2, on, res, 10e3))
    if not all(1 / SAME < q < SAME for q in ratio):            # no speeds to compare with (ITS_LIVE next to Beardmore Glacier: four times too fast)
        print(f"  velocity, over 2 km: the maps do not show the same speeds, so the unrest of the stretching alone: typical {np.median(law[on]):.2f} m/yr")
        i, j = np.nonzero(own)                                 # for the total: this error over squares of 10 km that know nothing of each other
        of_total["velocity"] = float(np.sqrt(np.sum(np.bincount((i * res // 1e4 * 1e4 + j * res // 1e4).astype(int), law[i, j]) ** 2)) * res ** 2 * 918 / 1e12)
        return law
    print(f"  velocity, over 2 km, typical: from three maps {np.median(three[on]):.2f}, from the unrest of the stretching {np.median(law[on]):.2f} m/yr; the smaller one {np.median(np.minimum(three, law)[on]):.2f}")
    return np.minimum(three, law)


def through(dH, u, v, on, ground, res):
    """div(u dH) on floating ice through the faces of the cells; where ice comes off the ground its thickness is given and nothing changes."""
    def face(a, b, q):                                         # q: speed from the cells of slice a to those of slice b
        f = np.where(on[a] & on[b], 0.5 * (dH[a] + dH[b]), np.where(on[a], dH[a], np.where(on[b], dH[b], 0.0)))
        return q * np.where((ground[a] & (q > 0)) | (ground[b] & (q < 0)), 0.0, f)
    left, right, up, low = np.s_[:, :-1], np.s_[:, 1:], np.s_[:-1], np.s_[1:]
    fx, fy = face(left, right, 0.5 * (u[left] + u[right])), face(low, up, 0.5 * (v[low] + v[up]))      # rows run from north to south
    out = np.zeros(dH.shape)
    out[:, 1:-1] = fx[:, 1:] - fx[:, :-1]
    out[1:-1] += fy[:-1] - fy[1:]
    return np.where(on, out / res, np.nan)


def inflow(x, y, u, v, on, ground, sd, res, own, of_total):
    """Sd of the melt over the first square below grounded ice from the thickness there."""
    if not ground.any():
        return np.zeros(on.shape)
    d, (i, j) = ndimage.distance_transform_edt(~ground, return_indices=True)
    X, Y = np.meshgrid(x, y)
    off = np.maximum(d * res, res)
    across = np.maximum((np.nan_to_num(u) * (X - x[j]) + np.nan_to_num(v) * (Y - y[i])) / off, 0)
    e = across * np.nan_to_num(sd[i, j], nan=50.0) / SQUARE * np.clip((1.5 * SQUARE - off) / (0.5 * SQUARE), 0, 1)
    out = np.sqrt(near(e ** 2, on, res, SQUARE / 4))
    k = own & (d <= 1.5)                                       # the cells at the line; errors of the thickness hang together over 10 km
    part = np.unique(np.stack([np.floor(X[k] / 1e4), np.floor(Y[k] / 1e4)]), axis=1, return_inverse=True)[1].ravel()
    of_total["inflow"] = float(np.sqrt(np.sum(np.bincount(part, (across * np.nan_to_num(sd[i, j], nan=50.0))[k] * res) ** 2)) * 918 / 1e12) if k.any() else 0.0
    k = on & (off <= SQUARE)
    print(f"  inflow: thickness on the grounded side +-{np.nanmedian(sd[i, j][k]):.0f} m; over the first 2 km {np.sqrt(np.mean(out[k] ** 2)):.2f} m/yr rms, {np.median(out[k]):.2f} typical")
    return out


def firn(P, c, x, y, u, v, on, ground, own, of_total):
    """Sd of the melt over the squares from what the radar leaves open in the mean firn."""
    if P.shelf.name.startswith("ross"):
        fr.wide()
    sets, q, r = c.get("parts", {P.shelf.name: c}), [], None
    for n, s in sets.items():
        z, picks = np.load(s["package"]), get(n).root / "data/opr_picks.parquet"
        if picks.exists():
            d, r = fr.demand(z, picks)
            q.append(fr.squares(d, z["firn"].astype(float)))
    r = r or 9.42
    q = fr.clean(pd.concat(q).drop_duplicates(["ka", "kb", "year"]).reset_index(drop=True)) if q else []
    res, step = abs(x[1] - x[0]), max(4e3, np.sqrt(np.ptp(x) * np.ptp(y)) / 45)
    xs, ys = np.arange(x.min(), x.max() + step, step), np.arange(y.min(), y.max() + step, step)
    at = np.c_[np.tile(xs, ys.size), np.repeat(ys, xs.size)] / 1e3
    C = fr.covariance(at, at)
    if len(q):
        B = fr.covariance(at, q[["x", "y"]].to_numpy() / 1e3)
        C = C - B @ fr.precision(q) @ B.T
    w, V = np.linalg.eigh(0.5 * (C + C.T))
    k = w > 1e-5 * w.max()
    L, rng, S, T = V[:, k] * np.sqrt(w[k]), np.random.default_rng(0), np.zeros(on.shape), []
    for _ in range(DRAWS):
        dH = r * RectBivariateSpline(ys, xs, (L @ rng.standard_normal(k.sum())).reshape(ys.size, xs.size))(y[::-1], x)[::-1]
        b = through(dH, np.nan_to_num(u), np.nan_to_num(v), on, ground, res)
        S += np.nan_to_num(box(b, on, res)) ** 2 / DRAWS
        T.append(gt(b, own, res))
    print(f"  firn: {len(q)} squares of radar; over 2 km {np.sqrt(S[on].mean()):.2f} m/yr rms, {np.median(np.sqrt(S[on])):.2f} typical; the total +-{np.std(T):.2f} Gt/yr")
    of_total["firn"] = float(np.std(T))
    return np.sqrt(S)


def streaks(melt, m, speed, res):
    """Sd of the melt over the squares from the streaks: the speed times their slope, at most what the map itself varies by within about 10 km."""
    w = lambda f, s: ndimage.gaussian_filter(np.where(m, np.nan_to_num(f), 0), s / res) / np.maximum(ndimage.gaussian_filter(m * 1.0, s / res), 1e-6)      # noqa: E731
    pattern = np.sqrt(w((box(melt, m, res) - w(melt, 4e3)) ** 2, 5e3))
    out = np.where(m, np.minimum(SLOPE * np.nan_to_num(speed), pattern), np.nan)
    print(f"  streaks: over 2 km {np.sqrt(np.nanmean(out ** 2)):.2f} m/yr rms, {np.nanmedian(out):.2f} typical; the map's own pattern sets the limit on {np.mean((SLOPE * np.nan_to_num(speed) > pattern)[m]):.0%}")
    return out


def leaving(u, v, on, ground, own, res):
    """What the streaks do to the total (Gt/yr): only the ice that leaves through the front counts, in squares of 5 km that know nothing of each other (what flows into a gap and out of it again cancels)."""
    full, out = np.pad(on | ground, 1, constant_values=True), np.zeros(on.shape)
    for beyond, w in ((full[1:-1, 2:], u), (full[1:-1, :-2], -u), (full[:-2, 1:-1], v), (full[2:, 1:-1], -v)):      # east, west, north, south
        out += np.where(on & ~beyond, w, 0)
    i, j = np.nonzero(own & (out != 0))
    if not i.size:
        return 0.0
    part = np.unique(np.stack([i * res // 5e3, j * res // 5e3]), axis=1, return_inverse=True)[1].ravel()
    return float(STREAK * res * np.sqrt(np.sum(np.bincount(part, out[i, j]) ** 2)) * 918 / 1e12)


def of_time(P, c, x, y, own, res, of_total):
    """What a total also hangs on: a tenth of the snowfall, and the trend of the firn's air that the heights leave open (registry: ``firn_open``; without it IMAU-FDM against GEMB)."""
    from scipy.interpolate import NearestNDInterpolator, griddata

    from shelves.firn_changes import model
    q = next(iter(c.get("parts", {P.shelf.name: c}).values()))
    snow = [gt(z["a_dot"], z["domain"].astype(bool), res) / max(z["domain"].sum(), 1) for z in (np.load(p["package"]) for p in c.get("parts", {P.shelf.name: c}).values())]
    of_total["snowfall"] = 0.1 * abs(float(np.mean(snow)) * own.sum())
    i, j = np.nonzero(own)
    i, j, k = i[::25], j[::25], []
    for n in ("imau", "gemb"):
        px, py, t, v = model(n, x, y)
        s = (t >= q["t_start"]) & (t < min(q["t_end"], 2024.0))
        slope = np.linalg.lstsq(np.c_[np.ones(s.sum()), t[s] - t[s].mean()], v[s], rcond=None)[0][1]
        g = griddata(np.c_[px, py], slope, np.c_[x[j], y[i]], "linear")
        k.append(np.mean(np.where(np.isfinite(g), g, NearestNDInterpolator(np.c_[px, py], slope)(x[j], y[i]))))
    left = P.shelf.firn_open or abs(k[0] - k[1])
    of_total["firn's change"] = float(left * 9.42 * own.sum() * res ** 2 * 918 / 1e12)
    print(f"  over the years: air by IMAU-FDM {100 * k[0]:+.1f}, by GEMB {100 * k[1]:+.1f} cm a year, open {100 * left:.1f}; snowfall {10 * of_total['snowfall']:.1f} Gt/yr")


def wide_halves(P, c, tag, x, y, who):
    """Half the difference over the squares between the halves on wide cells, on the cells of the map; None where they are not solved."""
    out = np.full(who.shape, np.nan)
    for k, (n, q) in enumerate(c.get("parts", {P.shelf.name: c}).items()):
        r = 2 * q.get("res", 250)
        fs = [GM / "outputs" / f"{n}_full_sequential_{r}m_{tag}{q['recipe']}_floating_half{h}" / "result.npz" for h in "AB"]
        if not all(f.exists() for f in fs):
            return None
        A, B = (np.load(f) for f in fs)
        w = A["mask"].astype(bool) & B["mask"].astype(bool) & np.isfinite(A["melt"]) & np.isfinite(B["melt"])
        g = box(np.where(w, A["melt"] - B["melt"], 0) / 2, w, r)
        i, j = np.rint((A["y"][0] - y) / r).astype(int), np.rint((x - A["x"][0]) / r).astype(int)
        a, b = (i >= 0) & (i < w.shape[0]), (j >= 0) & (j < w.shape[1])
        here = np.full(who.shape, np.nan)
        here[np.ix_(a, b)] = g[np.ix_(i[a], j[b])]
        out = np.where(who == k, here, out)
    return out


def main() -> int:
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--form", default="layer", choices=("layer", "floating"))
    a = ap.parse_args()
    t0, (P, f, c) = time.time(), paths(a)
    x, y, H, u, v, on, ground, thick, dates, who = together(P, c)
    res = abs(x[1] - x[0])
    print(f"{P.shelf.title}: {on.sum() * res ** 2 / 1e6:,.0f} km2, {'one velocity map' if dates == 1 else f'{dates} velocity maps'}")
    H = np.where(on & np.isfinite(H), H, np.nan)
    own, of_total = on & np.isin(outline_of(x, y, on), P.shelf.features) if P.shelf.features else on, {}
    sd = dict(velocity=velocity(x, y, H, u, v, on, dates, own, of_total, [q["package"] for q in c.get("parts", {P.shelf.name: c}).values()]))
    sd["firn"] = firn(P, c, x, y, u, v, on, ground, own, of_total)
    sd["inflow"] = inflow(x, y, u, v, on, ground, thick, res, own, of_total)
    of_total["streaks"] = leaving(np.nan_to_num(u), np.nan_to_num(v), on, ground, own, res)
    of_time(P, c, x, y, own, res, of_total)
    # on the cells of the joined map
    name = lambda h="": f.with_name(f"{f.stem}_{a.form}{h}.npz")      # noqa: E731
    z = np.load(name())
    X, Y, m = z["x"], z["y"], z["mask"].astype(bool)
    i, j = np.rint((y[0] - Y) / res).astype(int), np.rint((X - x[0]) / res).astype(int)
    ok = np.ix_((i >= 0) & (i < y.size), (j >= 0) & (j < x.size))
    here = lambda g: (lambda o: (o.__setitem__(ok, g[np.ix_(i[(i >= 0) & (i < y.size)], j[(j >= 0) & (j < x.size)])]), o)[1])(np.full(m.shape, np.nan))      # noqa: E731
    sd = {n: np.where(m, here(g), np.nan) for n, g in sd.items()}
    sd["streaks"] = streaks(z["melt"], m, here(np.hypot(u, v)), res)
    if name("_A").exists() and name("_B").exists():
        A, B = (np.load(name(h))["melt"] for h in ("_A", "_B"))
        w = m & np.isfinite(A) & np.isfinite(B)
        half = box((A - B) / 2, w, res)
    else:
        half = wide_halves(P, c, a.tag, X, Y, np.nan_to_num(here(who.astype(float)), nan=-1).astype(int))
    if half is not None:
        w = m & np.isfinite(half)
        sd["noise"] = np.where(m, np.sqrt(near(np.nan_to_num(half) ** 2, w, res, NEAR)), np.nan)
    here_own = m & np.isin(outline_of(X, Y, m), P.shelf.features) if P.shelf.features else m
    if half is not None:
        of_total["noise"] = abs(gt(np.nan_to_num(half), here_own, res))
    total = np.sqrt(sum(np.nan_to_num(g) ** 2 for g in sd.values()))
    mean = box(z["melt"], m, res)
    settled = np.where(np.abs(mean) > 2 * total, np.sign(mean), 0) * m
    own = here_own
    km2 = res ** 2 / 1e6
    out = {n: dict(rms=float(np.sqrt(np.nanmean(g[own] ** 2))), typical=float(np.nanmedian(g[own]))) for n, g in {**sd, "total": total}.items()}
    out |= dict(melt=-gt(z["melt"], own, res), total_error=dict(of_total, all=float(np.sqrt(sum(v ** 2 for v in of_total.values())))), km2=float(own.sum() * km2), melting=float((settled[own] < 0).mean()), freezing=float((settled[own] > 0).mean()), open=float((settled[own] == 0).mean()))
    ice = own & (z["melt"] > 1)
    out["freezing_cells"] = dict(km2=float(ice.sum() * km2), gt=gt(z["melt"], ice, res), settled_km2=float((ice & (settled > 0)).sum() * km2), settled_gt=gt(z["melt"], ice & (settled > 0), res))
    np.savez_compressed(name("_error"), x=X, y=Y, mask=m, total=total.astype(np.float32), mean=mean.astype(np.float32), settled=settled.astype(np.int8), **{n: g.astype(np.float32) for n, g in sd.items()})
    name("_error").with_suffix(".json").write_text(json.dumps(out, indent=1))
    print("  over squares of 2 km (m/yr, rms | typical): " + ", ".join(f"{n} {q['rms']:.2f} | {q['typical']:.2f}" for n, q in out.items() if isinstance(q, dict) and "rms" in q))
    print(f"  total of the shelf's own ice {out['melt']:+.2f} +- {out['total_error']['all']:.2f} Gt/yr of melt: " + ", ".join(f"{n} {v:.2f}" for n, v in of_total.items()))
    print(f"  settled: melting on {out['melting']:.0%}, freezing on {out['freezing']:.1%}, open on {out['open']:.0%} of the shelf; cells that freeze by more than 1 m/yr {out['freezing_cells']['km2']:.0f} km2 with {out['freezing_cells']['gt']:.2f} Gt/yr, "
          f"of these settled {out['freezing_cells']['settled_km2']:.0f} km2, {out['freezing_cells']['settled_gt']:.2f} Gt/yr\nwrote {name('_error')} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
