"""Take the stripes out of the strips of the stack.

    python -m takahe_lakes.destripe

After the alignment and the tilt fit, a strip still carries two patterns that
no plane describes: fine ripple, and bands kilometres wide. Each varies along
one direction only, near enough at right angles to the other. So a strip's
height above the rest of the stack is fitted as

    d(x, y) = f(u) + g(v)

with u and v the distances along two directions found from the strip itself,
and f and g free profiles, on ice clear of every active lake. A lake is a
patch, not a stripe: the profiles under it come from the ice on either side.

The surface each strip is held against is the median of the OTHER strips,
less their own stripes, so the fit goes round a few times. holes() measures
what the correction leaves: the lake's outline is moved to ordinary ice, that
ice is hidden from the fit too, and the height the corrected strip then shows
there, which should be zero, is the error.

Writes processed/lake11_stack_25m_destriped.nc, stripes.csv and holes.csv.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

from stereo_melt.stack import load_stack, save_stack
from takahe_lakes import config
from takahe_lakes.common import lake_masks, nearest

BLOCK = 4               # 25 m cells averaged for the fit: 100 m
BIN_M = 150.0           # of a profile
MIN_BIN = 12            # cells a bin needs
MIN_OTHERS = 2          # other strips a cell needs
ROUNDS = 6
TREND_KM = 5.0          # smoothing of the thinning taken out first


def across(x, y, deg):
    """Distance (m) along the direction deg, anticlockwise from grid east."""
    a = np.radians(deg)
    return (x - config.CENTRE[0]) * np.cos(a) + (y - config.CENTRE[1]) * np.sin(a)


def profile(u, d):
    """Bin centres and medians of d along u, bins without enough cells
    left out."""
    b = np.floor(u / BIN_M).astype(int)
    order = np.argsort(b, kind="stable")
    b, d = b[order], d[order]
    at, start, n = np.unique(b, return_index=True, return_counts=True)
    ok = n >= MIN_BIN
    med = np.array([np.median(d[i:i + m]) for i, m in zip(start[ok], n[ok])])
    return (at[ok] + 0.5) * BIN_M, med


def explained(u, d):
    """Share of the variance of d that a profile along u explains."""
    b = np.floor(u / BIN_M).astype(int)
    b -= b.min()
    n = np.bincount(b)
    s = np.bincount(b, d)
    m = n > 0
    return ((s[m] ** 2 / n[m]).sum() / n.sum() - d.mean() ** 2) / d.var()


def direction(x, y, d, among):
    score = [explained(across(x, y, a), d) for a in among]
    return float(among[int(np.argmax(score))])


def directions(x, y, d):
    """The two directions (deg) along which d varies most as profiles."""
    lim = 3 * 1.4826 * np.median(np.abs(d - np.median(d)))
    d = np.clip(d - np.median(d), -lim, lim)
    first = direction(x, y, d, np.arange(0, 180, 2.0))
    first = direction(x, y, d, first + np.arange(-2, 2.1, 0.25))
    u = across(x, y, first)
    rest = d - np.interp(u, *profile(u, d))
    second = direction(x, y, rest, first + 90 + np.arange(-30, 31, 2.0))
    second = direction(x, y, rest, second + np.arange(-2, 2.1, 0.25))
    return first, second


def fit(x, y, d, ways=None):
    """The two profiles of a strip: [(deg, at, height), ...]."""
    ways = ways or directions(x, y, d)
    u = [across(x, y, w) for w in ways]
    part = [np.zeros(len(d)), np.zeros(len(d))]
    prof = [None, None]
    for _ in range(6):
        for k in (0, 1):
            prof[k] = profile(u[k], d - part[1 - k])
            part[k] = np.interp(u[k], *prof[k])
    return [(w, *p) for w, p in zip(ways, prof)]


def stripes(prof, x, y):
    """The fitted pattern at x, y (m)."""
    return sum(np.interp(across(x, y, w), at, h) for w, at, h in prof)


def coarse(z):
    t, ny, nx = z.shape
    z = z.reshape(t, ny // BLOCK, BLOCK, nx // BLOCK, BLOCK)
    n = np.isfinite(z).sum(axis=(2, 4))
    m = np.nansum(z, axis=(2, 4)) / np.maximum(n, 1)
    return np.where(n >= BLOCK * BLOCK / 2, m, np.nan)


def smooth_trend(dhdt, ok, cell):
    """The thinning (m a day) over TREND_KM, from cells clear of lakes."""
    w = (ok & np.isfinite(dhdt)).astype(float)
    s = TREND_KM * 1e3 / cell
    top = ndimage.gaussian_filter(np.where(w > 0, dhdt, 0) * w, s)
    return top / np.maximum(ndimage.gaussian_filter(w, s), 1e-6)


def above_others(k):
    """Strip k over the median of the others less their stripes."""
    over = np.isfinite(W[k])
    rest = np.delete(np.arange(len(W)), k)
    d = np.full(over.shape, np.nan)
    q = (W[rest] - ART[rest])[:, over]
    enough = np.isfinite(q).sum(axis=0) >= MIN_OTHERS
    v = np.full(q.shape[1], np.nan)
    v[enough] = np.nanmedian(q[:, enough], axis=0)
    d[over] = W[k][over] - v
    return d


def one_round(job):
    k, ways = job
    d = above_others(k)
    use = np.isfinite(d) & CLEAR
    if use.sum() < 5000:
        return k, None
    return k, fit(X[use], Y[use], d[use], ways)


def moved(mask, dj, di):
    out = np.zeros_like(mask)
    ny, nx = mask.shape
    j, i = np.nonzero(mask)
    ok = (j + dj >= 0) & (j + dj < ny) & (i + di >= 0) & (i + di < nx)
    out[(j + dj)[ok], (i + di)[ok]] = True
    return out


def holes(k):
    """The error of the correction for strip k: rows (before, after), the
    height over a moved outline less the ring around it."""
    d = above_others(k)
    far = ndimage.distance_transform_edt(~LAKE) * CELL
    ring = (far >= 2000) & (far <= 5000)
    hidden = far <= config.LAKE_BUFFER_M
    use = np.isfinite(d) & CLEAR
    rows = []
    step = int(2500 / CELL)
    for dj in range(-8 * step, 8 * step + 1, step):
        for di in range(-8 * step, 8 * step + 1, step):
            a, b, h = (moved(m, dj, di) for m in (LAKE, ring, hidden))
            if a.sum() < LAKE.sum() or (use & a).sum() < 0.8 * a.sum() \
                    or (use & b).sum() < 0.4 * ring.sum():
                continue
            see = use & ~h
            fixed = d - stripes(fit(X[see], Y[see], d[see], WAYS[k]), X, Y)
            rows.append([np.median(q[use & a]) - np.median(q[use & b])
                         for q in (d, fixed)])
    return k, rows


def solve():
    """Every strip's profiles; leaves the working grids in the module."""
    global W, ART, X, Y, CLEAR, LAKE, CELL, WAYS
    st = load_stack(config.PROCESSED / "lake11_stack_25m.nc")
    ids = st.dem_id.values.astype(str)
    x = st.x.values.reshape(-1, BLOCK).mean(axis=1)
    y = st.y.values.reshape(-1, BLOCK).mean(axis=1)
    X, Y = np.meshgrid(x, y)
    CELL = abs(x[1] - x[0])
    mx, my, lake, near = lake_masks()
    LAKE, CLEAR = nearest(lake, mx, my, X, Y), ~nearest(near, mx, my, X, Y)
    with xr.open_dataset(config.PROCESSED / "tilt.nc") as p:
        rate = p.dhdt.interp(x=x, y=y, method="nearest",
                             kwargs={"fill_value": "extrapolate"}).values
        seen = p.obs_support.astype(float).interp(
            x=x, y=y, method="nearest",
            kwargs={"fill_value": "extrapolate"}).values > 0.5
    days = (st.time.values - st.time.values[0]) / np.timedelta64(1, "D")
    days = days - days.mean()
    W = coarse(st.values) - smooth_trend(rate, seen & CLEAR, CELL)[None] \
        * days[:, None, None]
    W = W.astype("float32")
    ART = np.zeros_like(W)
    n = len(ids)
    ways, prof = [None] * n, [None] * n
    pool_of = min(28, os.cpu_count() // 3)
    for r in range(ROUNDS):
        # the directions settle once the other strips are roughly clean
        ask = [(k, ways[k] if r > 2 else None) for k in range(n)]
        with ProcessPoolExecutor(pool_of) as pool:       # forks see W, ART
            got = dict(pool.map(one_round, ask))
        new = np.zeros_like(ART)
        for k in range(n):
            if got[k]:
                prof[k], ways[k] = got[k], tuple(p[0] for p in got[k])
                new[k] = stripes(got[k], X, Y)
        print("round %d: stripes changed by %.3f m rms" % (
            r + 1, np.sqrt(np.mean((new - ART)[np.isfinite(W)] ** 2))), flush=True)
        ART = new
    WAYS = ways
    return st, ids, prof


def main():
    st, ids, prof = solve()
    n, ways = len(ids), WAYS
    rows = []
    for k in range(n):
        if not prof[k]:
            rows.append((ids[k], np.nan, np.nan, np.nan, np.nan))
            continue
        d = above_others(k)
        use = np.isfinite(d) & CLEAR
        s = [1.4826 * np.median(np.abs(q - np.median(q)))
             for q in (d[use], (d - ART[k])[use])]
        rows.append((ids[k], *ways[k], *s))
    table = pd.DataFrame(rows, columns=["dem_id", "deg_1", "deg_2",
                                        "scatter_before_m", "scatter_after_m"])
    table.to_csv(config.PROCESSED / "stripes.csv", index=False)
    over = [k for k in range(n) if prof[k]
            and np.isfinite(W[k][LAKE]).mean() >= 0.3]
    with ProcessPoolExecutor(len(over)) as pool:
        tested = [(ids[k], *r) for k, rs in pool.map(holes, over) for r in rs]
    tested = pd.DataFrame(tested, columns=["dem_id", "before_m", "after_m"])
    tested.to_csv(config.PROCESSED / "holes.csv", index=False)
    print(table[table.dem_id.isin(ids[over])].round(2).to_string(index=False))
    print(tested.groupby("dem_id").agg(
        n=("after_m", "size"),
        before=("before_m", lambda v: np.sqrt((v ** 2).mean())),
        after=("after_m", lambda v: np.sqrt((v ** 2).mean()))).round(2))
    fx, fy = np.meshgrid(st.x.values, st.y.values)
    out = st.copy(data=np.stack([
        q - (stripes(p, fx, fy).astype("float32") if p else 0)
        for q, p in zip(st.values, prof)]))
    # a strip that no other overlaps enough could not be fitted
    out = out.isel(time=[k for k in range(n) if prof[k]])
    save_stack(out, config.PROCESSED / "lake11_stack_25m_destriped.nc")
    print("DESTRIPE_DONE", dict(out.sizes))


if __name__ == "__main__":
    main()
