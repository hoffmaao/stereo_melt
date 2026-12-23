"""The lake's height through time, from the stack and from ICESat-2.

    python -m takahe_lakes.lake_series

A strip's lake height is its height above a common surface, over the lake
less over a ring of ice around it, so that what the tilt fit leaves in a
strip's level, and the thinning of the whole area, drop out. The common
surface is made from the strips themselves: one height per cell and one
number per strip and region, solved together from the cells they share, so a
strip that covers half the lake is compared over that half only. ICESat-2 is
taken against the same surface, so it is an independent check.

The strips are read after destripe.py. One that is still uneven over the
ring is left out by uneven(): neither the lake nor ICESat-2 has a say. A
strip's error is what destripe.holes() found over ordinary ice.

Writes processed/lake11_series.csv and processed/lake11_maps.npz.
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from stereo_melt.stack import load_stack
from takahe_lakes import config
from takahe_lakes.common import atl06, lake_masks, nearest, strip_date

BLOCK = 4                  # 25 m cells averaged to 100 m
RING_M = (2000.0, 5000.0)  # from the lake's outline, clear of every lake
MIN_SHARE = 0.3            # of the lake, and of the ring, that a strip covers


PATCH = 15                 # 100 m cells: 1.5 km patches of the ring
MAX_UNEVEN_M = 0.5         # rms of the patches' heights


def uneven(d, ring):
    """How far from flat (m, rms) a strip's height change d is over the
    ring, in patch medians: noise averages out, bands do not."""
    d = np.where(ring, d, np.nan)
    ny, nx = (n // PATCH * PATCH for n in d.shape)
    q = d[:ny, :nx].reshape(ny // PATCH, PATCH, nx // PATCH, PATCH)
    q = q.transpose(0, 2, 1, 3).reshape(-1, PATCH * PATCH)
    q = q[np.isfinite(q).sum(axis=1) >= PATCH * PATCH / 4]
    return float(np.std(np.nanmedian(q, axis=1))) if len(q) > 3 else np.nan


def coarse(z):
    """Block means of the stack where at least half a block has data."""
    t, ny, nx = z.shape
    z = z.reshape(t, ny // BLOCK, BLOCK, nx // BLOCK, BLOCK)
    n = np.isfinite(z).sum(axis=(2, 4))
    m = np.nansum(z, axis=(2, 4)) / np.maximum(n, 1)
    return np.where(n >= BLOCK * BLOCK / 2, m, np.nan)


def regions(x, y):
    """The lake and its ring on the grid x, y."""
    mx, my, lake, near = lake_masks()
    X, Y = np.meshgrid(x, y)
    lake = nearest(lake, mx, my, X, Y)
    far = ndimage.distance_transform_edt(~lake) * abs(x[1] - x[0])
    ring = (far >= RING_M[0]) & (far <= RING_M[1]) & ~nearest(near, mx, my, X, Y)
    return lake, ring


def levels(z, rounds=200):
    """One level per strip and one height per cell from z (strip, cell):
    alternating robust means; the levels average zero."""
    a = np.zeros(len(z))
    for _ in range(rounds):
        s = np.nanmedian(z - a[:, None], axis=0)
        new = np.nanmedian(z - s, axis=1)
        new -= np.nanmean(new)
        done = np.nanmax(np.abs(new - a)) < 1e-4
        a = new
        if done:
            break
    return a, s


def main():
    st = load_stack(config.PROCESSED / "lake11_stack_25m_destriped.nc")
    x = st.x.values.reshape(-1, BLOCK).mean(axis=1)
    y = st.y.values.reshape(-1, BLOCK).mean(axis=1)
    ids = st.dem_id.values.astype(str)
    z = coarse(st.values)
    lake, ring = regions(x, y)
    share = np.array([[np.isfinite(q[m]).mean() for m in (lake, ring)] for q in z])
    use = (share >= MIN_SHARE).all(axis=1)
    z, ids, share = z[use], ids[use], share[use]
    _, flat = levels(z[:, ring])
    ground = np.full(ring.shape, np.nan)
    ground[ring] = flat
    rough = np.array([uneven(q - ground, ring) for q in z])
    for i, r in zip(ids, rough):
        print("%s  uneven %.2f m%s" % (i[:27], r, "" if r <= MAX_UNEVEN_M
                                       else "  left out"))
    keep = rough <= MAX_UNEVEN_M
    z, ids, share, rough = z[keep], ids[keep], share[keep], rough[keep]
    on, base = levels(z[:, lake])
    off, base_ring = levels(z[:, ring])
    holes = pd.read_csv(config.PROCESSED / "holes.csv")
    error = (holes.after_m ** 2).groupby(holes.dem_id).mean() ** 0.5
    rows = [{"date": strip_date(i), "source": "strip", "dem_id": i,
             "height_m": a - b, "error_m": error.get(i, np.nan), "lake_share": s[0], "ring_share": s[1],
             "scatter_m": 1.4826 * np.nanmedian(np.abs(q[ring] - base_ring - b))}
            for i, a, b, s, q in zip(ids, on, off, share, z)]

    surface = np.full(lake.shape, np.nan)
    surface[lake], surface[ring] = base, base_ring
    p = atl06()
    i = np.rint((p.x - x[0]) / (x[1] - x[0])).astype(int)
    j = np.rint((p.y - y[0]) / (y[1] - y[0])).astype(int)
    ok = (i >= 0) & (i < len(x)) & (j >= 0) & (j < len(y))
    p, i, j = p[ok], i[ok].to_numpy(), j[ok].to_numpy()
    p = p.assign(d=p.h.to_numpy() - surface[j, i], lake=lake[j, i], ring=ring[j, i],
                 cell=j * len(x) + i,
                 when=p.time.dt.to_period("Q").dt.start_time + pd.Timedelta(45, "D"))
    p = p[np.isfinite(p.d)]
    for when, q in p.groupby("when"):
        a, b = q[q.lake], q[q.ring]
        if a.cell.nunique() < 30 or b.cell.nunique() < 100:
            continue
        rows.append({"date": when, "source": "ICESat-2", "dem_id": "",
                     "height_m": a.groupby("cell").d.median().median()
                     - b.groupby("cell").d.median().median(),
                     "lake_share": a.cell.nunique() / lake.sum(),
                     "ring_share": b.cell.nunique() / ring.sum(),
                     "scatter_m": 1.4826 * (b.d - b.d.median()).abs().median()})
    out = pd.DataFrame(rows).sort_values(["date", "source"])
    out.to_csv(config.PROCESSED / "lake11_series.csv", index=False)
    np.savez_compressed(config.PROCESSED / "lake11_maps.npz", x=x, y=y,
                        lake=lake, ring=ring, ids=ids, z=(z - off[:, None, None]).astype("f4"))
    print(out.drop(columns="dem_id").round(2).to_string(index=False))
    print("SERIES_DONE")


if __name__ == "__main__":
    main()
