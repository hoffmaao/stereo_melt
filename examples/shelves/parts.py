"""Big shelves in parts: a strip stack holds every cell of its box for every strip and pass, which for Getz would be ten times Dotson and Crosson's (24 Dec 2026).

A part is a shelf of its own (registry; folder ``shelves/<shelf>/parts/<part>``) between two cuts across the shelf's long axis, with equal areas between the cuts and 8 km of the neighbours beyond them.
The strips are read once, for the whole shelf; everything after its raw stack runs part by part (``scripts/shelf_chain.sh <part>``), and the melt maps are joined at the end::

    $PY -m shelves.parts outlines --shelf getz --parts 4         # data/shapefiles/shelf_parts/getz_p1.shp ..., getz.json
    $PY -m shelves.parts stack --shelf getz_p1 --tag d16         # the part's grid cut from getz's raw stack; radar, pressure and folders of the shelf
    $PY -m shelves.parts join --shelf getz --tag d16_imau [--split A]          # processed/getz_melt_d16_imau_layer.npz, as shelves.melt_tiles join writes it
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import json
import sys
import time

import numpy as np

from shelves import config
from shelves.registry import PARTS_DIR, get

MARGIN = 8e3                                                   # m beyond a cut
LEAST = 400                                                    # cells (25 km2) of the part that a strip must cover


def outlines(name: str, n: int) -> None:
    import geopandas as gpd
    import shapely
    from shapely.geometry import Polygon
    from shapely.validation import make_valid
    shelf = make_valid(get(name).outline())
    x0, y0, x1, y1 = shelf.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, 1e3), np.arange(y0, y1, 1e3))
    p = np.c_[X.ravel(), Y.ravel()]
    p = p[shapely.contains_xy(shelf, p[:, 0], p[:, 1])]
    c = p.mean(0)
    axis = np.linalg.svd(p - c, full_matrices=False)[2][0]
    axis = axis * np.sign(axis[np.abs(axis).argmax()])
    q = (p - c) @ axis
    cuts = [float(v) for v in np.quantile(q, np.linspace(0, 1, n + 1))[1:-1]]
    side, far = np.array([-axis[1], axis[0]]), 2e6
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    for k, (a, b) in enumerate(zip([-far, *cuts], [*cuts, far]), start=1):
        slab = Polygon([c + (a - MARGIN) * axis - far * side, c + (b + MARGIN) * axis - far * side, c + (b + MARGIN) * axis + far * side, c + (a - MARGIN) * axis + far * side])
        g = make_valid(shelf.intersection(slab))
        gpd.GeoDataFrame({"NAME": [f"{name}_p{k}"]}, geometry=[g], crs="EPSG:3031").to_file(PARTS_DIR / f"{name}_p{k}.shp")
        w = g.buffer(get(name).buffer_km * 1e3).bounds
        own = ((q >= a) & (q < b)).sum()
        print(f"{name}_p{k}: {own} km2 of its own, {g.area / 1e6:.0f} with the overlap, box {(w[2] - w[0]) / 1e3:.0f} x {(w[3] - w[1]) / 1e3:.0f} km = {(w[2] - w[0]) * (w[3] - w[1]) / 250 ** 2 / 1e6:.2f} M cells")
    (PARTS_DIR / f"{name}.json").write_text(json.dumps(dict(centre=c.tolist(), axis=axis.tolist(), cuts=cuts, margin=MARGIN), indent=1))


def stack(P, tag: str, res: int) -> None:
    """The part's grid and strips, cut from the raw stack of the whole shelf; the shelf's other ice and what lies farther than the buffer are left out."""
    import shapely
    import xarray as xr
    from stereo_melt.stack import save_stack
    whole, t0 = config.paths(P.shelf.parent), time.time()
    aoi, own, all_ = P.shelf.aoi(), P.shelf.outline(), get(P.shelf.parent).outline()
    with xr.open_dataset(whole.stack(tag, res)) as ds:
        d = ds[next(iter(ds.data_vars))]
        x, y = d.x.values.astype(float), d.y.values.astype(float)
        w = aoi.bounds
        i, j = np.flatnonzero((y >= w[1]) & (y <= w[3])), np.flatnonzero((x >= w[0]) & (x <= w[2]))
        i, j = slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)
        X, Y = np.meshgrid(x[j], y[i])
        on = shapely.contains_xy(aoi, X, Y) & ~(shapely.contains_xy(all_.buffer(-res), X, Y) & ~shapely.contains_xy(own, X, Y))
        keep, out = [], []
        for k in range(d.sizes["time"]):
            z = np.where(on, d[k, i, j].values, np.nan).astype(np.float32)
            if np.isfinite(z).sum() >= LEAST:
                keep.append(k)
                out.append(z)
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{d.sizes['time']} strips read, {len(keep)} reach the part ({time.time() - t0:.0f} s)", flush=True)
        q = d.isel(time=keep, y=i, x=j)
        cut = xr.DataArray(np.stack(out), dims=("time", "y", "x"), coords={c: (v.dims, v.values) for c, v in q.coords.items() if v.dims}, attrs=dict(d.attrs, grid_from=whole.stack(tag, res).name), name=d.name)
    for link in ("ASP_nocorr", "climate", "opr_picks.parquet", "radar_clock.csv", "rema_mosaic"):
        f = P.data / link
        if f.is_dir() and not f.is_symlink() and not any(f.iterdir()):
            f.rmdir()                                          # config.paths makes the folders of a shelf
        if not f.exists() and (whole.data / link).exists():
            f.symlink_to(whole.data / link)
    save_stack(cut.rio.write_crs("EPSG:3031"), P.stack(tag, res), complevel=1)
    print(f"wrote {P.stack(tag, res)}: {len(keep)} of {d.sizes['time']} strips, {cut.sizes['y']} x {cut.sizes['x']} cells ({time.time() - t0:.0f} s)", flush=True)


def join(P, tag: str, form: str, split: str, res: int) -> int:
    """The parts' maps on the grid of the whole shelf: at a cut the weight falls to zero over the two margins that the neighbours share."""
    g, half = json.loads((PARTS_DIR / f"{P.shelf.name}.json").read_text()), "" if split == "full" else f"_{split}"
    names = [f.stem for f in sorted(PARTS_DIR.glob(f"{P.shelf.name}_p*.shp"))]
    maps = {n: f for n in names if (f := get(n).root / "processed" / f"{n}_melt_{tag}_{form}{half}.npz").exists()}
    if not maps:
        raise SystemExit("no part is done")
    zs = {n: dict(np.load(f)) for n, f in maps.items()}
    x0, x1, y0, y1 = (f(z[k][i] for z in zs.values()) for f, k, i in ((min, "x", 0), (max, "x", -1), (min, "y", -1), (max, "y", 0)))
    x, y = np.arange(x0, x1 + 1, res), np.arange(y1, y0 - 1, -res)
    s, s2, w, inner = (np.zeros((y.size, x.size)) for _ in range(4))
    edge = [-np.inf, *g["cuts"], np.inf]
    for n, z in zs.items():
        k, m = int(n.rsplit("_p", 1)[1]), g["margin"]
        i, j = int(round((y1 - z["y"][0]) / res)), int(round((z["x"][0] - x0) / res))
        X, Y = np.meshgrid(z["x"], z["y"])
        q = (X - g["centre"][0]) * g["axis"][0] + (Y - g["centre"][1]) * g["axis"][1]
        ok = z["mask"].astype(bool) & np.isfinite(z["melt"])
        e = (np.clip((np.minimum(q - edge[k - 1], edge[k] - q) + m) / (2 * m), 0, 1) + 1e-6) * ok
        b = np.where(ok, z["melt"], 0)
        for a, v in ((s, e * b), (s2, e * b * b), (w, e), (inner, e * np.nan_to_num(z["spread"]))):
            a[i:i + ok.shape[0], j:j + ok.shape[1]] += v
    ok = w > 1e-4
    melt = np.where(ok, s / np.maximum(w, 1e-9), np.nan)
    apart = np.sqrt(np.maximum(s2 / np.maximum(w, 1e-9) - np.nan_to_num(melt) ** 2, 0))
    both = ok & (apart > 0)
    spread = np.where(both, np.maximum(apart, inner / np.maximum(w, 1e-9)), inner / np.maximum(w, 1e-9))
    out = P.processed / f"{P.shelf.name}_melt_{tag}_{form}{half}.npz"
    np.savez_compressed(out, x=x, y=y, mask=ok, melt=melt, spread=spread)
    c = {n: json.loads((get(n).root / "processed" / f"{n}_melt_{tag}.json").read_text()) for n in maps}
    (P.processed / f"{P.shelf.name}_melt_{tag}.json").write_text(json.dumps(dict(parts=c), indent=1))
    gone = [n for n in names if n not in maps]
    print(f"{P.shelf.title} {form} {split}: {len(maps)} of {len(names)} parts, missing {gone}; {ok.sum() * res ** 2 / 1e6:.0f} km2; parts differ by {np.sqrt(np.mean(apart[both] ** 2)) if both.any() else 0:.3f} m/yr rms where they overlap; "
          f"net {np.nansum(melt) * res ** 2 * 918 / 1e12:+.3f} Gt/yr, rms {np.sqrt(np.nanmean(melt ** 2)):.2f} m/yr\nwrote {out}")
    return len(gone)


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("stage", choices=("outlines", "stack", "join"))
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--tag", default="d16")
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--form", default="layer", choices=("layer", "floating"))
    ap.add_argument("--split", default="full", choices=("full", "A", "B"))
    a = ap.parse_args()
    if a.stage == "outlines":
        outlines(a.shelf, a.parts)
    elif a.stage == "stack":
        stack(config.paths(a.shelf, a.root), a.tag, a.res)
    else:
        join(config.paths(a.shelf, a.root), a.tag, a.form, a.split, a.res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
