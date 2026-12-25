"""A shelf's melt map (``melt_tiles join``) in numbers: totals, half-split noise, published maps on the same cells, heights that no solve saw.

    $PY -m shelves.melt_report --shelf beardmore_shelf --tag rec_is2 [--form layer] [--against MAP.npz]      # -> processed/<shelf>_melt_<tag>_<form>_report.json

Everything is printed with melt positive (m of ice a year, Gt/yr). A shelf's box holds pieces of its neighbours: after the first line only the cells of the shelf itself count
(``outline_of``). ``--against``: an earlier map of the same shelf on any cells. Unseen heights (CryoSat-2 and ATM where they are held
out) count once, from the tile in whose middle they lie; with maps of both forms the squared misfits (capped at 3 m) are compared pass by pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from shelves import config
from shelves.melt_tiles import FORMS, GM, cells, paths
from shelves.registry import OUTLINES_SHP, PARTS_DIR

D = Path("/wd2/projects/stereo_melt/data")
PUBLISHED = {"Adusumilli 2020": (D / "Adusumilli2020/Adusumilli_2020_iceshelf_melt_rates_2010-2018_v0.20230504.nc", 1000 / 917),
             "Paolo 2023": (D / "Paolo2024/Paolo_2023_iceshelf_melt_rates_1992-2017_v1.0.20240220.nc", 1000 / 917),
             "Davison 2023": (D / "Davison2023/data/basal_melt/basal_melt_map_racmo_firn_air_corrected.tif", 1.0)}
CAP = 3.0


def folder(name: str, a, label: str, res: int) -> Path:
    return GM / "outputs" / f"{name}_full_sequential_{res}m_{a.tag}_{label}"


def published(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """The published maps at the cells (nearest cell of theirs; melt positive, m of ice a year)."""
    out = {}
    for name, (f, scale) in PUBLISHED.items():
        if f.suffix == ".nc":
            import xarray as xr
            with xr.open_dataset(f) as d:
                i, j = (d.get_index(k).get_indexer(q, method="nearest") for k, q in (("y", y), ("x", x)))
                v = d.meltRate.transpose("y", "x")[i.min():i.max() + 1, j.min():j.max() + 1].values.astype(float)[np.ix_(i - i.min(), j - j.min())]      # one window, then the cells: a hundred times faster than sel
        else:
            import rasterio
            with rasterio.open(f) as r:
                c, w = (np.floor((x - r.transform.c) / r.transform.a).astype(int), np.floor((y - r.transform.f) / r.transform.e).astype(int))
                a = r.read(1, window=((w.min(), w.max() + 1), (c.min(), c.max() + 1)), boundless=True, fill_value=np.nan).astype(float)
                v = a[np.ix_(w - w.min(), c - c.min())]
                v = np.where(v == r.nodata, np.nan, v) if r.nodata is not None else v
        out[name] = np.where(np.abs(v) < 1e4, v, np.nan) * scale
    return out


def outline_of(x: np.ndarray, y: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Name of the MEaSUREs shelf outline nearest to every cell of ``on`` ('' elsewhere): each cell belongs to one shelf, also where a front has moved beyond its outline."""
    import geopandas as gpd
    import shapely
    g = gpd.read_file(OUTLINES_SHP).to_crs(3031)
    i, j = np.nonzero(on)
    out = np.full(on.shape, "", dtype=object)
    out[i, j] = g.NAME.to_numpy()[shapely.STRtree(g.geometry.values).nearest(shapely.points(x[j], y[i]))]
    return out


def squares(v: np.ndarray, ok: np.ndarray, n: int) -> np.ndarray:
    """Means over squares of n x n cells that are mostly inside ``ok``; nan elsewhere."""
    h, b = v.shape[0] // n * n, v.shape[1] // n * n
    part = lambda f: f[:h, :b].reshape(h // n, n, b // n, n).sum((1, 3))      # noqa: E731
    k = part(ok.astype(float))
    return np.where(k > 0.6 * n * n, part(np.where(ok, v, 0.0)) / np.maximum(k, 1), np.nan)


def compare(ours, theirs, res: int) -> dict:
    ok = np.isfinite(ours) & np.isfinite(theirs)
    out = dict(km2=float(ok.sum() * res ** 2 / 1e6), ours=gt(ours, ok, res), theirs=gt(theirs, ok, res), rms=float(np.sqrt(np.mean((ours - theirs)[ok] ** 2))))
    for km in (1, 2, 4, 8, 16):
        a, b = squares(ours, ok, max(int(km * 1000 / res), 1)), squares(theirs, ok, max(int(km * 1000 / res), 1))
        k = np.isfinite(a) & np.isfinite(b)
        if k.sum() > 9:
            out[f"r_{km}km"], out[f"rms_{km}km"] = float(np.corrcoef(a[k], b[k])[0, 1]), float(np.sqrt(np.mean((a - b)[k] ** 2)))
    return out


def gt(v, ok, res: int) -> float:
    return float(np.nansum(np.where(ok, v, 0.0)) * res ** 2 * 918 / 1e12)


def unseen(name: str, a, c: dict, form: str) -> pd.DataFrame:
    """Every held-out height once: pass (node), place, time, height and misfit of the tile in whose middle it lies."""
    k, parts = np.load(c["package"]), []
    shape = k["domain"].shape
    for t in c["tiles"]:
        d = folder(name, a, f"{t['name']}_{FORMS[form]}", cells(c))
        if not (d / "heldout.npz").exists():
            continue
        h, m, (r0, r1, c0, c1) = np.load(d / "heldout.npz"), np.load(d / "result.npz")["mask"].astype(bool), t["crop"]
        q = np.argwhere(m[::-1])[h["cell"]]                   # the solver counts cells with y ascending
        i, j = m.shape[0] - 1 - q[:, 0], q[:, 1]
        w = np.full(i.size, 9999)
        for cut, e in ((r0 > 0, i), (r1 < shape[0], m.shape[0] - 1 - i), (c0 > 0, j), (c1 < shape[1], m.shape[1] - 1 - j)):
            w = np.minimum(w, e) if cut else w
        g = pd.DataFrame(dict(node=h["node"], i=i + r0, j=j + c0, t=np.rint(h["t"] * 1e4).astype(np.int64), z=h["z"], misfit=h["z"] - h["model"], weight=w))
        parts.append(g.assign(n=g.groupby(["node", "i", "j", "t"]).cumcount()))      # a cell's heights come in the same order from every solve; their values can differ by millimetres
    if not parts:
        return pd.DataFrame()
    s = pd.concat(parts, ignore_index=True).sort_values("weight", kind="stable").drop_duplicates(["node", "i", "j", "t", "n"], keep="last")
    s["source"] = pd.read_parquet(Path(c["graph"]) / "nodes.parquet", columns=["source"]).source.to_numpy()[s.node]
    return s.set_index(["node", "i", "j", "t", "n"]).sort_index()


def unseen_parts(shelf: str, a, sets: dict, form: str) -> pd.DataFrame:
    """The same for a shelf in parts: every height from the part between whose cuts it lies."""
    g, out = json.loads((PARTS_DIR / f"{shelf}.json").read_text()), []
    edge = [-np.inf, *g["cuts"], np.inf]
    for n, c in sets.items():
        s, z, k = unseen(n, a, c, form), np.load(c["package"]), int(n.rsplit("_p", 1)[1])
        if s.empty:
            continue
        s = s.reset_index()
        q = (z["x"][s.j] - g["centre"][0]) * g["axis"][0] + (z["y"][s.i] - g["centre"][1]) * g["axis"][1]
        s = s[(q >= edge[k - 1]) & (q < edge[k])]
        out.append(s.assign(node=s.node + 10 ** 7 * k))       # every part's graph counts its passes from zero
    return pd.concat(out).set_index(["node", "i", "j", "t", "n"]).sort_index() if out else pd.DataFrame()


def nmad(v) -> float:
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.shelf_arguments(ap)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--form", default="layer", choices=tuple(FORMS))
    ap.add_argument("--against", type=Path, default=None)
    a = ap.parse_args()
    P, f, c = paths(a)
    res, rng, out = cells(c), np.random.default_rng(0), {}
    names = {(g, s): f.with_name(f"{f.stem}_{g}{'' if s == 'full' else '_' + s}.npz") for g in FORMS for s in ("full", "A", "B")}
    z = np.load(names[a.form, "full"])
    x, y, on, melt = z["x"], z["y"], z["mask"].astype(bool), -z["melt"]
    ice = on if "parts" in c else np.load(c["package"])["domain"].astype(bool)
    edge = ndimage.distance_transform_edt(np.pad(ice, 1))[1:-1, 1:-1] * res / 1e3
    print(f"{P.shelf.title}, {a.form}, {on.sum() * res ** 2 / 1e6:,.0f} km2 (melt positive): net {gt(melt, on, res):+.2f} Gt/yr = {np.nanmean(melt[on]):+.2f} m/yr; melting cells {gt(np.maximum(melt, 0), on, res):+.2f}, "
          f"freezing cells {gt(np.minimum(melt, 0), on, res):+.2f}; rms {np.sqrt(np.nanmean(melt[on] ** 2)):.2f} m/yr")
    name_of = outline_of(x, y, on)
    out["box"] = dict(net=gt(melt, on, res), km2=float(on.sum() * res ** 2 / 1e6))
    out["outlines"] = {n: dict(km2=float((name_of == n).sum() * res ** 2 / 1e6), net=gt(melt, name_of == n, res)) for n in sorted(set(name_of[on]))}
    print("  by outline (km2, Gt/yr):", ", ".join(f"{n} {q['km2']:,.0f}, {q['net']:.2f}" for n, q in out["outlines"].items()))
    if P.shelf.features:
        on = np.isin(name_of, P.shelf.features)
        print(f"  the shelf itself: {on.sum() * res ** 2 / 1e6:,.0f} km2, {gt(melt, on, res):+.2f} Gt/yr = {np.nanmean(melt[on]):+.2f} m/yr")
    out.update(net=gt(melt, on, res), km2=float(on.sum() * res ** 2 / 1e6), rms=float(np.sqrt(np.nanmean(melt[on] ** 2))), melting=gt(np.maximum(melt, 0), on, res), freezing=gt(np.minimum(melt, 0), on, res), by_distance={})
    for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 1e3)):
        k = on & (edge > lo) & (edge <= hi)
        if k.any():
            out["by_distance"][f"{lo}-{hi:g}"] = dict(km2=float(k.sum() * res ** 2 / 1e6), net=gt(melt, k, res), rms=float(np.sqrt(np.nanmean(melt[k] ** 2))))
            print(f"  {lo}-{hi:g} km from the edge: {k.sum() * res ** 2 / 1e6:8,.0f} km2, net {gt(melt, k, res):+7.2f} Gt/yr, mean {np.nanmean(melt[k]):+.2f}, rms {np.sqrt(np.nanmean(melt[k] ** 2)):.2f} m/yr")
    if names[a.form, "A"].exists() and names[a.form, "B"].exists():
        h = [-np.load(names[a.form, s])["melt"] for s in "AB"]
        k = on & np.isfinite(h[0] + h[1])
        n = 0.5 * (h[0] - h[1])[k]
        out["noise"] = dict(rms=float(np.sqrt(np.mean(n ** 2))), typical=nmad(n), r=float(np.corrcoef(h[0][k], h[1][k])[0, 1]), net_A=gt(h[0], k, res), net_B=gt(h[1], k, res))
        print("  halves of the data:", {k_: round(v, 3) for k_, v in out["noise"].items()})
    other = "floating" if a.form == "layer" else "layer"
    if names[other, "full"].exists():
        v = -np.load(names[other, "full"])["melt"]
        out[other] = compare(melt, v, res)
        print(f"  against the {other} form:", {k: round(q, 2) for k, q in out[other].items()})
    for name, v in published(x, y).items():
        if (np.isfinite(v) & on).sum() > 100:
            out[name] = compare(np.where(on, melt, np.nan), v, res)
            print(f"  {name}:", {k: round(q, 2) for k, q in out[name].items()})
    if a.against:
        o = np.load(a.against)
        i, j = (np.abs(o[n][None] - q[:, None]).argmin(1) for n, q in (("y", y), ("x", x)))
        near = (np.abs(o["y"][i] - y)[:, None] <= res) & (np.abs(o["x"][j] - x)[None] <= res)
        v = np.where(near & np.isfinite(o["melt"][np.ix_(i, j)]), -o["melt"][np.ix_(i, j)], np.nan)
        out["against"] = dict(map=str(a.against), **compare(np.where(on, melt, np.nan), v, res))
        print(f"  {a.against.name}:", {k: round(q, 2) for k, q in out["against"].items() if k != "map"})
        for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 1e3)):
            k = on & np.isfinite(v) & (edge > lo) & (edge <= hi)
            if k.any():
                print(f"    {lo}-{hi:g} km from the edge: rms {np.sqrt(np.mean(melt[k] ** 2)):.2f} against {np.sqrt(np.mean(v[k] ** 2)):.2f}, net {gt(melt, k, res):+.2f} against {gt(v, k, res):+.2f} Gt/yr")
    heights = (lambda form: unseen_parts(P.shelf.name, a, c["parts"], form)) if "parts" in c else (lambda form: unseen(P.shelf.name, a, c, form))
    s = heights(a.form)
    if len(s):
        t = heights(other)
        for src in ["all", *sorted(s.source.unique())]:
            q = s if src == "all" else s[s.source == src]
            out[f"unseen_{src}"] = dict(n=len(q), nmad=nmad(q.misfit), rms_capped=float(np.sqrt(np.mean(np.minimum(np.abs(q.misfit), CAP) ** 2))))
            line = f"  unseen {src}: {len(q):,} heights, typical miss {nmad(q.misfit):.3f} m"
            if len(t):
                w = q.join(t[["misfit"]], rsuffix="_other", how="inner")
                e, g = (np.minimum(np.abs(w[n]), CAP) ** 2 for n in ("misfit", "misfit_other"))
                b = pd.DataFrame(dict(e=e, g=g)).groupby(level="node").sum().to_numpy()
                draw = b[rng.integers(0, len(b), (1000, len(b)))].sum(1)
                lo, hi = np.percentile(100 * (draw[:, 0] / draw[:, 1] - 1), (5, 95))
                out[f"unseen_{src}"].update(other=nmad(w.misfit_other), change=float(100 * (e.sum() / g.sum() - 1)), lo=float(lo), hi=float(hi))
                line += f" ({other} form {nmad(w.misfit_other):.3f}; squared misfit {100 * (e.sum() / g.sum() - 1):+.1f} % [{lo:+.1f}, {hi:+.1f}])"
            print(line)
    p = f.with_name(f"{f.stem}_{a.form}_report.json")
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
