"""PIG strip ledger: every strip over the stack grid, 2010-2024, and the first stage it did not pass.

Universe = PGC's STAC catalog (``rema-strips-s2s041-2m``) over ``config.PIG_AOI_SHP`` (>= ``--min-km2`` of
footprint inside it), union the s2s041 strip index (pdemtools; it ends 2024-01-09) intersecting the AOI, union
every strip we hold (raw, aligned or quarantined in any ``data/ASP*`` root, or in one of the stacks), so a strip
one catalog misses still shows up. Keyed on (pair, segment), since some ids drop ``_lsf``.

Fates, in pipeline order (a strip's fate is the first stage it did not pass):
  not downloaded / on disk, never aligned / alignment quarantined / aligned, not in the raw stack /
  dropped: BAD_STRIPS / dropped: graph verdict / in the best stack
Each carries a reason read from what that stage left behind: fetch history (AOI and window of each fetch),
footprint vs grounded ice and the nocorr selection, ``bad_align/*/_REASON.txt``, ``build_stack`` rejection
lines in ``logs/``, the ``BAD_STRIPS`` comments in ``config.py``, the verdict table in ``results/``.
Footprint areas (km2) come from the catalog polygon rasterized on the stack grid: in the AOI, on the shelf
(BedMachine floating), on grounded ice, on the epoch graph's static-control cells, on rock.

Run (from ``examples/``)::

    $PY -m pig.scripts.strip_ledger            # writes results/pig_strip_ledger.csv and prints the summary
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import glob
import os
import re
from collections import Counter

import fiona
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from rasterio import features
from rasterio.transform import from_origin
from shapely.geometry import shape

from stereo_melt.io.rema import list_rema_strips_stac, strip_pair_seg

from pig import config

B = "is2ctempo_all3_tidetime_graph_alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane"
W = "2010-01-01_2025-01-01"
STACKS = {"raw": f"pig_stack_250m_is2ctempo_all3_{W}.nc", "graph": f"pig_stack_250m_{B}_tilt_corrected_{W}.nc",
          "vg500": f"pig_stack_250m_{B}_vg500_tilt_corrected_{W}.nc",
          "best": f"pig_stack_250m_{B}_vg500_tdseqb_tilt_corrected_{W}.nc"}
GRAPH = "pig_epoch_graph_250m_" + B.replace("_graph_alt_", "_alt_")
VERDICTS = f"pig_graph_verdicts_{B}_vg500.csv"
# AOI and window of every fetch that filled data/REMA/strips (logs/fetch_*.log, logs/stageA_fetch_strips_2018.log)
WIDE_FROM, WIDE_TO = pd.Timestamp("2018-10-14"), pd.Timestamp("2024-01-10")
IDX_END = pd.Timestamp("2024-01-10")
DATE_RE = re.compile(r"_(\d{8})_")


def strip_date(sid: str) -> pd.Timestamp:
    return pd.Timestamp(DATE_RE.search(sid).group(1))


def held() -> dict:
    """Keys -> what we hold: raw files, aligned roots, quarantined roots (+ reason)."""
    raw = {strip_pair_seg(e.name) for e in os.scandir(config.STRIPS_DIR) if e.name.endswith(".tif") and not e.name.endswith(("_matchtag.tif", "_bitmask.tif"))} - {None}
    aligned, quar = {}, {}
    for root in sorted(glob.glob(str(config.BASIN_DIR / "data" / "ASP*"))):
        name = os.path.basename(root)
        for p in glob.glob(f"{root}/asp_aligned/*-trans_reference-DEM.tif"):
            aligned.setdefault(strip_pair_seg(os.path.basename(p)), []).append(name)
        for d in glob.glob(f"{root}/bad_align/*"):
            f = os.path.join(d, "_REASON.txt")
            why = open(f).read().strip().split(". ")[0] if os.path.exists(f) else "quarantined"
            quar.setdefault(strip_pair_seg(os.path.basename(d)), []).append(f"{name}: {why}")
    return {"raw": raw, "aligned": aligned, "quar": quar}


def build_rejections() -> dict:
    """build_stack rejection lines in the logs: key -> 'variant: why' (the latest log wins)."""
    out = {}
    pat = re.compile(r"rejected: \S+\s+\[(\w+)\]\s+median=(\S+)\s+(SETSM_\S+?)-trans_reference-DEM")
    cells = re.compile(r"(SETSM_\S+?)-trans_reference-DEM: only (\d+) finite cells in AOI")
    for f in sorted(glob.glob(str(config.BASIN_DIR / "logs" / "*.log")), key=os.path.getmtime):
        try:
            txt = open(f, errors="ignore").read()
        except OSError:
            continue
        for var, med, sid in pat.findall(txt):
            out[strip_pair_seg(sid)] = f"{var}: pc_align result {med} median, outside the AOI elevation envelope"
        for sid, n in cells.findall(txt):
            out[strip_pair_seg(sid)] = f"only {n} finite cells in the AOI"
    return out


def bad_strip_reasons() -> dict:
    txt = open(config.BASIN_DIR / "config.py").read()
    return {strip_pair_seg(s): why.strip() for s, why in re.findall(r'"(SETSM_[^"]+)",\s*#\s*(.*)', txt)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-km2", type=float, default=1.0, help="minimum footprint inside the AOI (km2)")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "pig_strip_ledger.csv"))
    a = ap.parse_args()
    with fiona.open(config.PIG_AOI_SHP) as src:
        aoi = shape(next(iter(src))["geometry"])
    shelf_poly = gpd.read_file(config.ICESHELF_FEATURE_SHP)            # the AOI of the 2010-Oct 2018 fetches
    shelf_poly = shelf_poly[shelf_poly["NAME"] == config.ICESHELF_FEATURE_NAME].to_crs("EPSG:3031").union_all()

    # catalogs
    stac = list_rema_strips_stac(aoi, "2010-01-01", "2024-12-31", min_overlap_km2=a.min_km2)
    stac["key"] = stac.dem_id.map(strip_pair_seg)
    idx = gpd.read_parquet(config.STRIP_INDEX_SHP).to_crs("EPSG:3031")
    t1 = pd.to_datetime(idx.acqdate1).dt.tz_localize(None)
    idx = idx[(t1 >= "2010-01-01") & (t1 < "2025-01-01")]
    idx = idx[idx.intersects(aoi)].copy()
    idx["aoi_km2"] = idx.geometry.intersection(aoi).area / 1e6
    idx = idx[idx.aoi_km2 >= a.min_km2]
    idx["key"] = idx.dem_id.map(strip_pair_seg)
    print(f"catalogs over the stack AOI, 2010-2024, >= {a.min_km2:g} km2: STAC {len(stac)}, index {len(idx)} "
          f"(index ends {t1.max():%Y-%m-%d})", flush=True)

    H = held()
    stacks = {}
    for k, f in STACKS.items():
        ds = xr.open_dataset(config.PROCESSED_DIR / f)
        stacks[k] = {strip_pair_seg(d) for d in ds.dem_id.values.astype(str)}
        if k == "raw":
            x, y = ds.x.values, ds.y.values
    bad = bad_strip_reasons()
    rej = build_rejections()
    vt = pd.read_csv(config.RESULTS_DIR / VERDICTS)
    vmap = {strip_pair_seg(d): (k, n) for d, k, n in zip(vt.dem_id, vt.kept_slow, vt.n_slow)}
    nocsel = {strip_pair_seg(s) for s in pd.read_csv(config.RESULTS_DIR / "pig_nocorr_selection.csv").dem_id}

    # masks on the stack grid
    ny, nx = y.size, x.size
    aff = from_origin(x[0] - 125, y[0] + 125, 250, 250)
    bm = xr.open_dataset(config.BEDMACHINE_NC)["mask"].sel(x=xr.DataArray(x, dims="x"), y=xr.DataArray(y, dims="y"),
                                                         method="nearest").values
    dom = np.zeros(ny * nx, bool)
    dom[np.load(config.PROCESSED_DIR / GRAPH / "pixels.npz")["flat_index"]] = True
    dom = dom.reshape(ny, nx)
    grounded, rock, floating = (bm == 1) | (bm == 2), bm == 1, bm == 3
    static = grounded & dom

    # universe: catalogs + holdings
    geom, sid_of, date_of = {}, {}, {}
    for k, g, sid in zip(idx.key, idx.geometry.values, idx.dem_id):
        geom[k], sid_of[k], date_of[k] = g, sid, strip_date(sid)
    for k, g, sid, t in zip(stac.key, stac.geometry.values, stac.dem_id, stac.acqdate):
        geom[k], sid_of[k], date_of[k] = g, sid, pd.Timestamp(t)
    keys = set(geom)
    extra = (set(H["aligned"]) | set(H["quar"]) | stacks["raw"]) - keys
    print(f"held strips in no catalog listing over the AOI: {len(extra)}", flush=True)
    in_stac, in_idx = set(stac.key), set(idx.key)

    rows = []
    for k in sorted(keys | extra, key=lambda q: (str(q[0]), q[1])):
        g = geom.get(k)
        if g is not None:
            m = features.rasterize([(g, 1)], out_shape=(ny, nx), transform=aff, dtype="uint8").astype(bool)
            area = {n: float((m & v).sum()) * 0.0625 for n, v in
                    (("aoi_km2", np.ones_like(m)), ("shelf_km2", floating), ("grounded_km2", grounded),
                     ("static_km2", static), ("rock_km2", rock))}
            near_shelf = g.intersects(shelf_poly)
        else:
            area, near_shelf = {n: np.nan for n in ("aoi_km2", "shelf_km2", "grounded_km2", "static_km2", "rock_km2")}, None
        t = date_of.get(k)
        roots = H["aligned"].get(k, [])
        if k in stacks["best"]:
            fate, why = "in the best stack", ""
        elif k in stacks["vg500"] or k in stacks["graph"]:
            fate = "dropped: graph verdict"
            v = vmap.get(k)
            why = (f"graph kept {float(v[0]):.0%} of its {int(v[1])} slow/grounded cells (< 20 %)"
                   if v is not None else "dropped by write_graph_verdicts")
        elif k in stacks["raw"]:
            fate, why = ("dropped: BAD_STRIPS", bad[k]) if k in bad else ("not in the graph stack", "unexplained")
        elif roots:
            fate = "aligned, not in the raw stack"
            why = rej.get(k) or ("new root, not stacked yet" if set(roots) <= {"ASP_ground", "ASP_nocorrground"} else
                                 "root not in the all3 merge" if set(roots) <= {"ASP_is2cs2atmlvis", "ASP_cs2atmlvis"}
                                 else "not rejected in any build log")
        elif k in H["quar"]:
            fate, why = "alignment quarantined", "; ".join(H["quar"][k])
        elif k in H["raw"]:
            fate = "on disk, never aligned"
            if area["grounded_km2"] < 1:
                why = ("shelf only, no grounded control: nocorr ingest" if k in nocsel else
                       f"shelf only, no grounded control, {area['shelf_km2']:.0f} km2 of shelf (< 50 km2 nocorr cut)"
                       if k in in_idx else "shelf only, no grounded control; STAC-only, never in the nocorr selection")
            else:
                why = "reaches grounded ice, never aligned" + ("" if k in in_idx else " (STAC-only)")
        else:
            fate = "not downloaded"
            if t is None:
                why = "?"
            elif t < WIDE_FROM:
                why = ("2010 to Oct 2018 fetches searched the ice-shelf outline only" if not near_shelf else
                       "touches the ice-shelf outline but was not fetched")
            elif t < WIDE_TO:
                why = "IS2-era fetch (full AOI, strip index)" + (": not in the strip index" if k not in in_idx
                                                                   else ": in the index but not fetched")
            else:
                why = "2024 STAC pull kept shelf strips only" if area["shelf_km2"] < 5 else "2024 STAC pull missed it"
        rows.append(dict(pair=k[0], seg=k[1], dem_id=sid_of.get(k, f"{k[0]}_seg{k[1]}"), date=t, in_stac=k in in_stac,
                         in_index=k in in_idx, **area, roots=";".join(roots),
                         quarantine="; ".join(H["quar"].get(k, [])), fate=fate, reason=why))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} strips", flush=True)

    # summary
    order = ["in the best stack", "dropped: graph verdict", "dropped: BAD_STRIPS", "not in the graph stack",
             "aligned, not in the raw stack", "alignment quarantined", "on disk, never aligned", "not downloaded"]
    big = df[df.aoi_km2 >= 5]
    for lab, q in (("touching the shelf (>= 5 km2)", big[big.shelf_km2 >= 5]),
                   ("grounded only (< 5 km2 shelf, >= 5 km2 grounded)", big[(big.shelf_km2 < 5) & (big.grounded_km2 >= 5)])):
        print(f"\n{lab}: {len(q)} strips")
        for f in order:
            s = q[q.fate == f]
            if len(s):
                yr = Counter(pd.to_datetime(s.date).dt.year)
                print(f"  {f:31s} {len(s):4d}  shelf {s.shelf_km2.sum():8.0f} km2  grounded {s.grounded_km2.sum():8.0f} km2  "
                      f"static {s.static_km2.sum():7.0f} km2  {dict(sorted(yr.items()))}")
        miss = q[q.fate != "in the best stack"]
        for f, s in miss.groupby("fate"):
            print(f"    {f}: " + "; ".join(f"{r} ({n})" for r, n in Counter(s.reason).most_common(6)))
    only_s, only_i = df[df.in_stac & ~df.in_index], df[df.in_index & ~df.in_stac]
    print(f"\ncatalog cross-check: STAC-only {len(only_s)} ({dict(sorted(Counter(pd.to_datetime(only_s.date).dt.year).items()))}), "
          f"index-only {len(only_i)}, held but in neither {len(extra)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
