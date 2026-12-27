"""Raw repeat-DEM stack of a shelf: every aligned or uncorrected strip on one EPSG:3031 grid, dated at acquisition.

Pine Island's stage (:mod:`pig.build_stack`) for a registry shelf: aligned strips first, uncorrected ones where there is
no alignment or their own control does not support it (:mod:`shelves.alignment_qc`); strips whose median inside the AOI
leaves BedMachine's surface range by more than 100 m are dropped. PGC matchtag/bitmask applied; each epoch carries
``dem_id`` and ``source_variant``::

    $PY -m shelves.build_stack --shelf thwaites --tag all --workers 6

Writes ``processed/<shelf>_stack_<res>m_<tag>_<start>_<end>.nc``, a coverage figure and ``results/<...>_rejected.csv``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pig import build_stack as pig
from shelves import config
from shelves.alignment_qc import SUFFIX, verdicts
from stereo_melt.io.strip import acquisition_times
from stereo_melt.stack import build_stack, save_stack


def dems(P, root, variant):
    """``[(file, acquisition time, variant)]`` of the shelf's strips in ``root``, dated from the metadata in its own strip folder."""
    ours, (start, end) = set(P.catalog().dem_id), (pd.Timestamp(t) for t in P.shelf.window)
    files = [f for f in sorted(root.glob(f"*{SUFFIX}")) if f.name[:-len(SUFFIX)] in ours]
    times = acquisition_times([f.name[:-len(SUFFIX)] for f in files], P.strips_dir)
    return sorted(((f, t, variant) for f, t in zip(files, times) if start <= t < end), key=lambda r: r[1])


def sane(strips, bbox, zmin, zmax, workers: int):
    """PIG's median-elevation check, strips side by side: ``(kept, rejected)``."""
    check = partial(pig._alignment_sanity_check, aoi_bbox=bbox, median_min=zmin, median_max=zmax)
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(check, [[s] for s in strips], chunksize=4))
    return [s for k, _ in parts for s in k], [s for _, r in parts for s in r]


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--tag", required=True, help="names the stack and everything built from it")
    ap.add_argument("--delivered", action="store_true", help="only the strips as PGC delivers them (ingest_nocorr --delivered), no aligned ones")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    P, t0 = config.paths(a.shelf, a.root), time.time()
    verdict = verdicts(P, a.workers)
    aligned, uncorrected = (dems(P, *s) for s in P.sources)
    good = {d for d in verdict.index if verdict[d] == ""}
    if a.delivered:
        good = set()
    strips = [s for s in aligned if s[0].name[:-len(SUFFIX)] in good] + [s for s in uncorrected if s[0].name[:-len(SUFFIX)] not in good]
    strips = pig._filter_by_aoi_intersection(strips, P.aoi_shp)
    if not strips:
        raise SystemExit(f"no aligned or uncorrected strip under {P.data}")
    bbox = pig._aoi_bounds_3031(P.aoi_shp)
    zmin, zmax = pig._aoi_elevation_envelope(bbox, config.recipe.BEDMACHINE_NC, pad_m=100.0)
    kept, rejected = sane(strips, bbox, zmin, zmax, a.workers)
    out = P.stack(a.tag, a.res)
    name = f"{P.shelf.name}_stack_{a.res}m_{a.tag}"
    pd.DataFrame([(p.name[:-len(SUFFIX)], v, m) for p, _, v, m in rejected], columns=["dem_id", "variant", "median_m"]).to_csv(
        P.results / f"{name}_rejected.csv", index=False)
    print(f"{P.shelf.title}: {len(strips)} strips over the AOI, {len(rejected)} outside [{zmin:.0f}, {zmax:.0f}] m or empty "
          f"({time.time() - t0:.0f} s)", flush=True)
    ids = [p.name[:-len(SUFFIX)] for p, _, _ in kept]
    quality = [tuple(f if f.exists() else None for f in (P.strips_dir / f"{d}_matchtag.tif", P.strips_dir / f"{d}_bitmask.tif"))
               for d in ids]
    lacking = [d for d, q in zip(ids, quality) if None in q]
    if lacking:
        print(f"  no matchtag or bitmask for {len(lacking)} strips: {lacking[:5]}", flush=True)
    x0, y0, x1, y1 = (a.res * f(v / a.res) for f, v in zip((np.floor, np.floor, np.ceil, np.ceil), bbox))
    times = [t for _, t, _ in kept]
    stack = build_stack(paths=[p for p, _, _ in kept], times=times, x_min=x0, x_max=x1, y_min=y0, y_max=y1, res=float(a.res),
                        crs=pig.EPSG_3031_PROJ4, src_crs_override=pig.EPSG_3031_PROJ4, quality_files=quality, workers=a.workers)
    order = np.argsort(pd.to_datetime(times).values, kind="stable")        # build_stack sorts by time
    stack = stack.assign_coords(source_variant=("time", np.array([v for _, _, v in kept])[order]), dem_id=("time", np.array(ids)[order]))
    n = np.isfinite(stack.values).sum(axis=0)
    save_stack(stack, out)
    print(f"wrote {out}: {dict(stack.sizes)}, {pd.Series([v for _, _, v in kept]).value_counts().to_dict()}, median {np.median(n[n > 0]):.0f} "
          f"strips per covered cell ({time.time() - t0:.0f} s)", flush=True)

    fig, ax = plt.subplots(figsize=(6.4, 7.4), layout="constrained")
    im = ax.imshow(np.where(n > 0, n, np.nan), extent=(x0 / 1e3, x1 / 1e3, y0 / 1e3, y1 / 1e3), cmap="viridis")
    outline = P.shelf.outline()
    for g in getattr(outline, "geoms", [outline]):
        ax.plot(*(np.array(g.exterior.xy) / 1e3), color="w", lw=1)
    ax.set(title=f"{P.shelf.title}: strips per {a.res} m cell ({a.tag})", xlabel="x (km)", ylabel="y (km)")
    fig.colorbar(im, ax=ax, shrink=0.7, label="strips")
    fig.savefig(P.figures / f"{name}_coverage.png", dpi=200)
    return 0


if __name__ == "__main__":
    sys.exit(main())
