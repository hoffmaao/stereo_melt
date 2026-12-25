"""Uncorrected ingest of a shelf's strips that end without an alignment (Shean's "nocorr" path).

Strips over floating ice only, strips no control reaches, strips ``pc_align`` could not place and strips whose alignment
their own control does not support (:mod:`shelves.alignment_qc`) enter the stack at their own geolocation plus one vertical
offset per class (before / with ICESat-2): what ``pc_align`` had to remove from the shelf's usable strips, i.e. the median
over strips of the median (control - raw DEM) at each strip's control points (as :mod:`pig.ingest_nocorr`, which gave -1.36
and -1.26 m). The epoch graph solves their datums with a loose prior::

    $PY -m shelves.ingest_nocorr --shelf thwaites --estimate-only       # writes results/<shelf>_nocorr_bias.csv
    $PY -m shelves.ingest_nocorr --shelf thwaites --era preis2 --workers 3
    $PY -m shelves.ingest_nocorr --shelf thwaites --era preis2 --delivered --bias -1.36        # every strip, aligned or not

A strip that has control but no alignment attempt yet is left alone. Stops with exit code 3, nothing ingested, when a
class has fewer than ``--min-strips`` aligned strips or an offset beyond ``--max-bias``; ``--bias`` sets it by hand.
Output ``<shelf>/data/ASP_nocorr/asp_aligned``; strips already there are skipped.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from pig.ingest_nocorr import _sample_dem
from shelves import config
from shelves.alignment_qc import verdicts
from shelves.strip_ledger import ledger
from stereo_melt.coregister.asp import ingest_strip_nocorr

CLASS_OF_ERA = {"preis2": "pre_is2", "is2era": "is2", "2024": "is2"}
MIN_POINTS, MAX_POINTS = 100, 20_000                          # control points used per strip


def strip_bias(job) -> dict | None:
    """Median (control - raw DEM) at one aligned strip's control points."""
    dem_id, era, csv, strips = job
    c = pd.read_csv(csv, usecols=["easting", "northing", "h_mean"])
    if len(c) > MAX_POINTS:
        c = c.sample(MAX_POINTS, random_state=0)
    c = c.sort_values("northing", ascending=False)            # raster order: each block is decoded once
    d = c.h_mean.to_numpy() - _sample_dem(strips / f"{dem_id}.tif", c.easting.to_numpy(), c.northing.to_numpy())
    d = d[np.isfinite(d)]
    if d.size < MIN_POINTS:
        return None
    med = float(np.median(d))
    return dict(dem_id=dem_id, era=era, cls=CLASS_OF_ERA[era], n=d.size, bias=med, nmad=float(1.4826 * np.median(np.abs(d - med))))


def estimate(P, led: pd.DataFrame, workers: int, per_class: int) -> pd.DataFrame:
    a = led[led.fate == "aligned"]
    a = a.assign(cls=a.era.map(CLASS_OF_ERA), csv=[P.asp_root / "reference_files" / f"combined_reference_{d}.csv" for d in a.dem_id])
    a = a[[p.exists() for p in a.csv]]
    a = pd.concat([g.sample(min(per_class, len(g)), random_state=0) for _, g in a.groupby("cls")]) if len(a) else a
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(strip_bias, [(*r, P.strips_dir) for r in zip(a.dem_id, a.era, a.csv)]) if r]
    t = pd.DataFrame(rows, columns=["dem_id", "era", "cls", "n", "bias", "nmad"])
    t.to_csv(P.results / f"{P.shelf.name}_nocorr_bias.csv", index=False)
    for cls, g in t.groupby("cls"):
        print(f"  {cls}: {len(g)} strips, control - raw DEM {g.bias.median():+.2f} m (quartiles {g.bias.quantile(.25):+.2f} "
              f"{g.bias.quantile(.75):+.2f}); by year {g.groupby(g.dem_id.str.extract(r'_(20..)')[0].values).bias.median().round(2).to_dict()}", flush=True)
    return t


def _ingest(job):
    dem_id, root, z, strips = job
    try:
        ingest_strip_nocorr(str(strips / f"{dem_id}.tif"), str(root), z)
        return dem_id, ""
    except Exception as exc:  # noqa: BLE001 - one unreadable strip must not stop the rest
        return dem_id, str(exc)


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--era", choices=tuple(config.ERAS), action="append", help="only these eras (repeatable)")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--bias", type=float, default=None, help="offset added to every strip (m) instead of the estimate")
    ap.add_argument("--per-class", type=int, default=80, help="aligned strips sampled per class")
    ap.add_argument("--min-strips", type=int, default=20)
    ap.add_argument("--max-bias", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=None, help="ingest only the first N strips")
    ap.add_argument("--unaligned-too", action="store_true", help="also the strips that could be aligned but are not: a sector whose planes all come from the altimetry")
    ap.add_argument("--delivered", action="store_true", help="every strip, also the aligned ones: a stack of strips where PGC delivers them (build_stack --delivered)")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    verdicts(P, a.workers)
    led = ledger(P)
    t = estimate(P, led, a.workers, a.per_class) if a.bias is None or a.estimate_only else None
    if a.estimate_only:
        return 0
    todo = led if a.delivered else led[led.fate.isin(("no grounded ice", "no control", "alignment failed", "quarantined", "did not converge", "too little control", *(("not aligned yet",) if a.unaligned_too else ())))]
    if a.era:
        todo = todo[todo.era.isin(a.era)]
    waiting = led[(led.fate == "not aligned yet") & (not (a.unaligned_too or a.delivered)) & (led.era.isin(a.era) if a.era else True)]
    print(f"{P.shelf.title}: {len(todo)} strips to ingest uncorrected {todo.fate.value_counts().to_dict()}; {len(waiting)} still "
          "wait for alignment and are left alone", flush=True)
    z = {}
    for cls in sorted(set(todo.era.map(CLASS_OF_ERA))):
        g = t[t.cls == cls] if t is not None else None
        z[cls] = a.bias if a.bias is not None else float(g.bias.median()) if len(g) else np.nan
        if a.bias is None and (len(g) < a.min_strips or not abs(z[cls]) <= a.max_bias):
            print(f"  STOP: {cls} offset {z[cls]:+.2f} m from {len(g)} strips; check it by hand and pass --bias", flush=True)
            return 3
    jobs = [(d, P.nocorr_root, z[CLASS_OF_ERA[e]], P.strips_dir) for d, e in zip(todo.dem_id, todo.era)][:a.limit]
    t0, failed, done = time.time(), [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i in range(0, len(jobs), 4 * a.workers):          # in batches, so the disk floor is checked on the way
            free = shutil.disk_usage(P.root).free / 1e9
            if free < config.MIN_FREE_GB:
                print(f"  STOP: {free:.0f} GB free, below {config.MIN_FREE_GB:.0f}; {len(jobs) - i} strips left", flush=True)
                return 2
            for d, err in ex.map(_ingest, jobs[i:i + 4 * a.workers]):
                done += 1
                failed += [d] if err else []
                if err:
                    print(f"  FAILED {d}: {err}", flush=True)
            print(f"  {done}/{len(jobs)} ({time.time() - t0:.0f} s, {len(failed)} failed)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
