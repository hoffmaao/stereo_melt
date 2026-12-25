"""Which of a shelf's alignments its own control can vouch for.

Per aligned strip, the robust plane through (aligned DEM - control) at the control points on the strip
(:mod:`stereo_melt.coregister.alignment_quality`). Two ways to fail; a strip that fails enters the stack uncorrected, with
the epoch graph's loose prior, like one ``pc_align`` could not place (:mod:`shelves.ingest_nocorr`). Its aligned DEM is kept.

- ``did not converge``: scatter above 5 m on at least 100 points (Pine Island's check, whose strips are dropped there);
- ``too little control``: fewer than 100 points on the strip. Pine Island keeps these with a tight prior, and its all4 graph
  then moved 5 of 11 such strips from before ICESat-2 by more than 3 m, against 2-3 % of the strips with over 300 points.
  Sparse control makes them common elsewhere (a quarter of the aligned strips at Thwaites).

The table ``results/<shelf>_alignment_qc.csv`` grows: only strips not in it are measured. The stages that need it call
:func:`verdicts`; by hand::

    $PY -m shelves.alignment_qc --shelf thwaites --workers 4
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import rasterio

from pig.scripts.qc_residual_planes import MAX_SD_M, MIN_N
from shelves import config
from stereo_melt.coregister.alignment_quality import residual_planes_for_strips

SUFFIX = "-trans_reference-DEM.tif"
XYZ = ["easting", "northing", "h_mean"]


def residual_plane(job) -> pd.DataFrame:
    dem_id, dem, control = job
    c = pd.read_csv(control, usecols=XYZ)
    with rasterio.open(dem) as d:                              # the library thins the points before it looks where they are
        c = c[c.easting.between(d.bounds.left, d.bounds.right) & c.northing.between(d.bounds.bottom, d.bounds.top)]
    return residual_planes_for_strips([(dem_id, dem, c[XYZ].to_numpy())], max_points=50_000)


def table(P) -> pd.DataFrame:
    """The strips measured so far, with their ``verdict`` ("" = usable)."""
    f = P.results / f"{P.shelf.name}_alignment_qc.csv"
    qc = pd.read_csv(f) if f.exists() else pd.DataFrame({"dem_id": pd.Series(dtype=str), "sd": pd.Series(dtype=float), "n": pd.Series(dtype=int)})
    return qc.assign(verdict=np.select([qc.n < MIN_N, qc.sd > MAX_SD_M], ["too little control", "did not converge"], ""))


def verdicts(P, workers: int) -> pd.Series:
    """dem_id -> verdict of every aligned strip, measuring the new ones first."""
    dems = {p.name[:-len(SUFFIX)]: p for p in sorted((P.asp_root / "asp_aligned").glob(f"*{SUFFIX}"))}
    known = table(P).drop(columns="verdict")
    jobs = [(d, p, P.asp_root / "reference_files" / f"combined_reference_{d}.csv") for d, p in dems.items() if d not in set(known.dem_id)]
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            new = pd.concat(ex.map(residual_plane, jobs))
        (pd.concat([known, new]) if len(known) else new).to_csv(P.results / f"{P.shelf.name}_alignment_qc.csv", index=False)
    qc = table(P).set_index("dem_id").reindex(list(dems))
    ok = qc[qc.verdict == ""]
    print(f"{P.shelf.title}: {len(qc)} aligned strips, {len(jobs)} newly checked; {len(ok)} usable (scatter {ok.sd.median():.2f} m), "
          f"{qc.verdict[qc.verdict != ''].value_counts().to_dict()}", flush=True)
    return qc.verdict


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    verdicts(config.paths(a.shelf, a.root), a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
