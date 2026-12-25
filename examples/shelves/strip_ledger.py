"""Where every catalog strip of a shelf stands, and how fast the alignment runs.

One row per strip of ``strips_catalog.csv`` with the first stage it did not pass: ``aligned``, ``did not converge`` or ``too
little control`` (aligned, but :mod:`shelves.alignment_qc` rejects it), ``quarantined`` (the aligner's own sanity checks),
``alignment failed``, ``no control`` (reaches grounded ice, no control cache), ``no grounded ice`` (floating or outside,
nothing to align to) or ``not aligned yet``. ``no control`` is only said of an era whose alignment has been through
(``shelves.align_strips`` leaves ``align_done_<era>`` in the ASP root)::

    $PY -m shelves.strip_ledger --shelf thwaites        # results/<shelf>_strip_ledger.csv + a summary with the rate
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import os
import sys

import pandas as pd

from shelves import config
from shelves.alignment_qc import SUFFIX, table


def reach(P) -> pd.Series:
    """dem_id -> "grounded" | "no grounded ice" | "outside", by the aligner's own test (kept in ``data/strip_reach.csv``)."""
    import geopandas as gpd

    from stereo_melt.coregister.align_driver import find_unaligned_strips
    f, cat = P.data / "strip_reach.csv", P.catalog()
    if f.exists():
        r = pd.read_csv(f).set_index("dem_id").reach
        if set(cat.dem_id) <= set(r.index):
            return r
    empty = P.data / "none_aligned"                           # so that aligned strips are classed too
    grounded = gpd.read_file(config.recipe.GROUNDING_LINE_SHP).iloc[0].geometry
    lists = find_unaligned_strips(P.strips_dir, empty, min(e.start for e in config.ERAS.values()),
                                  max(e.end for e in config.ERAS.values()), aoi_polygon=P.shelf.aoi(), grounded_polygon=grounded)
    r = pd.Series({p.stem: name for name, ls in zip(("grounded", "outside", "no grounded ice"), lists) for p, _ in ls}, name="reach")
    r = r.reindex(cat.dem_id).fillna("outside")
    r.rename_axis("dem_id").to_csv(f)
    return r


def ledger(P) -> pd.DataFrame:
    cat = P.catalog()
    asp = P.asp_root
    aligned = {n[:-len(SUFFIX)] for n in os.listdir(asp / "asp_aligned") if n.endswith(SUFFIX)}
    bad = set(os.listdir(asp / "bad_align")) if (asp / "bad_align").is_dir() else set()
    tried = pd.read_csv(asp / "align_status.csv").drop_duplicates("dem_id", keep="last").set_index("dem_id").ok \
        if (asp / "align_status.csv").exists() else pd.Series(dtype=int)
    done = {e for e in config.ERAS if (asp / f"align_done_{e}").exists()}
    r, verdict = reach(P), table(P).set_index("dem_id").verdict.to_dict()

    def fate(d, era):
        if d in aligned:
            return verdict.get(d, "") or "aligned"
        if d in bad:
            return "quarantined"
        if r[d] != "grounded":
            return "no grounded ice"
        if d in tried.index:
            return "alignment failed"
        return "no control" if era in done else "not aligned yet"
    cat["fate"] = [fate(d, e) for d, e in zip(cat.dem_id, cat.era)]
    noc = P.nocorr_root / "asp_aligned"
    cat["uncorrected"] = [(noc / f"{d}{SUFFIX}").exists() for d in cat.dem_id]
    return cat


def rate(P, hours: float = 12.0) -> str:
    f = P.asp_root / "align_status.csv"
    if not f.exists():
        return "no alignment recorded yet"
    t = pd.to_datetime(pd.read_csv(f).finished)
    recent = t[t >= t.max() - pd.Timedelta(hours=hours)]
    span = (recent.max() - recent.min()).total_seconds() / 3600
    return (f"{len(t)} attempts, last {t.max()}; {(len(recent) - 1) / span:.1f} strips/h over the last {span:.1f} h"
            if len(recent) > 2 and span > 0 else f"{len(t)} attempts, last {t.max()}")


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    led = ledger(P)
    out = P.results / f"{P.shelf.name}_strip_ledger.csv"
    led.to_csv(out, index=False)
    print(pd.crosstab(led.fate, led.era, margins=True).to_string())
    print(f"ingested uncorrected: {int(led.uncorrected.sum())}; alignment: {rate(P)}\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
