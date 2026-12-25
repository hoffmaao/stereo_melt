"""Radar thickness of the IceBridge flights over the shelves: NSIDC's IRMCR2 (MCoRDS level 2, 2009-2019), the public product of the CReSIS picks.

One CSV file per flight (position, time, thickness, surface, bottom, quality), over the Earthdata login of ``~/.netrc``::

    $PY -m shelves.fetch_irmcr2 [--shelves thwaites getz ...] [--workers 4]

Writes ``data/IRMCR2/<flight>.csv`` and ``data/IRMCR2/flights.csv`` (which flight crosses which shelf). Files on disk are kept.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from pyproj import Transformer
from shapely.geometry.polygon import orient

from shelves import config
from shelves.registry import get

CATALOGUE = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
STORE = config.recipe.DATA_DIR / "IRMCR2"
SHELVES = ("thwaites", "dotson_crosson", "getz", "cosgrove", "abbot", "venable", "stange", "bach", "george_vi", "wilkins")


def flights(shelf: str) -> pd.DataFrame:
    """Flights crossing the convex hull of the shelf's outline: ``shelf, flight, date, url``."""
    p = orient(get(shelf).outline().simplify(3000).convex_hull.segmentize(20e3))      # counter-clockwise on the map
    to_lonlat = Transformer.from_crs(3031, 4326, always_xy=True)
    ring = [to_lonlat.transform(*q) for q in p.exterior.coords]
    r = requests.get(CATALOGUE, params=dict(short_name="IRMCR2", page_size=2000, polygon=",".join(f"{v:.4f}" for c in ring for v in c)), timeout=120)
    r.raise_for_status()
    rows = []
    for g in r.json()["items"]:
        url = [u["URL"] for u in g["umm"].get("RelatedUrls", []) if u["Type"] == "GET DATA" and u["URL"].startswith("https")]
        rows.append(dict(shelf=shelf, flight=g["umm"]["GranuleUR"], date=g["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"][:10], url=url[0]))
    return pd.DataFrame(rows)


def fetch(job) -> str | None:
    """One file; ``None``, or what went wrong."""
    name, url = job
    out = STORE / name
    if out.exists():
        return None
    try:
        with requests.get(url, timeout=120) as r:              # requests answers Earthdata's login page from ~/.netrc
            r.raise_for_status()
            if not r.content.lstrip()[:3].upper().startswith(b"LAT"):
                return f"{name}: not the product but {r.content[:60]!r}"
            part = out.with_suffix(".part")
            part.write_bytes(r.content)
            part.replace(out)
    except requests.RequestException as e:
        return f"{name}: {type(e).__name__} {str(e)[:120]}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shelves", nargs="+", default=SHELVES)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    t = pd.concat([flights(s) for s in a.shelves], ignore_index=True)
    old = STORE / "flights.csv"
    if old.exists():
        t = pd.concat([pd.read_csv(old), t]).drop_duplicates(["shelf", "flight"], keep="last")
    t.to_csv(old, index=False)
    jobs = list(t.drop_duplicates("flight")[["flight", "url"]].itertuples(index=False, name=None))
    with ThreadPoolExecutor(a.workers) as ex:
        bad = [e for e in ex.map(fetch, jobs) if e]
    print("\n".join(bad[:10]))
    have = list(STORE.glob("IRMCR2_*.csv"))
    print(f"{len(jobs)} flights, {len(have)} on disk ({sum(f.stat().st_size for f in have) / 1e6:.0f} MB), {len(bad)} failed\nIRMCR2_{'DONE' if not bad else 'FAILED'}")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
