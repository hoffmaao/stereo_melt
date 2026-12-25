"""CryoSat-2 land-ice granules (CryoTEMPO) of every pass over the shelves of the program, once for all of them.

``cache_control --prefetch-only`` asks strip by strip which passes it needs, about 90 minutes a shelf. Here a pass counts when
its ground track comes within 15 km of a shelf's box, for all shelves and months at once, and one pool of connections fetches
what is missing::

    $PY -m shelves.fetch_cryotempo --workers 12

Granules go to ``shelves.config.CRYOTEMPO_GRANULES`` (those on disk are kept), their extents to ``CRYOTEMPO_INDEX``. Then rebuild
the point store: ``shelves.store_cryotempo --rebuild``. The tracks come from the headers of the SARIn passes in
``config.CS2_HDRS``, which end in 2024-03. Last line: CRYOTEMPO_DONE.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np
from pyproj import Geod, Transformer

from shelves import config
from shelves.registry import SHELVES
from stereo_melt.coregister.cache_cryotempo import TEMPO_POCA_LI_REMOTE, _name_span, index_granule_bounds
from stereo_melt.coregister.cache_cs2 import _parse_hdr_segment
from stereo_melt.io.esa_cs2_ftp import esa_client

STEPS = 200                                                   # points along a pass (its median length is 500 km)


def spans_over(ym, boxes) -> np.ndarray:
    """(start, stop) in seconds of the month's SARIn passes whose track crosses one of ``boxes`` (EPSG:3031)."""
    seg, span = [], []
    for f in sorted((config.CS2_HDRS / f"{ym[0]}" / f"{ym[1]:02d}").glob("*SIR_SIN_2*.HDR")):
        s, t = _parse_hdr_segment(f.read_bytes()), _name_span(f.name)
        if s is not None and t is not None and min(s["Start_Lat"], s["Stop_Lat"]) < -55:
            seg.append((s["Start_Long"], s["Start_Lat"], s["Stop_Long"], s["Stop_Lat"]))
            span.append((t[0].timestamp(), t[1].timestamp()))
    if not seg:
        return np.zeros((0, 2))
    a = np.array(seg)
    g = Geod(ellps="WGS84")
    az, _, d = g.inv(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
    k = np.linspace(0, 1, STEPS)
    lon, lat, _ = g.fwd(*(np.repeat(v, STEPS) for v in (a[:, 0], a[:, 1], az)), (d[:, None] * k).ravel())
    x, y = Transformer.from_crs(4326, 3031, always_xy=True).transform(lon, lat)
    on = np.zeros(x.size, bool)
    for x0, y0, x1, y1 in boxes:
        on |= (x > x0) & (x < x1) & (y > y0) & (y < y1)
    return np.array(span)[on.reshape(-1, STEPS).any(1)]


def missing(ym, spans, client) -> tuple[int, list]:
    """The month's granules that overlap one of ``spans`` in time and are not on disk."""
    if not len(spans):
        return 0, []
    want, n = [], 0
    s = spans[np.argsort(spans[:, 0])]
    for e in client.list_dir(f"{TEMPO_POCA_LI_REMOTE}/{ym[0]}/{ym[1]:02d}/ANTARC"):
        t = _name_span(e["name"]) if e["name"].endswith(".nc") and "TDP_LI" in e["name"] else None
        if t is None:
            continue
        a, b = t[0].timestamp() - 10, t[1].timestamp() + 10
        if ((s[:, 0] <= b) & (s[:, 1] >= a)).any():
            n += 1
            if not (config.CRYOTEMPO_GRANULES / e["name"]).exists():
                want.append(e)
    return n, want


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shelves", nargs="+", default=[n for n, s in SHELVES.items() if s.sector == "ase"])
    ap.add_argument("--workers", type=int, default=12, help="connections to the server")
    ap.add_argument("--dry-run", action="store_true", help="list what is missing, download nothing")
    a = ap.parse_args()
    boxes = [(x0 - 15e3, y0 - 15e3, x1 + 15e3, y1 + 15e3) for x0, y0, x1, y1 in (config.get(s).aoi().bounds for s in a.shelves)]
    months = [(y, m) for y in range(2010, 2025) for m in range(1, 13) if (config.CS2_HDRS / f"{y}" / f"{m:02d}").is_dir()]
    t0 = time.time()
    with ProcessPoolExecutor(6, mp_context=config.FRESH) as ex:
        spans = list(ex.map(partial(spans_over, boxes=boxes), months))
    print(f"{sum(map(len, spans))} passes over {len(a.shelves)} shelves in {len(months)} months ({time.time() - t0:.0f} s)", flush=True)
    client = esa_client(timeout=120)
    with ThreadPoolExecutor(a.workers) as ex:
        found = list(ex.map(lambda q: missing(*q, client), zip(months, spans)))
        todo = [e for _, w in found for e in w]
        print(f"{sum(n for n, _ in found)} granules, {len(todo)} to fetch ({time.time() - t0:.0f} s)", flush=True)
        if a.dry_run:
            return 0

        def one(e):
            try:
                return client.download(e["path"], config.CRYOTEMPO_GRANULES / e["name"])
            except Exception as exc:  # noqa: BLE001 - one bad granule must not stop the fetch
                return f"{e['name']}: {exc}"
        t1, size, failed = time.time(), 0, 0
        for i, r in enumerate(ex.map(one, todo), start=1):
            if isinstance(r, str):
                failed += 1
                print(f"  FAILED {r}"[:200], flush=True)
            else:
                size += r
            if i % 200 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} granules, {size / 1e6:.0f} MB, {i / (time.time() - t1):.1f} a second, {failed} failed", flush=True)
    index_granule_bounds(config.CRYOTEMPO_GRANULES, config.CRYOTEMPO_INDEX, workers=4)
    print(f"CRYOTEMPO_DONE, {failed} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
