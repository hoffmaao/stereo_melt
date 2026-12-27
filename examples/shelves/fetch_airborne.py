"""IceBridge lidar granules (ATM, LVIS) over every shelf of the program, into the workspace stores.

One catalogue query per shelf (outline + buffer + 20 km, whole window), then every granule not on disk, for the strips' control
(``cache_control --source atm|lvis --no-prefetch``) and for the altimetry epochs (``build_altimetry_stack``) alike::

    $PY -m shelves.fetch_airborne --workers 6 [--dry-run]

Earthdata login from ``~/.netrc``. Last line: AIRBORNE_DONE.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from shelves import config
from shelves.registry import SHELVES
from stereo_melt.coregister.cache_airborne import PRODUCT_INFO, _aoi_bbox_lonlat
from stereo_melt.io.nsidc_cmr import download_nsidc_granule, query_nsidc_granules

_local = threading.local()


def fetch(job):
    g, out = job
    s = getattr(_local, "session", None)
    if s is None:
        s = _local.session = requests.Session()              # reads the login from ~/.netrc; one login per thread
    for wait in (5, 30, None):
        try:
            download_nsidc_granule(g["url"], out, session=s)
            return out.stat().st_size, ""
        except Exception as exc:  # noqa: BLE001 - one bad granule must not stop the fetch
            if wait is None:
                return 0, f"{g['name']}: {type(exc).__name__}: {exc}"[:200]
            time.sleep(wait)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shelves", nargs="+", default=[n for n, s in SHELVES.items() if s.sector == "ase"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    failed = 0
    for source, info in PRODUCT_INFO.items():
        found = {}
        for s in a.shelves:
            got = query_nsidc_granules(info["short_name"], bounding_box=_aoi_bbox_lonlat(config.get(s).aoi(), buffer_m=20_000.0),
                                       temporal=(f"{config.START_TIME}T00:00:00Z", f"{config.END_TIME}T00:00:00Z"))
            new = {g["name"]: g for g in got}
            print(f"{source} {s}: {len(new)} granules, {sum((g['size_mb'] or 0) for g in new.values()) / 1e3:.1f} GB", flush=True)
            found |= new
        root = config.AIRBORNE_GRANULES[source]
        root.mkdir(parents=True, exist_ok=True)
        todo = [(g, root / n) for n, g in sorted(found.items()) if not (root / n).exists()]
        print(f"{source}: {len(found)} granules over the shelves, {len(found) - len(todo)} on disk, {len(todo)} to fetch "
              f"({sum((g['size_mb'] or 0) for g, _ in todo) / 1e3:.1f} GB)", flush=True)
        if a.dry_run:
            continue
        t0, size = time.time(), 0
        with ThreadPoolExecutor(a.workers) as ex:
            for i, (n, err) in enumerate(ex.map(fetch, todo), start=1):
                size += n
                if err:
                    failed += 1
                    print(f"  FAILED {err}", flush=True)
                if i % 100 == 0 or i == len(todo):
                    print(f"  {source} {i}/{len(todo)}, {size / 1e9:.1f} GB ({time.time() - t0:.0f} s)", flush=True)
                    if shutil.disk_usage(root).free / 1e9 < config.MIN_FREE_GB:
                        print("STOP: disk floor", flush=True)
                        ex.shutdown(cancel_futures=True)
                        return 2
    print(f"AIRBORNE_DONE, {failed} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
