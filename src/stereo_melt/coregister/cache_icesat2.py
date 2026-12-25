# Copyright (C) 2024-2026 by Andrew Hoffman <andrewohoffman@gmail.com>
#
# This file is part of stereo_melt.

r"""ICESat-2 ATL06 cache: per-strip altimetric control points.

The IS2 counterpart of :mod:`cache_cryotempo` / :mod:`cache_airborne`: for every in-window strip that reaches
grounded ice, query SlideRule (:func:`stereo_melt.coregister.reference.download_icesat2_data`) over the strip
within ``time_window_days`` of its date, keep grounded points whose advection ``|v| |dt|`` stays inside
``displacement_budget_m`` (Shean et al. 2019), and write ``icesat2_filtered_<dem_id>.h5``.
``align_strips`` reads the cache only, so a failed query costs a rerun of this stage, not an alignment.
A strip whose query fails or returns nothing counts as ``fail``; rerunning retries just those. The SlideRule client
answers a refused request (403 without a login) like an empty one, so the service is asked for its version at the start
and after every ``fail``, and the run stops with an error when it refuses.
"""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import geopandas as gpd
import pandas as pd

from ..io.altimetry import write_control_h5
from ..io.atl06 import read_store
from .cache_cs2 import _strip_bbox, find_in_window_strips
from .reference import _filter_is2_by_sampled_fields, download_icesat2_data
from .strip_selection import FROMFILE_PREFIX, add_dem_id_argument, select_dem_ids


def _build_argparser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, fromfile_prefix_chars=FROMFILE_PREFIX)
    p.add_argument("--limit", type=int, default=None, help="Process at most N strips (smoke test).")
    add_dem_id_argument(p)
    p.add_argument("--overwrite", action="store_true",
                   help="Refresh cache entries even if they already exist.")
    return p


def _check_service() -> None:
    """Raise when SlideRule does not answer."""
    import sliderule
    sliderule.source("version", {}, rethrow=True)


def control_from_store(store: Path, strip_boundary, center_time, output_dir: Path, *, time_window: int, velocity_path: str,
                       bedmachine_path: str, max_speed_myr: float, displacement_budget_m: float | None, dem_id: str) -> str | None:
    r"""A strip's control points from a local ATL06 store: good segments (quality summary 0) within ``time_window`` days, through the
    filter of :func:`stereo_melt.coregister.reference.download_icesat2_data` (grounded ice, displacement budget). None when none is left."""
    window = pd.Timedelta(days=time_window)
    t = read_store(store, strip_boundary.bounds, center_time - window, center_time + window, columns=["time", "x", "y", "h"])
    if t.empty:
        return None
    t = t.rename(columns={"x": "easting", "y": "northing", "h": "h_mean"})
    kept = _filter_is2_by_sampled_fields(t, velocity_path=velocity_path, bedmachine_path=bedmachine_path, max_speed_myr=max_speed_myr,
                                         dem_center_date=center_time.strftime("%Y-%m-%d"), displacement_budget_m=displacement_budget_m)
    if kept.empty:
        return None
    return write_control_h5(kept[["time", "easting", "northing", "h_mean"]], Path(output_dir) / f"icesat2_filtered_{dem_id}.h5")


def run_cache_icesat2_main(
    *,
    aoi_polygon,
    grounding_line_shp: Path,
    strips_dir: Path,
    cache_dir: Path,
    bedmachine_path: Path,
    velocity_path: Path,
    start_time: str,
    end_time: str,
    time_window_days: int = 365,
    displacement_budget_m: float | None = 10.0,
    max_speed_myr: float = 1.0e9,
    description: str = "Cache ICESat-2 ATL06 control points for a basin's REMA strips.",
    args: argparse.Namespace | None = None,
    store: Path | None = None,
) -> int:
    r"""Per-basin entry point; the parameters are the basin-config surface. Returns 1 when a non-empty
    batch ends with no cached strip at all. ``store``: take the points from a local ATL06 store
    (:mod:`stereo_melt.io.atl06`) instead of asking SlideRule for them, same filters."""
    if args is None:
        args = _build_argparser(description).parse_args()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    grounded = gpd.read_file(grounding_line_shp).iloc[0].geometry
    todo = [(p, t) for p, t in find_in_window_strips(strips_dir, start_time, end_time, aoi_polygon=aoi_polygon)
            if _strip_bbox(p).intersects(grounded)]
    print(f"Window {start_time} .. {end_time}\nFound {len(todo)} strips to consider for IS2 caching.")
    todo = select_dem_ids(todo, args.dem_id)[: args.limit]

    counts = {"ok": 0, "skip": 0, "fail": 0}
    if todo and store is None:
        _check_service()
    for i, (p, t) in enumerate(todo, start=1):
        if (cache_dir / f"icesat2_filtered_{p.stem}.h5").exists() and not args.overwrite:
            result = "skip"
        else:
            print(f"\n=== {t.date()}  {p.stem} ===", flush=True)
            try:
                common = dict(time_window=time_window_days, velocity_path=str(velocity_path), bedmachine_path=str(bedmachine_path),
                              max_speed_myr=max_speed_myr, displacement_budget_m=displacement_budget_m, dem_id=p.stem)
                out = control_from_store(store, _strip_bbox(p), t, cache_dir, **common) if store is not None else download_icesat2_data(
                    strip_boundary=_strip_bbox(p), grounded_shapefile=str(grounding_line_shp),
                    dem_center_date=t.strftime("%Y-%m-%d"), output_dir=str(cache_dir), **common)
            except Exception as exc:  # noqa: BLE001
                print(f"!! IS2 cache FAILED for {p.stem}: {exc}")
                traceback.print_exc()
                out = None
            result = "ok" if out else "fail"
        counts[result] += 1
        print(f"[{i}/{len(todo)}] {t.date()}  {p.stem}  -> {result.upper()}  "
              f"(ok={counts['ok']} skip={counts['skip']} fail={counts['fail']})", flush=True)
        if result == "fail" and store is None:
            _check_service()
    print(f"\n=== IS2 cache summary: {counts['ok']} new, {counts['skip']} already cached, "
          f"{counts['fail']} failed or empty (of {len(todo)} strips) ===")
    return int(bool(todo) and counts["fail"] == len(todo))
