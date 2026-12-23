"""Stack the strips at 25 m and take each one's leftover tilt out.

    python -m takahe_lakes.build_stack

The tilt fit is the pipeline's joint one (a height and a trend per cell, a
plane per strip), on 100 m cells of steady ice clear of every active lake;
its planes are then taken off the 25 m stack.
"""
import numpy as np
import pandas as pd
import xarray as xr

from stereo_melt.coregister.alignment_quality import aggregate_basin_quality
from stereo_melt.coregister.control_source import build_per_epoch_ez
from stereo_melt.coregister.tilt import (apply_tilt, build_static_control_mask,
                                         fit_tilt_stack)
from stereo_melt.coregister.tilt_qc import score_tilt_residuals, suggest_bad_epochs
from stereo_melt.stack import build_stack, save_stack
from takahe_lakes import config
from takahe_lakes.common import lake_masks, nearest, strip_date

PS = ("+proj=stere +lat_0=-90 +lat_ts=-71 +lon_0=0 +x_0=0 +y_0=0 "
      "+datum=WGS84 +units=m +no_defs +type=crs")
END = "-trans_reference-DEM.tif"


def strips():
    """The aligned strips, by date."""
    found = {p.name.replace(END, ""): p for p in
             (config.ASP_IS2 / "asp_aligned").glob("*" + END)}
    return sorted(((i, p) for i, p in found.items() if i not in config.BAD_STRIPS),
                  key=lambda r: (strip_date(r[0]), r[0]))


def stack_at(items, res):
    ids = [i for i, _ in items]
    # build_stack sorts by time: a microsecond a strip keeps same-day order
    t = [strip_date(i) + pd.Timedelta(k, "us") for k, i in enumerate(ids)]
    s = build_stack([p for _, p in items], t, config.AOI[0], config.AOI[2],
                    config.AOI[1], config.AOI[3], res, src_crs_override=PS, crs=PS)
    return s.assign_coords(dem_id=("time", ids))


def fit(items):
    s = stack_at(items, config.FIT_RES)
    mx, my, _, near = lake_masks()
    X, Y = np.meshgrid(s.x.values, s.y.values)
    clear = ~nearest(near, mx, my, X, Y)
    control = build_static_control_mask(s, shapefile_mask=clear)
    ez, kinds = build_per_epoch_ez(
        s.time.values, config.ASP_IS2,
        epoch_dem_ids=s.dem_id.values)
    print("control cells %.0f%% of the box; strips by control: %s"
          % (100 * float(control.mean()), kinds), flush=True)
    params, flat = fit_tilt_stack(s, control_mask=control, Ez=ez,
                                  min_width=config.MIN_WIDTH_M)
    quality = aggregate_basin_quality([(config.ASP_IS2 / "asp_aligned", "is2")])
    score = score_tilt_residuals(flat, params, control.values,
                                 alignment_quality=quality)
    return s, params, control, score, ez


def main():
    for d in (config.PROCESSED, config.FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    items = strips()
    s, params, control, score, ez = fit(items)
    bad = set(suggest_bad_epochs(score).dem_id)
    if bad:
        print("dropped by the pipeline's screen, and fitted again:", *sorted(bad))
        items = [r for r in items if r[0] not in bad]
        s, params, control, score, ez = fit(items)
    score = score.set_index("dem_id").loc[list(s.dem_id.values)]
    score["ez"] = ez
    for k in ("tilt_dx", "tilt_dy", "tilt_dz"):
        score[k] = params[k].values
    score.to_csv(config.PROCESSED / "strips.csv")
    params.assign(control=(("y", "x"), control.values)).to_netcdf(
        config.PROCESSED / "tilt.nc")
    full = stack_at(items, config.RES)
    if list(full.dem_id.values) != list(s.dem_id.values):
        raise ValueError("the two stacks list their strips differently")
    out = [apply_tilt(full.isel(time=k), *(float(params[n][k]) for n in
                      ("tilt_dx", "tilt_dy", "tilt_dz", "xref", "yref")))
           .astype("float32") for k in range(full.sizes["time"])]
    out = xr.concat(out, dim="time").assign_coords(
        time=full.time, dem_id=("time", full.dem_id.values)).rename("z")
    save_stack(out, config.PROCESSED / "lake11_stack_25m.nc")
    print("STACK_DONE", dict(out.sizes))


if __name__ == "__main__":
    main()
