"""Exact geoid and another firn field in a finished epoch graph and its melt package (stereo_melt's interpreter, from ``examples/``)::

    $PY -m shelves.static_fields --shelf beardmore_shelf --graph <epoch graph folder> --package <package.npz> --firn imau --label egm_imau

BedMachine keeps its geoid in whole metres, cut toward zero: a stack corrected with it has steps of 1 m along the geoid's contours, 9.4 m of thickness
that stand still while the ice moves through them, so the melt solve reads a line of melt or freezing along each. Its firn air content has nodes 10 km
apart with jumps of up to 12 m between them, which the solve reads as patches of melt. Both are fields that do not change with time, subtracted from every
strip and every altimeter alike: the datums of the graph do not see them, and the heights are put right through the graph's reference surface alone.

Geoid: EGM2008 at full precision, from ASP's ``dem_geoid``. Firn: ``bedmachine``, ``bedmachine10`` (10 km Gaussian), ``imau`` (IMAU-FDM v1.2A) or
``gemb`` (GEMB v1.5), both as the mean of 2009-2023 through a thin-plate spline of their nodes. Writes a graph folder ``<graph>_<label>`` (links to the
observations, its own ``pixels.npz``) and ``<package>_<label>.npz``; the old files stay as they are.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rioxarray  # noqa: F401
import xarray as xr
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter

import stereo_melt.envsetup  # noqa: F401
from pig.compare_radar_thickness import N_ICE
from shelves import config

ASP = Path("/opt/StereoPipeline-3.5.0-alpha-2025-01-10-x86_64-Linux/bin")
FIRN = Path(__file__).resolve().parents[2] / "data" / "firn"


def egm2008(x, y, path):
    """Height of EGM2008 above WGS84 (m) on a north-up EPSG:3031 grid; kept in ``path``."""
    if not path.exists():
        dx = float(x[1] - x[0])
        zero = path.with_name(path.stem + "_zero.tif")
        with rasterio.open(zero, "w", driver="GTiff", height=y.size, width=x.size, count=1, dtype="float32", crs="EPSG:3031",
                           transform=from_origin(x[0] - dx / 2, y[0] + dx / 2, dx, dx), nodata=-9999) as r:
            r.write(np.zeros((y.size, x.size), np.float32), 1)
        env = {k: v for k, v in os.environ.items() if k not in ("PROJ_DATA", "PROJ_LIB")}
        subprocess.run([ASP / "dem_geoid", zero, "--geoid", "EGM2008", "-o", path.with_suffix("")], check=True, env=env, stdout=subprocess.DEVNULL)
        with rasterio.open(path.with_name(path.stem + "-adj.tif")) as r:
            n, prof = -r.read(1), r.profile
        with rasterio.open(path, "w", **prof) as w:
            w.write(n.astype(np.float32), 1)
        for p in [zero, *path.parent.glob(path.stem + "-adj.tif"), *path.parent.glob(path.stem + "-log-*")]:
            p.unlink()
    with rasterio.open(path) as r:
        return r.read(1).astype(float)


def bedmachine_geoid(x, y):
    """What ``apply_geoid_to_stack`` subtracted on this grid until December 2026. It resampled the int16 field as it is, so the grid holds whole metres too and
    the steps are sharp (raw minus corrected strips of Beardmore: 0.002 m left next to the contours; with bilinear ramps between BedMachine's nodes 0.34 m)."""
    like = xr.DataArray(np.zeros((y.size, x.size), np.float32), dims=("y", "x"), coords={"y": y, "x": x}).rio.write_crs("EPSG:3031")
    with xr.open_dataset(config.recipe.BEDMACHINE_NC) as d:
        g = d.geoid.rio.write_crs("EPSG:3031").rio.reproject_match(like, Resampling.bilinear).values
    if g.dtype.kind != "i":
        raise RuntimeError("BedMachine's geoid is not stored in whole metres any more: this correction does not apply")
    return g.astype(float)


def spline(px, py, v, x, y, step=4):
    """Thin-plate spline through the nodes of a firn model, on the grid."""
    Y, X = np.meshgrid(y[::step], x[::step], indexing="ij")
    f = RBFInterpolator(np.c_[px, py] / 1e4, v, kernel="thin_plate_spline", neighbors=40)(np.c_[X.ravel(), Y.ravel()] / 1e4).reshape(X.shape)
    return RegularGridInterpolator((y[::step][::-1], x[::step]), f[::-1], bounds_error=False, fill_value=None)(tuple(np.meshgrid(y, x, indexing="ij")))


def firn_field(name, x, y, old, years=(2009, 2024)):
    """Firn air content (m) on the grid."""
    if name == "bedmachine":
        return old
    if name == "bedmachine10":
        return gaussian_filter(old, 10e3 / abs(float(x[1] - x[0])))
    if name == "imau":
        with xr.open_dataset(FIRN / "imau-fdm-v1.2A" / "FDMv12A_FirnAir_ANT27_1979-2023_detrended.nc") as d:
            px, py = Transformer.from_crs(4326, 3031, always_xy=True).transform(d.lon.values, d.lat.values)
            near = (px > x.min() - 12e4) & (px < x.max() + 12e4) & (py > y.min() - 12e4) & (py < y.max() + 12e4)
            j, i = np.nonzero(near)
            win = dict(rlat=slice(j.min(), j.max() + 1), rlon=slice(i.min(), i.max() + 1))
            t = d.time.values
            v = d.FirnAir.isel(time=(t >= years[0]) & (t < years[1]), **win).values.mean(0)
            px, py = (q[win["rlat"], win["rlon"]] for q in (px, py))
    elif name == "gemb":
        with xr.open_dataset(FIRN / "gemb-v1.5" / "GEMB_Antarctica_FAC_1979_2025_mesh_10km_v1_5.nc") as d:
            d = d.sel(x=slice(x.min() - 6e4, x.max() + 6e4), y=slice(y.min() - 6e4, y.max() + 6e4))
            t = d.time.values
            v = d.centered_FAC.values + d.dFAC.isel(time=(t >= years[0]) & (t < years[1])).mean("time").values
            px, py = np.meshgrid(d.x.values, d.y.values)
    else:
        raise ValueError(name)
    ok = np.isfinite(v)
    return spline(px[ok], py[ok], v[ok], x, y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shelf", required=True)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--firn", choices=("bedmachine", "bedmachine10", "imau", "gemb"), default="imau")
    ap.add_argument("--keep-geoid", action="store_true", help="leave BedMachine's whole metres in (to see what they do)")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    P = config.paths(a.shelf)
    new, out = a.graph.with_name(f"{a.graph.name}_{a.label}"), a.package.with_name(f"{a.package.stem}_{a.label}.npz")
    if new.exists() or out.exists():
        raise SystemExit(f"{new.name} or {out.name} exists")

    pix = dict(np.load(a.graph / "pixels.npz"))
    x, y = pix["x"], pix["y"]
    off = bedmachine_geoid(x, y) - egm2008(x, y, P.processed / f"{a.shelf}_geoid_egm2008_{abs(x[1] - x[0]):.0f}m.tif")   # to add to the heights
    if a.keep_geoid:
        off[:] = 0.0
    pix["z_ref"] = (pix["z_ref"] + off.ravel()[pix["flat_index"]]).astype(pix["z_ref"].dtype)
    radar = pd.read_parquet(a.graph / "nodes.parquet", columns=["source"]).source.to_numpy() == "radar"
    new.mkdir()
    for f in a.graph.iterdir():
        if f.name != "pixels.npz" and not (f.name == "observations.npz" and radar.any()):
            (new / f.name).symlink_to(f.resolve())
    np.savez(new / "pixels.npz", **pix)

    k = dict(np.load(a.package))
    r = float(k["rho_w"] / (k["rho_w"] - k["rho_i"]))
    r0, r1, c0, c1 = k["window"]
    if not (np.allclose(k["x"], x[c0:c1]) and np.allclose(k["y"], y[r0:r1])):
        raise SystemExit("the package is not a window of the graph's grid")
    old, geo = k["firn"], off[r0:r1, c0:c1]
    k["firn"] = firn_field(a.firn, k["x"], k["y"], old)
    dH = r * (geo - (k["firn"] - old))
    k["H_obs"] = k["H_obs"] + dH.astype(np.float32)[None]
    np.savez(out, **k)
    if radar.any():                                           # a sounder's thickness stands in the graph as a height, H/r + (1 - c/r) d: it knows neither the geoid's steps nor the old firn
        o = dict(np.load(a.graph / "observations.npz"))
        m = radar[o["node"]]
        cell = pix["flat_index"][o["pixel"][m]]
        i, j = cell // x.size - r0, cell % x.size - c0
        ok = (i >= 0) & (i < r1 - r0) & (j >= 0) & (j < c1 - c0)
        firn = np.zeros(cell.size)
        firn[ok] = (k["firn"] - old)[i[ok], j[ok]]
        o["value"][m] += (np.nan_to_num(firn) * (1 - 1 / N_ICE / r) - off.ravel()[cell]).astype(o["value"].dtype)
        np.savez(new / "observations.npz", **o)
        print(f"{m.sum()} radar heights keep their thickness")
    d = k["domain"].astype(bool)
    q = lambda v: "/".join(f"{p:.2f}" for p in np.percentile(v[d], (5, 50, 95)))  # noqa: E731
    print(f"over the floating ice, 5/50/95 %: heights {q(geo)} m, firn air {q(old)} -> {q(k['firn'])} m, thickness {q(dH)} m\nwrote {new}\nwrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
