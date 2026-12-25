"""Package a shelf for graph_melt's melt solve (``examples/pig/run_trunk.py --package``).

Pine Island's step (``graph_melt/examples/pig/export_pig_inputs.py``) for a registry shelf: ice-equivalent thickness of every epoch of the
graph's stack over the floating ice kept through the window, the shelf's velocity, RACMO surface balance, BedMachine firn::

    $PY -m shelves.export_melt_inputs --shelf thwaites --tag all_graph_alt_eolis_ctempo_lvis_atm_hat1y_c2_v100_replane_vg500 --extent-tag all_corrected

``--extent-tag``: the stack whose minimum extent bounds the shelf (default: ``--tag``). ``--velocity-smooth``: Gaussian width (sd, m) for a
velocity mosaic whose noise would drown the melt (thickness times the divergence of MEaSUREs' phase map carries 4 m/yr of it at 250 m
under 370 m of ice; Pine Island's fused velocity has a 1 km Gaussian in it). Writes ``graph_melt/data/<shelf>_full_<tag>.npz``.
"""
from __future__ import annotations

import stereo_melt.envsetup  # noqa: F401  (PROJ fix before pyproj imports)

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

from shelves import config
from shelves.velocity import measures
from shelves.write_graph_verdicts import VELOCITY
from stereo_melt.constants import rhoi, rhow
from stereo_melt.dynamics.velocity_fusion import harmonic_infill_2d
from stereo_melt.freeboard import freeboard_to_thickness
from stereo_melt.io.bedmachine import load_firn_on_grid
from stereo_melt.stack import load_stack

DATA = Path("/wd2/projects/graph_melt/data")


def decimal_year(t) -> np.ndarray:
    t = pd.DatetimeIndex(np.asarray(t, "datetime64[ns]"))
    y0 = pd.to_datetime(t.year.astype(str) + "-01-01")
    return np.asarray(t.year + (t - y0) / (pd.to_datetime((t.year + 1).astype(str) + "-01-01") - y0), float)


def smoothed(v, sd: float):
    """Gaussian mean (``sd`` in cells, in the plane), the gaps filled from their rims first (Laplace): with Beardmore's gaps moved to where the map
    is complete, thickness times divergence comes out 0.1-0.2 m/yr off in them (rms); left at the loader's 0 they make rings of 28 m/yr."""
    a = np.asarray(v.values, float)
    every = np.ones(a.shape[-2:], bool)
    out = [ndimage.gaussian_filter(harmonic_infill_2d(np.where(f != 0, f, np.nan), every), sd, mode="nearest") for f in a.reshape((-1,) + a.shape[-2:])]
    return v.copy(data=np.reshape(out, a.shape))


def main() -> int:
    ap = config.shelf_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extent-tag", default=None)
    ap.add_argument("--res", type=int, default=250)
    ap.add_argument("--pad", type=int, default=4, help="cells kept around the floating ice")
    ap.add_argument("--min-km2", type=float, default=10.0, help="smaller pieces of floating ice are left out")
    ap.add_argument("--velocity-smooth", type=float, default=0.0, help="Gaussian sd (m) over the velocity, its gaps filled first (0: as it comes)")
    ap.add_argument("--velocity-grow", type=float, nargs=2, default=None, metavar=("SHARE", "MAX"), help="MEaSUREs, smoothed over SHARE of the distance to the edge of the floating ice: at least --velocity-smooth, at most MAX m (shelves.velocity)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    P = config.paths(a.shelf, a.root)
    os.environ["PIG_VELOCITY"] = VELOCITY[P.shelf.velocity]
    os.environ.setdefault("PIG_END_TIME", config.END_TIME)
    import pig.run_melt as rm

    st = load_stack(P.stack(a.tag, a.res)).load()
    ext = xr.open_dataset(P.stack(a.extent_tag or a.tag, a.res, "min_extent")).min_extent_mask.values.astype(bool)
    lab, n = ndimage.label(ext)
    size = ndimage.sum(ext, lab, range(1, n + 1)) * (a.res / 1e3) ** 2
    fl = np.isin(lab, 1 + np.flatnonzero(size >= a.min_km2))
    if not fl.any():
        raise SystemExit(f"no floating ice of {a.min_km2:g} km2 in one piece")
    zy, zx = np.nonzero(fl)
    r0, r1 = max(zy.min() - a.pad, 0), min(zy.max() + a.pad + 1, fl.shape[0])
    c0, c1 = max(zx.min() - a.pad, 0), min(zx.max() + a.pad + 1, fl.shape[1])
    win = dict(y=slice(r0, r1), x=slice(c0, c1))
    vx, vy, source = rm.load_velocity_on_grid(st)
    if a.velocity_grow:
        if VELOCITY[P.shelf.velocity] != VELOCITY["measures"]:
            raise SystemExit("--velocity-grow is for shelves on MEaSUREs' phase map")
        u, v, _ = measures(st.x.values, st.y.values, a.velocity_smooth, *a.velocity_grow)
        vx, vy = (xr.DataArray(f, dims=("y", "x"), coords=dict(y=st.y, x=st.x)) for f in (u, v))
        source += f", smoothed over {a.velocity_smooth:g}-{a.velocity_grow[1]:g} m, {a.velocity_grow[0]:g} of the distance to the edge"
    elif a.velocity_smooth > 0:
        gap = fl & ~((np.asarray(vx.values) != 0) & np.isfinite(vx.values)).reshape((-1,) + fl.shape).all(0)
        print(f"velocity filled in at {int(gap.sum())} of {int(fl.sum())} floating cells", flush=True)
        vx, vy = (smoothed(v, a.velocity_smooth / a.res) for v in (vx, vy))
        source += f", Gaussian of {a.velocity_smooth:g} m"
    a_dot = rm.load_smb_on_grid(st)
    firn = load_firn_on_grid(st, config.recipe.BEDMACHINE_NC)
    h, d = st.where(xr.DataArray(fl, dims=("y", "x"), coords=dict(y=st.y, x=st.x))).isel(**win), firn.isel(**win)
    H = np.asarray(freeboard_to_thickness(h, d=d, rho_w=rhow, rho_i=rhoi).values, np.float32)
    r = H - np.nanmedian(H, axis=0)                                      # noise of the stack: scatter about the median, epoch offsets removed
    r = (r - np.nanmedian(r.reshape(len(r), -1), axis=1)[:, None, None])[np.isfinite(H)]
    nmad = float(1.4826 * np.median(np.abs(r - np.median(r))))
    seen = np.isfinite(H).any(0) & fl[r0:r1, c0:c1]
    if not seen.any():
        raise SystemExit(f"{P.stack(a.tag, a.res).name}: no epoch has a surface height on the floating ice")
    print(f"surface heights on {seen.sum() / fl.sum():.0%} of the floating cells, {np.isfinite(H).sum(0)[fl[r0:r1, c0:c1]].mean():.1f} epochs per cell on average", flush=True)
    vxw, vyw = vx.isel(**win), vy.isel(**win)
    if "time" not in vxw.dims:                                            # one mosaic: the same at every time (run_trunk wants a time axis)
        mid = pd.Timestamp(P.shelf.window[0]) + (pd.Timestamp(P.shelf.window[1]) - pd.Timestamp(P.shelf.window[0])) / 2
        vxw, vyw = (v.expand_dims(time=[mid]) for v in (vxw, vyw))
    out = a.out or DATA / f"{P.shelf.name}_full_{'' if a.res == 250 else f'{a.res}m_'}{a.tag}.npz"
    np.savez(out, H_obs=H, x=h.x.values, y=h.y.values, t_yr=decimal_year(h.time.values), vx=np.asarray(vxw.values, np.float32), vy=np.asarray(vyw.values, np.float32),
             vt_yr=decimal_year(vxw.time.values), a_dot=np.asarray(a_dot.isel(**win).values, np.float32),
             domain=fl[r0:r1, c0:c1], firn=np.asarray(d.values, float), rho_i=float(rhoi), rho_w=float(rhow), sigma_H_nmad=nmad, res_m=float(a.res),
             window=np.array([r0, r1, c0, c1]))
    speed = np.hypot(vx, vy).mean("time").values[fl] if "time" in vx.dims else np.hypot(vx, vy).values[fl]
    q = lambda v: "/".join(f"{p:.0f}" for p in np.nanpercentile(v, (5, 50, 95)))  # noqa: E731
    print(f"{P.shelf.title}: {fl.sum() * (a.res / 1e3) ** 2:.0f} km2 floating in {int((size >= a.min_km2).sum())} pieces, {H.shape[0]} epochs, thickness {q(np.nanmedian(H, 0)[fl[r0:r1, c0:c1]])} m, "
          f"speed {q(speed)} m/yr (5/50/95 %), scatter {nmad:.1f} m, no velocity at {np.mean(~np.isfinite(speed)):.1%}; {source}\nwrote {out} ({out.stat().st_size / 1e9:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
