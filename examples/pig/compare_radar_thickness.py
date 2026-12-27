"""PIG: radar-sounder thickness vs hydrostatic thickness along OPR tracks on the shelf.

Hydrostatic thickness here is ice-equivalent, ``H = (f - d) * rho_w / (rho_w - rho_i)``
(freeboard ``f``, firn air content ``d``). CReSIS converts two-way time to depth with
ice permittivity throughout, so through a firn column it reads short by
``d (n_i - 1) / n_i = 0.437 d`` (``n_i = 1.775``; refractive index linear in
density): ``H_radar = Z - 0.437 d = H_ie + 0.563 d``, ``Z`` the total column. With a
firn prior ``d_a`` and true ``d_t``::

    H_radar - H_hydro = r (d_a - d_t) + 0.563 d_t,   r = rho_w / (rho_w - rho_i) = 9.42

so the residual is dominated by ``r`` times the firn error, and solving for ``d_t``
calibrates the firn field along every track (``d_t = (r d_a - resid) / (r - 0.563)``).

(A) Freeboard from the radar's own surface pick at the flight time (CATS2008 + IBE at
    the pick times, DTU22 MDT, BedMachine geoid): independent of the DEM stack, but
    the radar's absolute surface carries a per-campaign range offset (x ``r`` here).
(B) Freeboard from the stack's strip nearest in time (within ``--max-days``) at the
    pick's 250 m cell: the DEM chain end to end.
(C) Freeboard from the ATM lidar flown on the same aircraft (ILATM2 nadir block
    nearest the pick, same pass), with the (A) corrections: independent of both the
    radar's range calibration and the DEM stack. ``stack_minus_atm`` (freeboard, (B)
    minus (C)) checks the stack's surface against the lidar.

Picks are kept on fully floating ice (feathered mask weight 1) and summarised by
campaign and by flight.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -u -m pig.compare_radar_thickness [--tag ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, f"{_REPO}/examples")
sys.path.insert(0, f"{_REPO}/src")
os.environ.setdefault("PIG_VELOCITY", "fused")
os.environ.pop("PIG_ALT_STACKS", None)

from stereo_melt import envsetup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from pig import config  # noqa: E402
from stereo_melt import altimetry_stack as alt  # noqa: E402
from stereo_melt.constants import rhoi, rhow  # noqa: E402

N_ICE = 1.775
FIRN_RADAR = (N_ICE - 1.0) / N_ICE           # 0.437: the part of d the radar conversion misses
R = rhow / (rhow - rhoi)
ATM_DIR = config.MAIN_DIR / "data" / "ATM" / "granules"
ATM_NADIR = 0                                # ILATM2 track id of the nadir block
ATM_MAX_DIST_M = 30.0                        # nadir blocks are output every ~55 m along track
ATM_MAX_DT_S = 60.0                          # same pass, not a re-flight of the line


def atm_nadir(days) -> pd.DataFrame:
    """ILATM2 nadir blocks of the given flight days (and the day before, for flights over midnight)."""
    from pyproj import Transformer
    to3031 = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    want = sorted({pd.Timestamp(d) - pd.Timedelta(days=k) for d in days for k in (0, 1)})
    parts = []
    for day in want:
        for f in sorted(ATM_DIR.glob(f"ILATM2_{day:%Y%m%d}_*.csv")):
            a = np.loadtxt(f, delimiter=",", comments="#", ndmin=2)
            if a.size == 0:
                continue
            a = a[a[:, 10] == ATM_NADIR]
            x, y = to3031.transform(a[:, 2], a[:, 1])
            parts.append(pd.DataFrame({"time": day + pd.to_timedelta(a[:, 0], unit="s"), "x": x, "y": y,
                                       "h": a[:, 3]}))
    if not parts:
        return pd.DataFrame(columns=["time", "x", "y", "h"])
    return pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)


def match_atm(picks: pd.DataFrame, atm: pd.DataFrame, k: int = 8):
    """Nearest ATM nadir block to each pick within ``ATM_MAX_DIST_M`` and ``ATM_MAX_DT_S`` (same pass)."""
    from scipy.spatial import cKDTree
    h = np.full(len(picks), np.nan)
    dt = np.full(len(picks), np.nan)
    dist = np.full(len(picks), np.nan)
    if atm.empty:
        return h, dt, dist
    tree = cKDTree(np.c_[atm.x.to_numpy(), atm.y.to_numpy()])
    d, j = tree.query(np.c_[picks.x.to_numpy(), picks.y.to_numpy()], k=k, distance_upper_bound=ATM_MAX_DIST_M)
    t_a = atm.time.values.astype("datetime64[ms]").astype(float) / 1e3
    t_p = picks.time.values.astype("datetime64[ms]").astype(float) / 1e3
    found = np.isfinite(d)
    jj = np.where(found, j, 0)
    lag = np.where(found, t_a[jj] - t_p[:, None], np.inf)
    ok = found & (np.abs(lag) <= ATM_MAX_DT_S)
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), -1)  # k-NN is distance-sorted: first ok = nearest
    hit = first >= 0
    rows = np.flatnonzero(hit)
    h[rows] = atm.h.to_numpy()[jj[rows, first[rows]]]
    dt[rows] = lag[rows, first[rows]]
    dist[rows] = d[rows, first[rows]]
    return h, dt, dist


def static_fields(template: xr.DataArray):
    """-(geoid + MDT) and firn air content on the stack grid (the stage-5b/5c fields)."""
    from stereo_melt.io.bedmachine import load_firn_on_grid
    from stereo_melt.pipeline import apply_geoid_to_stack, apply_mdt_to_stack
    zero = xr.zeros_like(template.isel(time=[0]), dtype=float)
    z = apply_mdt_to_stack(zero, mdt_path=config.DTU22_MDT_XYZ, bedmachine_mask_path=config.BEDMACHINE_NC)
    z = apply_geoid_to_stack(z, bedmachine_path=config.BEDMACHINE_NC)
    firn = load_firn_on_grid(template, config.BEDMACHINE_NC)
    return z.isel(time=0).values, np.asarray(firn.values if hasattr(firn, "values") else firn, float)


def cell_index(x, y, gx, gy):
    col = np.round((x - gx[0]) / (gx[1] - gx[0])).astype(int)
    row = np.round((y - gy[0]) / (gy[1] - gy[0])).astype(int)
    ok = (col >= 0) & (col < gx.size) & (row >= 0) & (row < gy.size)
    return row, col, ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="is2ctempo_sheltilt_qcey_graph_tilt_tidetime",
                    help="stack tag for (B); default the exact-tilt + re-timed-tide stack")
    ap.add_argument("--max-days", type=float, default=45.0)
    args = ap.parse_args()
    from pig.run_melt import load_stack
    picks = pd.read_parquet(config.DATA_DIR / "OPR" / "pig_shelf_picks.parquet")
    st = load_stack(f"pig_stack_250m_{args.tag}")
    gx, gy = st.x.values, st.y.values
    fw = alt.floating_weight_at(picks.x.to_numpy(), picks.y.to_numpy(), gx, gy, config.BEDMACHINE_NC)
    picks = picks[fw >= 0.999].reset_index(drop=True)
    print(f"{len(picks)} picks on fully floating ice", flush=True)

    # (A) radar surface -> freeboard at the flight time
    df = picks.rename(columns={"surface": "elevation"}).assign(pass_id=picks.frame.astype("category").cat.codes)
    tide = alt.correct_tide_ibe(df, grid_x=gx, grid_y=gy, bedmachine_path=config.BEDMACHINE_NC,
                                climate_cache_path=config.ERA5_CACHE_NC, tide_model=config.TIDE_MODEL,
                                tide_model_dir=config.TIDE_MODEL_DIR, apply=False, verbose=False)
    neg_geoid_mdt, firn = static_fields(st)
    row, col, ok = cell_index(picks.x.to_numpy(), picks.y.to_numpy(), gx, gy)
    d_a = np.where(ok, firn[np.clip(row, 0, gy.size - 1), np.clip(col, 0, gx.size - 1)], np.nan)
    fb_a = (picks.surface.to_numpy() - tide.tide.to_numpy() - tide.ibe.to_numpy()
            + np.where(ok, neg_geoid_mdt[np.clip(row, 0, gy.size - 1), np.clip(col, 0, gx.size - 1)], np.nan))
    picks["d_prior"] = d_a
    picks["H_hydro_A"] = R * (fb_a - d_a)
    picks["resid_A"] = picks.thickness - picks.H_hydro_A

    # (B) the stack's nearest strip in time, same cell
    t_s = st.time.values.astype("datetime64[s]").astype(float) / 86400.0
    t_p = picks.time.values.astype("datetime64[s]").astype(float) / 86400.0
    vals = st.values
    fb_B = np.full(len(picks), np.nan)
    dt_B = np.full(len(picks), np.nan)
    for i in np.flatnonzero(ok):
        cands = np.flatnonzero(np.abs(t_s - t_p[i]) <= args.max_days)
        if cands.size == 0:
            continue
        v = vals[cands, row[i], col[i]]
        good = np.isfinite(v)
        if not good.any():
            continue
        j = cands[good][np.argmin(np.abs(t_s[cands[good]] - t_p[i]))]
        fb_B[i] = vals[j, row[i], col[i]]
        dt_B[i] = t_s[j] - t_p[i]
    picks["H_hydro_B"] = R * (fb_B - d_a)
    picks["dt_B_days"] = dt_B
    picks["resid_B"] = picks.thickness - picks.H_hydro_B
    picks["d_implied_A"] = (R * d_a - picks.resid_A) / (R - (1 - FIRN_RADAR))

    # (C) ATM lidar on the same aircraft -> freeboard at the flight time
    atm = atm_nadir(picks.time.dt.normalize().unique())
    h_C, picks["atm_dt_s"], picks["atm_dist_m"] = match_atm(picks, atm)
    fb_C = (h_C - tide.tide.to_numpy() - tide.ibe.to_numpy()
            + np.where(ok, neg_geoid_mdt[np.clip(row, 0, gy.size - 1), np.clip(col, 0, gx.size - 1)], np.nan))
    picks["h_atm"] = h_C
    picks["radar_surface_minus_atm"] = picks.surface - h_C
    picks["stack_minus_atm"] = fb_B - fb_C
    picks["H_hydro_C"] = R * (fb_C - d_a)
    picks["resid_C"] = picks.thickness - picks.H_hydro_C
    picks["d_implied_C"] = (R * d_a - picks.resid_C) / (R - (1 - FIRN_RADAR))
    print(f"ATM nadir blocks: {len(atm)}; matched {np.isfinite(h_C).sum()} of {len(picks)} picks "
          f"(<= {ATM_MAX_DIST_M:g} m, <= {ATM_MAX_DT_S:g} s)", flush=True)

    def nmad(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else np.nan

    def med(v):
        v = np.asarray(v, float)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan

    def summarise(g):
        return {"picks": int(len(g)),
                "A_median_m": med(g.resid_A), "A_nmad_m": nmad(g.resid_A),
                "B_picks": int(np.isfinite(g.resid_B).sum()), "B_median_m": med(g.resid_B), "B_nmad_m": nmad(g.resid_B),
                "C_picks": int(np.isfinite(g.resid_C).sum()), "C_median_m": med(g.resid_C), "C_nmad_m": nmad(g.resid_C),
                "atm_dt_median_s": med(g.atm_dt_s),
                "radar_surface_minus_atm_m": med(g.radar_surface_minus_atm),
                "stack_minus_atm_m": med(g.stack_minus_atm), "stack_minus_atm_nmad_m": nmad(g.stack_minus_atm),
                "stack_minus_atm_picks": int(np.isfinite(g.stack_minus_atm).sum()),
                "d_prior_median_m": med(g.d_prior), "d_implied_A_median_m": med(g.d_implied_A),
                "d_implied_C_median_m": med(g.d_implied_C)}

    day = picks.time.dt.strftime("%Y-%m-%d")
    groups = ([("all", picks)] + list(picks.groupby("collection"))
              + [(f"{c[:4]} {d}", g) for (c, d), g in picks.groupby([picks.collection, day])])
    summary = {name: summarise(g) for name, g in groups}
    table = pd.DataFrame(summary).T
    cols = ["picks", "B_picks", "B_median_m", "B_nmad_m", "C_picks", "C_median_m", "C_nmad_m",
            "radar_surface_minus_atm_m", "stack_minus_atm_m", "stack_minus_atm_nmad_m", "d_prior_median_m",
            "d_implied_C_median_m"]
    print("radar thickness minus hydrostatic: (B) stack freeboard within "
          f"{args.max_days:g} d, (C) ATM freeboard; surfaces in m", flush=True)
    print(table[cols].astype(float).round(1).to_string(), flush=True)
    out = config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{args.tag}.parquet"
    picks.to_parquet(out)
    (config.RESULTS_DIR / f"pig_radar_vs_hydrostatic_{args.tag}.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
