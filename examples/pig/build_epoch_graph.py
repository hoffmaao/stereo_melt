"""PIG: strips and altimetry passes as nodes of one epoch graph (``stereo_melt.graph``).

The pre-tilt stack (stage 5a-5c applied) is rebuilt exactly from a tilt run's
outputs -- the tilt-corrected stack plus its saved per-epoch planes -- so no
stage-5 recomputation is needed; the static-control mask is rebuilt from it with
the same library calls ``pig.tilt_fit`` makes.

``--mode tilt``  the canon tilt problem (static-control domain, strips only, the
                 saved per-epoch Ez and plane flags) through ``graph.adjust``,
                 checked against the saved canon parameters.
``--mode alt``   strips plus altimetry passes over the full ice domain: strips keep
                 their planes and Ez by alignment control; ICESat-2 passes (``is2``
                 over the shelf, ``is2grid`` over the whole grid) and IceBridge ATM /
                 LVIS flights are offset-only anchors (0.1 m); CryoSat-2 swath
                 (``eolis``) and POCA (``ctempo``, CryoTEMPO Land Ice) passes are
                 offset-only around one shared bias each; IRLS scale per source.
                 ``--alt-sources`` picks which.
``--radar``      (alt mode) adds the Open Polar Radar picks on fully floating ice as
                 thickness observations: one node per radar segment (offset-only,
                 10 m of thickness) inside a bias per campaign (30 m), the firn air
                 content = BedMachine's plus a 5 km correction field (3 m, neighbours
                 1.5 m) the solve estimates; flotation with r = rho_w/(rho_w - rho_i)
                 and the sounder keeping 1/n of the firn air column.
``--corrected-tag``  the tilt-corrected stack to invert with ``--tag``'s planes (e.g.
                 the re-timed-tide stack, which differs from canon only on the shelf,
                 where the static-domain planes are not fitted).

Each run writes the graph (``graph.json``, ``nodes.parquet``, ``observations.npz``,
``pixels.npz``; readable without this package) and the solution (``solution_nodes.parquet``,
``solution_groups.parquet``, ``solution_pixels.nc``, ``summary.json``) to
``processed/pig_epoch_graph_250m_<tag>_<mode>/``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && OMP_NUM_THREADS=8 nohup $PY -u -m pig.build_epoch_graph --mode tilt \\
        > pig/logs/epoch_graph_tilt.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, f"{_REPO}/examples")
sys.path.insert(0, f"{_REPO}/src")
os.environ.setdefault("PIG_VELOCITY", "fused")
os.environ.pop("PIG_ALT_STACKS", None)            # the strips are read alone; passes are added here

from stereo_melt import envsetup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from pig import config  # noqa: E402
from pig.compare_radar_thickness import N_ICE, R  # noqa: E402
from stereo_melt.graph import EpochGraph, GridField, NodeModel, adjust, node_models_table  # noqa: E402

TAG = "is2ctempo_sheltilt_qcey"
W = f"{config.START_TIME}_{config.END_TIME}"

# altimetry node models (strips: plane, Ex/Ey from config, Ez per strip from the tilt run)
ALT_MODELS = {
    "is2": NodeModel(plane=False, ez=0.1, obs_sigma=0.3),
    "is2grid": NodeModel(plane=False, ez=0.1, obs_sigma=0.3),          # ICESat-2 over the whole grid
    "eolis": NodeModel(plane=False, ez=1.5, obs_sigma=1.0, group="cryosat2_swath", group_sigma=10.0),
    "ctempo": NodeModel(plane=False, ez=1.5, obs_sigma=1.0, group="cryosat2_poca", group_sigma=10.0),
    "atm": NodeModel(plane=False, ez=0.1, obs_sigma=0.3),
    "lvis": NodeModel(plane=False, ez=0.1, obs_sigma=0.3),
}
# radar thickness nodes, in surface metres (thickness / R): segment bias 10 m, campaign bias 30 m, cell misfit 40 m
RADAR_MODEL = NodeModel(plane=False, ez=10.0 / R, obs_sigma=40.0 / R, group_sigma=30.0 / R)
FIRN_FIELD = {"spacing": 5000.0, "sigma": 3.0, "smooth_sigma": 1.5}

RES = 250                       # grid resolution (m) in file names; --res sets it


def pre_tilt_inputs(tag: str, corrected_tag: str | None = None):
    """Pre-tilt stack, saved tilt params and the rebuilt static-control mask of a tilt run.

    ``corrected_tag``: invert this tilt-corrected stack with ``tag``'s planes instead of ``tag``'s own.
    """
    from stereo_melt.coregister.tilt import build_static_area_polygon_mask, build_static_control_mask
    from stereo_melt.stack import load_stack
    corr = load_stack(config.PROCESSED_DIR / f"pig_stack_{RES}m_{corrected_tag or tag}_tilt_corrected_{W}.nc").load()
    params = xr.open_dataset(config.PROCESSED_DIR / f"pig_tilt_params_{RES}m_{tag}_{W}.nc").load()
    if not np.array_equal(corr.time.values, params.time.values):
        raise ValueError("tilt-corrected stack and tilt params disagree on epochs")
    X, Y = np.meshgrid(corr.x.values, corr.y.values)
    data = corr.values.astype(float)
    fit = params.fit_xy.values
    for k in range(data.shape[0]):                        # stack_corrected = stack - plane: invert it
        plane = params.tilt_dz.values[k] + (params.tilt_dx.values[k] * (X - params.xref.values[k])
                                            + params.tilt_dy.values[k] * (Y - params.yref.values[k])
                                            if fit[k] else 0.0)
        data[k] = data[k] + plane
    pre = corr.copy(data=data)
    polygon = build_static_area_polygon_mask(pre, config.BEDMACHINE_NC)
    control = build_static_control_mask(pre, shapefile_mask=polygon)
    print(f"  pre-tilt stack {dict(pre.sizes)}; static control {int(np.asarray(control).sum())} px", flush=True)
    return pre, params, np.asarray(control, bool)


def compare_with_tilt(sol, graph, params) -> dict:
    """Graph answer vs the saved tilt answer, after the tilt fit's post-solve gauge move."""
    dz = sol.nodes["dz"].to_numpy()
    m = float(dz.mean())
    pf = sol.pixel_fields(graph)
    sup = pf.obs_support.values
    d = {
        "max_abs_d_dz_m": float(np.max(np.abs((dz - m) - params.tilt_dz.values))),
        "rms_d_dz_m": float(np.sqrt(np.mean(((dz - m) - params.tilt_dz.values) ** 2))),
        "max_abs_d_dx": float(np.max(np.abs(sol.nodes["dx"].to_numpy() - params.tilt_dx.values))),
        "max_abs_d_dy": float(np.max(np.abs(sol.nodes["dy"].to_numpy() - params.tilt_dy.values))),
        "max_abs_d_intercept_m": float(np.nanmax(np.abs((pf.intercept.values + m - params.intercept.values)[sup]))),
        "max_abs_d_dhdt_m_per_yr": float(np.nanmax(np.abs((pf.trend_per_day.values - params.dhdt.values)[sup])))
        * 365.25,
        "rms_tilt_dz_m": float(np.sqrt(np.mean(params.tilt_dz.values ** 2))),
    }
    print("  vs the saved tilt fit: " + ", ".join(f"{k} {v:.3g}" for k, v in d.items()), flush=True)
    return d


CONTROL_FLOOR = {"dz": 0.1, "dx": 2e-7, "dy": 2e-7}       # representativeness of control at the strip


def widen_cross_date_priors(ez, ids, is_strip, stack):
    """Offset priors of cross-date stereo pairs widened by half the tide difference between their two images.

    A strip is dated at the midpoint of its two image times (``stereo_melt.io.strip``); when the images are days
    apart the shelf sat at two different tides and the DEM carries some blend of them, so after the tide correction
    at the midpoint a datum error of up to half the difference remains over floating ice. CATS2008 is evaluated
    at the two times at the centre of the floating domain (the tide is nearly uniform over the shelf), and
    ``ez`` becomes ``sqrt(ez^2 + (|dtide| / 2)^2)``.
    """
    from stereo_melt.corrections.tides import apply_tidal_correction_drift
    from stereo_melt.io.strip import strip_image_times
    from pig.run_melt import load_floating_mask
    fl = np.asarray(load_floating_mask(stack), bool)
    X, Y = np.meshgrid(stack.x.values.astype(float), stack.y.values.astype(float))
    x0, y0 = float(X[fl].mean()), float(Y[fl].mean())
    idx = np.flatnonzero(is_strip)
    t1, t2 = zip(*[strip_image_times(ids[i], config.STRIPS_DIR) for i in idx])
    t = np.array(list(t1) + list(t2), dtype="datetime64[s]")
    h = apply_tidal_correction_drift(np.full(t.size, x0), np.full(t.size, y0), t,
                                     model=config.TIDE_MODEL, model_directory=config.TIDE_MODEL_DIR)
    add = 0.5 * np.abs(h[: idx.size] - h[idx.size:])
    add = np.where(np.isfinite(add), add, 0.0)
    ez = np.array(ez, float)
    ez[idx] = np.hypot(ez[idx], add)
    sep_h = (t[idx.size:] - t[: idx.size]) / np.timedelta64(1, "h")
    cross = sep_h > 1.0
    print(f"  cross-date prior: {int(cross.sum())}/{idx.size} strips with images > 1 h apart; offset prior widened "
          f"by median {np.median(add[cross]):.2f} m (p90 {np.percentile(add[cross], 90):.2f} m)", flush=True)
    return ez


def apply_control_prior(graph) -> None:
    """Centre strip priors on the control-residual planes (plane moved to the node's centroid)."""
    rp = pd.read_csv(config.RESULTS_DIR / "pig_strip_residual_planes_250m_is2ctempo_sheltilt.csv").set_index("dem_id")
    n = graph.nodes
    r = rp.reindex(n["dem_id"].astype(str))
    ok = (r["n"].to_numpy() >= 100) & (r["sd"].to_numpy() < 5) & np.isfinite(r["offset"].to_numpy()) \
        & (n["n_obs"].to_numpy() > 0)
    ddx = n["xbar"].to_numpy() - r["xc"].to_numpy()
    ddy = n["ybar"].to_numpy() - r["yc"].to_numpy()
    off = r["offset"].to_numpy() + r["ax"].to_numpy() * ddx + r["ay"].to_numpy() * ddy
    # moving the plane from the control centroid (where offset and slopes are uncorrelated) to the
    # node centroid carries the slope errors into the offset: se^2 = se_o^2 + (se_ax dx)^2 + (se_ay dy)^2
    se_off = np.sqrt(r["se_offset"].to_numpy() ** 2 + (r["se_ax"].to_numpy() * ddx) ** 2
                     + (r["se_ay"].to_numpy() * ddy) ** 2)
    n.loc[ok, "dz0"] = off[ok]
    n.loc[ok, "ez"] = np.hypot(se_off[ok], CONTROL_FLOOR["dz"])
    fit = ok & n["fit_xy"].to_numpy()
    n.loc[fit, "dx0"] = r["ax"].to_numpy()[fit]
    n.loc[fit, "dy0"] = r["ay"].to_numpy()[fit]
    n.loc[fit, "ex"] = np.hypot(r["se_ax"].to_numpy()[fit], CONTROL_FLOOR["dx"])
    n.loc[fit, "ey"] = np.hypot(r["se_ay"].to_numpy()[fit], CONTROL_FLOOR["dy"])
    print(f"  control-residual priors on {int(ok.sum())}/{len(n)} strips ({int(fit.sum())} with planes); "
          f"offset prior median {np.median(n.loc[ok, 'ez']):.2f} m", flush=True)


def write_corrected_stack(stack, nodes, labels, tag: str, label: str, gauge: bool = True, rejected=None) -> None:
    """The strips with the graph's datums removed, as a tilt-corrected stack tag (+ min-extent link).

    ``gauge``: move the common gauge (mean strip offset) out first, as the tilt fit does, so
    the stack keeps the input elevations on average -- right for strips alone (tilt mode),
    wrong when altimetry anchors set the level (alt mode). ``rejected``: ``(epoch, flat
    pixel)`` index arrays of observations the IRLS gave zero weight; blanked in the output,
    whose tag then ends ``_maskrej``.
    """
    from stereo_melt.stack import save_stack
    strips = np.flatnonzero(labels == "strip")
    st = stack.isel(time=strips)
    n = nodes.iloc[strips].reset_index(drop=True)
    if gauge:
        n = n.assign(dz=n["dz"] - n["dz"].mean())
    X, Y = np.meshgrid(st.x.values, st.y.values)
    data = st.values.astype(float, copy=True)
    for k in range(len(n)):
        r = n.iloc[k]
        data[k] -= r["dz"] + r["group_bias"] + r["dx"] * (X - r["xbar"]) + r["dy"] * (Y - r["ybar"])
    suffix = ""
    if rejected is not None:
        ek, flat = rejected
        keep = np.isin(ek, strips)
        local = np.searchsorted(strips, ek[keep])
        data.reshape(len(strips), -1)[local, flat[keep]] = np.nan
        print(f"  blanked {int(keep.sum())} IRLS-rejected strip cells "
              f"({keep.sum() / max(np.isfinite(data).sum() + keep.sum(), 1) * 100:.1f} % of the strips' cells)",
              flush=True)
        suffix = "_maskrej"
    corr = st.copy(data=data)
    corr.attrs["corrections"] = (str(corr.attrs.get("corrections", "")) + f"; epoch-graph datums ({label})"
                                 + ("; IRLS-rejected cells blanked" if suffix else ""))
    new_tag = f"{tag}_graph_{label}{suffix}"
    f = config.PROCESSED_DIR / f"pig_stack_{RES}m_{new_tag}_tilt_corrected_{W}.nc"
    save_stack(corr, f)
    link = config.PROCESSED_DIR / f"pig_min_extent_{RES}m_{new_tag}_{W}.nc"
    own = config.PROCESSED_DIR / f"pig_min_extent_{RES}m_{tag}_{W}.nc"
    if not link.exists():                                   # calving geometry: the tag's own mask, else canon's
        os.symlink(own if own.exists() else config.PROCESSED_DIR / f"pig_min_extent_{RES}m_{TAG}_{W}.nc", link)
    print(f"  wrote {f.name} (tag {new_tag})", flush=True)


def compare_with_control(sol, params) -> dict:
    """Strip offsets vs the independent control-residual offsets (aligned DEM minus pc_align control).

    The control residual measures a strip's datum error without the tilt fit; a solver whose
    offsets track it is fixing real datum error, one whose offsets do not is fitting model error.
    """
    f = config.RESULTS_DIR / "pig_strip_residual_planes_250m_is2ctempo_sheltilt.csv"
    if not f.exists():
        return {}
    rp = pd.read_csv(f).set_index("dem_id")
    ids = params.dem_id.values.astype(str)
    nodes = sol.nodes.set_index("dem_id").reindex(ids)
    gdz = nodes["dz"].to_numpy() - np.nanmean(nodes["dz"].to_numpy())
    cdz = params.tilt_dz.values
    off = rp.reindex(ids)["offset"].to_numpy()
    ok = np.isfinite(off) & np.isfinite(gdz) & (rp.reindex(ids)["n"].to_numpy() >= 100) & (rp.reindex(ids)["sd"].to_numpy() < 5)
    d = {"n_strips": int(ok.sum()),
         "graph_corr": float(np.corrcoef(gdz[ok], off[ok])[0, 1]),
         "graph_rms_diff_m": float(np.sqrt(np.mean((gdz[ok] - off[ok]) ** 2))),
         "graph_rms_dz_m": float(np.sqrt(np.mean(gdz[ok] ** 2))),
         "canon_corr": float(np.corrcoef(cdz[ok], off[ok])[0, 1]),
         "canon_rms_diff_m": float(np.sqrt(np.mean((cdz[ok] - off[ok]) ** 2))),
         "control_residual_rms_m": float(np.sqrt(np.mean(off[ok] ** 2)))}
    print("  strip offsets vs control-residual offsets: " + ", ".join(f"{k} {v:.3g}" for k, v in d.items()),
          flush=True)
    return d


def altimetry_epochs(pre: xr.DataArray, tag: str, sources):
    """Every pass of the given altimetry sources in the window, raw (the graph estimates their offsets)."""
    from pig.run_melt import load_basin_stack_file
    from stereo_melt import altimetry_stack as alt
    parts = []
    for src in sources:
        files = sorted(config.PROCESSED_DIR.glob(f"pig_altstack_{RES}m_{tag}_{src}_[0-9]*.nc"))
        a = xr.concat([load_basin_stack_file(f) for f in files], dim="time").sortby("time")
        a = a.sel(time=slice(np.datetime64(config.START_TIME), np.datetime64(config.END_TIME)))
        _, uniq = np.unique(a.dem_id.values, return_index=True)
        a = a.isel(time=np.sort(uniq))
        a.attrs["source"] = src
        parts.append(a)
        print(f"  {src}: {a.sizes['time']} passes from {len(files)} file(s)", flush=True)
    merged = alt.merge_epochs(pre, *parts)                 # strips keep their source_variant labels
    return merged


def radar_points(stack: xr.DataArray, floating: np.ndarray) -> pd.DataFrame:
    """OPR picks on fully floating ice in the solve's floating domain; node = radar segment, group = campaign."""
    from stereo_melt import altimetry_stack as alt
    p = pd.read_parquet(config.DATA_DIR / "OPR" / "pig_shelf_picks.parquet")
    p = p[(p.time >= pd.Timestamp(config.START_TIME)) & (p.time < pd.Timestamp(config.END_TIME))]
    gx, gy = stack.x.values, stack.y.values
    fw = alt.floating_weight_at(p.x.to_numpy(), p.y.to_numpy(), gx, gy, config.BEDMACHINE_NC)
    col = np.rint((p.x.to_numpy() - gx[0]) / (gx[1] - gx[0])).astype(int)
    row = np.rint((p.y.to_numpy() - gy[0]) / (gy[1] - gy[0])).astype(int)
    on = (col >= 0) & (col < gx.size) & (row >= 0) & (row < gy.size)
    inside = on & floating[np.clip(row, 0, gy.size - 1), np.clip(col, 0, gx.size - 1)]
    p = p[(fw >= 0.999) & inside].copy()
    p["node"] = "radar_" + p.frame.astype(str).str.slice(0, 10)
    p["campaign"] = "radar_" + p.collection.astype(str)
    print(f"  radar: {len(p)} picks on fully floating ice in the domain, {p.node.nunique()} segments, "
          f"{p.campaign.nunique()} campaigns", flush=True)
    return p


def add_radar(graph, stack: xr.DataArray, floating: np.ndarray):
    """Radar thickness nodes, the BedMachine firn prior and its correction field."""
    from stereo_melt.io.bedmachine import load_firn_on_grid
    firn = np.asarray(load_firn_on_grid(stack.isel(time=0), config.BEDMACHINE_NC).values, float)
    X, Y = np.meshgrid(stack.x.values, stack.y.values)
    field = GridField.covering("firn", X[floating], Y[floating], **FIRN_FIELD)
    info = graph.add_thickness(radar_points(stack, floating), model=RADAR_MODEL, source="radar", rho_ratio=R,
                               firn_in_thickness=1.0 / N_ICE, node="node", group="campaign", firn_prior=firn,
                               firn_field=field)
    return info, firn


def radar_summary(sol, graph, firn, out: Path) -> dict:
    """Radar biases (thickness metres), the firn correction along the tracks, radar residuals."""
    n = sol.nodes
    rad = (n["source"] == "radar").to_numpy()
    nodes = n[rad].assign(bias_thickness_m=(n["dz"] + n["group_bias"])[rad] * n["unit_scale"][rad],
                          campaign=[graph.groups["name"].iloc[g] for g in n["group"][rad]])
    nodes[["dem_id", "campaign", "time", "n_obs", "bias_thickness_m", "weight_frac_kept"]].to_csv(
        out / "radar_nodes.csv", index=False)
    corr = sol.field_grid(graph, "firn")
    xr.Dataset({"firn_correction": corr, "firn_prior": (("y", "x"), firn),
                "firn": corr + xr.DataArray(firn, dims=("y", "x"), coords=corr.coords)}).to_netcdf(
        out / "solution_firn.nc")
    obs = np.isin(graph.obs_node, np.flatnonzero(rad))
    pix = graph.pix_flat[np.unique(graph.obs_pix[obs])]
    c = corr.values.ravel()[pix]
    res = sol.residuals[obs] * R
    d = {"radar_nodes": int(rad.sum()), "radar_cells": int(obs.sum()),
         "campaign_bias_thickness_m": {g: float(b * R) for g, b in zip(sol.groups["name"], sol.groups["bias"])
                                       if str(g).startswith("radar_")},
         "segment_bias_thickness_m_median_by_campaign": nodes.groupby("campaign")["bias_thickness_m"].median().to_dict(),
         "firn_correction_on_tracks_m": {"median": float(np.median(c)), "p05": float(np.percentile(c, 5)),
                                         "p95": float(np.percentile(c, 95))},
         "firn_prior_on_tracks_median_m": float(np.median(firn.ravel()[pix])),
         "radar_residual_thickness_m": {"median": float(np.median(res)),
                                        "nmad": float(1.4826 * np.median(np.abs(res - np.median(res)))),
                                        "rejected_frac": float(np.mean(sol.weights[obs] == 0))}}
    print("  radar: " + json.dumps(d, default=str), flush=True)
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("tilt", "alt"), default="tilt")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--irls", type=int, default=8)
    ap.add_argument("--pcg-rtol", type=float, default=1e-10)
    ap.add_argument("--edges", action="store_true", help="also write strip-strip and strip-pass edges")
    ap.add_argument("--basis", choices=("linear", "hat"), default="linear",
                    help="per-pixel time basis: the tilt fit's line, or piecewise-linear knots")
    ap.add_argument("--knot-years", type=float, default=2.0)
    ap.add_argument("--curv-sigma", type=float, default=2.0, help="prior std of a knot second difference (m)")
    ap.add_argument("--value-sigma", type=float, default=100.0,
                    help="prior std of a knot value about the pixel's median (m); 10 flattened the shelf's trend")
    ap.add_argument("--from-raw", action="store_true",
                    help="build the pre-tilt stack from the raw stack pig_stack_250m_<tag> with pig.tilt_fit's "
                         "stage 5a-5c and inputs (no tilt run needed; ~45 min of tides)")
    ap.add_argument("--write-stack", action="store_true",
                    help="write the strips with the graph's datums removed as a stack tag "
                         "(pig_stack_250m_<tag>_graph_<label>_tilt_corrected_*) the melt drivers can read")
    ap.add_argument("--from-solution", action="store_true",
                    help="skip the solve: reuse the saved solution of this label (with --write-stack)")
    ap.add_argument("--control-prior", action="store_true",
                    help="centre each strip's datum prior on its control-residual plane (aligned DEM minus its "
                         "pc_align control) with that plane's standard errors, instead of on zero")
    ap.add_argument("--alt-sources", default="is2,eolis", help="alt mode: altimetry sources (of is2, eolis, atm)")
    ap.add_argument("--radar", action="store_true", help="alt mode: add the OPR radar thickness picks")
    ap.add_argument("--corrected-tag", default=None,
                    help="invert this tilt-corrected stack with --tag's planes (default --tag's own)")
    ap.add_argument("--replane", action="store_true",
                    help="alt mode: decide strip planes on the full-domain footprint (the tilt driver's 10 km "
                         "gate) instead of inheriting the static-domain tilt's offset-only flags")
    ap.add_argument("--mask-rejected", action="store_true",
                    help="with --write-stack: blank the strip cells the IRLS rejected (tag suffix _maskrej)")
    ap.add_argument("--cross-date-prior", action="store_true",
                    help="widen the offset prior of cross-date stereo pairs by half the CATS2008 tide difference "
                         "between their two images (the part no single acquisition time removes); label suffix _xdate")
    ap.add_argument("--nocorr-ez", type=float, default=5.0, help="offset prior of no-control strips (m)")
    ap.add_argument("--nocorr-exy", type=float, default=1e-4, help="slope prior of no-control strips (m/m)")
    ap.add_argument("--res", type=int, default=250, help="grid resolution (m) in the stack/graph file names")
    args = ap.parse_args()
    global RES
    RES = args.res
    t0 = time.time()
    sources = [s for s in args.alt_sources.split(",") if s]
    if args.mode == "tilt" and (args.radar or args.alt_sources != "is2,eolis" or args.replane):
        raise SystemExit("--radar / --alt-sources / --replane need --mode alt")
    unknown = sorted(set(sources) - set(ALT_MODELS))
    if unknown:
        raise SystemExit(f"unknown altimetry source(s) {unknown}")
    label = (args.mode + ("_" + "_".join(sources) if args.mode == "alt" else "") + ("_radar" if args.radar else "")
             + ("" if args.basis == "linear" else f"_hat{args.knot_years:g}y_c{args.curv_sigma:g}"
                + ("" if args.value_sigma == 10.0 else f"_v{args.value_sigma:g}"))
             + ("_ctlprior" if args.control_prior else "") + ("_replane" if args.replane else "")
             + ("_xdate" if args.cross_date_prior else ""))
    tag = args.corrected_tag or args.tag
    out = config.PROCESSED_DIR / f"pig_epoch_graph_{RES}m_{tag}_{label}"
    if args.from_raw:
        from pig.tilt_fit import prepare_tilt_inputs
        inp = prepare_tilt_inputs(f"pig_stack_{RES}m_{args.tag}")
        pre, control, params = inp["stack"], np.asarray(inp["control"], bool), None
        ids0 = pre.dem_id.values.astype(str)
        ez_strip = dict(zip(ids0, np.asarray(inp["Ez"], float)))
        oo = inp["offset_only"] if inp["offset_only"] is not None else np.zeros(len(ids0), bool)
        flat_strip = dict(zip(ids0, np.asarray(oo, bool)))
        min_width = 10000.0                                  # the tilt driver's gate
    else:
        pre, params, control = pre_tilt_inputs(args.tag, args.corrected_tag)
        ez_strip = dict(zip(pre.dem_id.values.astype(str), params.Ez_per_epoch.values))
        flat_strip = dict(zip(pre.dem_id.values.astype(str), ~params.fit_xy.values))
        min_width = 0.0                                      # the saved plane flags already encode it
    strip_model = NodeModel(plane=True, ex=config.TILT_EX, ey=config.TILT_EY)

    if args.mode == "tilt":
        stack, labels = pre, np.full(pre.sizes["time"], "strip")
        models = {"strip": strip_model}
        domain = control
        scale_by = None
    else:
        from pig.run_melt import apply_min_extent, load_floating_mask
        stack = altimetry_epochs(pre, args.tag, sources)
        sv = stack.source_variant.values.astype(str)
        labels = np.where(np.isin(sv, sources), sv, "strip")
        models = {"strip": strip_model, **{s: ALT_MODELS[s] for s in sources}}
        floating = np.asarray(apply_min_extent(load_floating_mask(stack), f"_{RES}m_{args.tag}",
                                               str(config.START_TIME), str(config.END_TIME)), bool)
        domain = control | floating
        scale_by = "source"
    ids = stack.dem_id.values.astype(str)
    ez = np.array([ez_strip.get(i, models[lab].ez) for i, lab in zip(ids, labels)])
    ex = np.array([models[lab].ex for lab in labels])
    ey = np.array([models[lab].ey for lab in labels])
    sv = stack["source_variant"].values.astype(str) if "source_variant" in stack.coords else np.full(ids.size, "")
    nocorr = (labels == "strip") & np.char.startswith(sv, "nocorr")
    if nocorr.any():                     # no alignment control: metres of offset, tilts up to ~1e-4
        ez[nocorr], ex[nocorr], ey[nocorr] = args.nocorr_ez, args.nocorr_exy, args.nocorr_exy
        print(f"  {int(nocorr.sum())} no-control strips: offset prior {args.nocorr_ez:g} m, slopes "
              f"{args.nocorr_exy:g}", flush=True)
    if args.cross_date_prior:
        ez = widen_cross_date_priors(ez, ids, labels == "strip", stack)
    flat = np.array([flat_strip.get(i, False) for i in ids])
    if args.replane:                                          # planes from the full-domain footprint
        flat, min_width = None, 10000.0
    print(node_models_table({**models, **({"radar": RADAR_MODEL} if args.radar else {})}).to_string(index=False),
          flush=True)
    basis, precision = None, None
    if args.basis == "hat":
        from stereo_melt.graph import hat_basis
        basis, precision = hat_basis(stack.time.values, 365.25 * args.knot_years, args.curv_sigma,
                                     value_sigma=args.value_sigma)
        print(f"  piecewise-linear basis: {len(basis.knots)} knots every {args.knot_years:g} yr, curvature prior "
              f"{args.curv_sigma:g} m", flush=True)
    graph = EpochGraph.from_stack(stack, models=models, source=labels, observation_mask=domain,
                                  min_width=min_width, offset_only=flat, ez=ez, ex=ex, ey=ey, basis=basis)
    if args.control_prior:
        apply_control_prior(graph)
    firn = None
    if args.radar:
        _, firn = add_radar(graph, stack, floating)
    graph.save(out)
    print(f"  wrote graph -> {out} ({time.time() - t0:.0f}s)", flush=True)
    if args.edges:
        strips = np.flatnonzero(labels == "strip")
        e = graph.edges(min_shared=20, nodes=np.concatenate([strips, np.flatnonzero(labels == "is2")]))
        e.to_parquet(out / "edges.parquet")
        print(f"  {len(e)} strip/ICESat-2 edges (>= 20 shared pixels)", flush=True)

    def rejected_cells(weights):
        T = len(labels)
        r = (weights == 0) & (graph.obs_node < T)
        return graph.obs_node[r], graph.pix_flat[graph.obs_pix[r]]

    if args.from_solution:
        nodes = pd.read_parquet(out / "solution_nodes.parquet")
        rej = rejected_cells(np.load(out / "solution_weights.npy")) if args.mask_rejected else None
        write_corrected_stack(stack, nodes, labels, tag, label, gauge=args.mode == "tilt", rejected=rej)
        return 0
    eint, edhdt = (10.0, 1.0) if params is None else (params.attrs.get("Eint", 10.0), params.attrs.get("Edhdt", 1.0))
    sol = adjust(graph, pixel_sigma=(eint, edhdt),
                 pixel_precision=precision, robust=True, robust_max_iter=args.irls, scale_by=scale_by,
                 pcg_rtol=args.pcg_rtol)
    np.save(out / "solution_weights.npy", sol.weights.astype(np.float32))
    if args.write_stack:
        write_corrected_stack(stack, sol.nodes, labels, tag, label, gauge=args.mode == "tilt",
                              rejected=rejected_cells(sol.weights) if args.mask_rejected else None)
    sol.nodes.to_parquet(out / "solution_nodes.parquet")
    sol.groups.to_parquet(out / "solution_groups.parquet")
    sol.pixel_fields(graph).to_netcdf(out / "solution_pixels.nc")
    summary = {"mode": args.mode, "tag": args.tag, "corrected_tag": args.corrected_tag, "graph": repr(graph),
               **{k: v for k, v in sol.info.items() if k != "scales"}, "elapsed_total_s": time.time() - t0}
    strips = labels == "strip"
    T = len(labels)
    dz = sol.nodes["dz"].to_numpy()[:T]
    if params is not None:                                  # a tilt run to compare with
        summary["vs_control_residual"] = compare_with_control(sol, params)
        if args.mode == "tilt" and args.basis == "linear":
            summary["vs_tilt"] = compare_with_tilt(sol, graph, params)
        else:
            tz = params.tilt_dz.values
            summary["strip_dz_change_vs_tilt_rms_m"] = float(np.sqrt(np.mean(
                (dz[strips] - np.mean(dz[strips]) - (tz - tz.mean())) ** 2)))
    if args.radar:
        summary["radar"] = radar_summary(sol, graph, firn, out)
    if args.mode == "alt":
        summary["groups"] = sol.groups.to_dict("records")
        for src in sources:
            s = labels == src
            tot = dz[s] + sol.nodes["group_bias"].to_numpy()[:T][s]
            summary[f"{src}_offset_median_m"] = float(np.median(tot))
            summary[f"{src}_offset_nmad_m"] = float(1.4826 * np.median(np.abs(tot - np.median(tot))))
            summary[f"{src}_kept_frac"] = float(np.nanmean(sol.nodes["weight_frac_kept"].to_numpy()[:T][s]))
        print("  " + json.dumps({k: v for k, v in summary.items() if k not in ("graph",)}, default=str), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {out} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
