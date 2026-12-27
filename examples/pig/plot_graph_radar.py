"""PIG: radar thickness in the epoch graph -- firn correction, residuals, radar biases.

Reads a ``pig.build_epoch_graph --mode alt --radar`` run (its saved graph and
solution) and plots

(a) the firn air-content correction the radar calibrates, added to BedMachine's
    firn, with the radar cells;
(b) the radar residuals along the tracks, thickness metres, recomputed from the
    saved solution;
(c) per campaign: the graph's campaign bias, the graph's radar-minus-hydrostatic
    thickness on that campaign's cells (bias + segment offsets - (r - c) x firn
    correction) and the same quantity measured against the ATM lidar flown with
    the radar (``pig.compare_radar_thickness``'s (C), less ``c`` x the prior firn),
    which the graph never saw when the run has no ATM nodes.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.plot_graph_radar --label alt_is2_eolis_atm_radar_hat1y_c2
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

from stereo_melt import envsetup  # noqa: F401,E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from pig import config  # noqa: E402
from pig.compare_radar_thickness import N_ICE, R  # noqa: E402
from pig.plot_accretion_drafts import INK, INK2, SLOT, style  # noqa: E402
from stereo_melt.graph import EpochGraph  # noqa: E402

TAG = "is2ctempo_sheltilt_qcey_tidetime"
PICKS_TAG = "is2ctempo_sheltilt_qcey_graph_tilt_tidetime"
C = 1.0 / N_ICE
KAPPA = 1.0 - C / R


def radar_residuals(g: EpochGraph, out: Path) -> pd.DataFrame:
    """Radar cell residuals (thickness m) and firn correction at each cell, from the saved solution."""
    nodes = pd.read_parquet(out / "solution_nodes.parquet")
    pf = xr.open_dataset(out / "solution_pixels.nc")
    corr = xr.open_dataset(out / "solution_firn.nc")["firn_correction"].values.ravel()
    theta = np.stack([pf[k].values.ravel()[g.pix_flat] - g.z_ref for k in g.basis_names], axis=1)
    rad = np.flatnonzero(nodes["source"].to_numpy() == "radar")
    obs = np.isin(g.obs_node, rad)
    k, p = g.obs_node[obs], g.obs_pix[obs]
    flat = g.pix_flat[p]
    pred = (np.einsum("ij,ij->i", g.basis[k], theta[p]) + nodes["dz"].to_numpy()[k]
            + nodes["group_bias"].to_numpy()[k] - KAPPA * corr[flat])
    nx = g.x.size
    return pd.DataFrame({"x": g.x[flat % nx], "y": g.y[flat // nx], "node": nodes["dem_id"].to_numpy()[k],
                         "resid_m": (g.obs_val[obs] - pred) * R, "firn_corr_m": corr[flat],
                         "offset_m": (nodes["dz"].to_numpy()[k] + nodes["group_bias"].to_numpy()[k]) * R})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="alt_is2_eolis_atm_radar_hat1y_c2")
    ap.add_argument("--tag", default=TAG)
    args = ap.parse_args()
    out = config.PROCESSED_DIR / f"pig_epoch_graph_250m_{args.tag}_{args.label}"
    g = EpochGraph.load(out)
    res = radar_residuals(g, out)
    rn = pd.read_csv(out / "radar_nodes.csv")
    res["campaign"] = res["node"].map(dict(zip(rn["dem_id"], rn["campaign"])))
    groups = pd.read_parquet(out / "solution_groups.parquet")
    firn = xr.open_dataset(out / "solution_firn.nc")

    picks = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{PICKS_TAG}.parquet")
    picks = picks[np.isfinite(picks.resid_C)]
    ref = (picks.resid_C - C * picks.d_prior).groupby("radar_" + picks.collection).median()

    from stereo_melt.altimetry_stack import floating_weight_at
    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.22)
    X, Y = np.meshgrid(g.x, g.y)
    shelf = (floating_weight_at(X.ravel(), Y.ravel(), g.x, g.y, config.BEDMACHINE_NC) > 0).reshape(X.shape)
    sup = xr.open_dataset(out / "solution_pixels.nc")["obs_support"].values & shelf
    ys, xs = np.where(sup)
    win = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    ext = [g.x[win[1]][0] / 1e3, g.x[win[1]][-1] / 1e3, g.y[win[0]][-1] / 1e3, g.y[win[0]][0] / 1e3]
    corr = firn["firn_correction"].values
    corr = np.where(np.isfinite(firn["firn_prior"].values) & sup, corr, np.nan)

    ax = fig.add_subplot(gs[0])
    lim = max(0.5, float(np.nanpercentile(np.abs(corr), 99)))
    im = ax.imshow(corr[win], extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
    ax.scatter(res.x / 1e3, res.y / 1e3, s=0.6, c=INK, lw=0, alpha=0.5)
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.1, shrink=0.85, label="firn air content correction (m)")
    ax.set_title("(a) firn correction to BedMachine (dots: radar cells)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("x (km)", color=INK2)
    ax.set_ylabel("y (km)", color=INK2)

    ax = fig.add_subplot(gs[1])
    lim = float(np.percentile(np.abs(res.resid_m), 95))
    sc = ax.scatter(res.x / 1e3, res.y / 1e3, c=res.resid_m, s=2.5, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim),
                    lw=0)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.1, shrink=0.85, label="radar residual, thickness (m)")
    nm = 1.4826 * np.median(np.abs(res.resid_m - res.resid_m.median()))
    ax.set_title(f"(b) radar residuals (NMAD {nm:.0f} m)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("x (km)", color=INK2)

    ax = fig.add_subplot(gs[2])
    camps = sorted(res.campaign.dropna().unique())
    gb = dict(zip(groups["name"], groups["bias"] * R))
    graph_rh = res.assign(v=res.offset_m - (R - C) * res.firn_corr_m).groupby("campaign").v.median()
    xpos = np.arange(len(camps))
    ax.scatter(xpos - 0.15, [gb.get(c, np.nan) for c in camps], marker="s", s=30, color=SLOT[0],
               label="campaign bias (graph)")
    ax.scatter(xpos, [graph_rh.get(c, np.nan) for c in camps], marker="o", s=34, color=SLOT[1],
               label="radar - hydrostatic, graph (bias - (r-c) firn corr.)")
    ax.scatter(xpos + 0.15, [ref.get(c, np.nan) for c in camps], marker="D", s=30, color=SLOT[2],
               label="radar - hydrostatic, ATM (C) - c d_prior")
    seg = rn.assign(xp=rn.campaign.map({c: i for i, c in enumerate(camps)}))
    ax.scatter(seg.xp - 0.15, seg.bias_thickness_m, s=8, color=SLOT[0], alpha=0.45, lw=0, label="segment biases")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(xpos, [c.replace("radar_", "").replace("_Antarctica_DC8", "") for c in camps])
    ax.set_ylabel("thickness (m)", color=INK2)
    ax.set_title("(c) radar calibration by campaign", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    style(ax, "y")
    fig.suptitle(f"PIG epoch graph with radar thickness ({args.label})", fontsize=11, color=INK, x=0.01, ha="left")
    path = config.BASIN_DIR / "figures" / f"pig_graph_radar_{args.label}.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    stats = {"label": args.label, "cells": int(len(res)), "resid_nmad_m": float(nm),
             "resid_median_m": float(res.resid_m.median()),
             "graph_radar_minus_hydrostatic_by_campaign_m": graph_rh.round(2).to_dict(),
             "atm_radar_minus_hydrostatic_by_campaign_m": ref.round(2).to_dict(),
             "firn_correction_at_cells_m": res.firn_corr_m.describe(percentiles=[0.05, 0.5, 0.95]).round(2).to_dict()}
    (config.RESULTS_DIR / f"pig_graph_radar_{args.label}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
