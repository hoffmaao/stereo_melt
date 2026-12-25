"""Reconcile the line test of ``radar_standing_offset`` with the map-wide ``diag_alongflow_speckle`` regression.

Two estimators of "graph melt vs u dH/ds" on two samples. Estimator D (the diag recipe): 5-cell boxcar high-pass of
the masked 500 m melt and of ``u dH/ds`` from the 2x2-coarsened time-mean package ``H_obs``, cell-wise regression on
fast ice. Estimator B (the line recipe): zero-phase Butterworth 2.5-5 km band along the flow of both the melt and
``u dH/ds`` built from the 250 m time-mean ``H_obs`` sampled along the line. Samples: the flow-following radar
segments of ``radar_standing_offset`` (lines) and 12 km flowlines traced through the time-mean velocity from every
fast floating 500 m cell (map). Appends ``reconcile`` to ``processed/radar_standing_offset.json``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_VELOCITY=fused $PY -u -m pig.scripts.radar_standing_offset_reconcile
"""
from __future__ import annotations

import json

import stereo_melt.envsetup  # noqa: F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import map_coordinates, uniform_filter  # noqa: E402

from pig import config  # noqa: E402
from pig.scripts.radar_standing_offset import (ALONG, ALONG_SPEED, BANDS, DS, MELT, OUT, PICKS_TAG, fill_gaps, filt,  # noqa: E402
                                               interpolator, package_fields, rms, segments_xy)

STEP, LENGTH = 250.0, 12000.0          # flowline sampling and length (pig_trunk_alongflow_spectra)
BAND = BANDS["bp2.5-5"]
SPEED_SETS = {"fast>500": (500, np.inf), "500-1500": (500, 1500), "1500-3000": (1500, 3000), ">3000": (3000, np.inf)}


def coarse(a):
    a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]
    return np.nanmean(a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2), axis=(1, 3))


def highpass(fld, mask, k):
    w = mask.astype(float)
    sm = uniform_filter(np.nan_to_num(np.where(mask, fld, 0.0)), k) / np.maximum(uniform_filter(w, k), 1e-6)
    return np.where(mask, fld - sm, np.nan)


def fit(xv, yv):
    ok = np.isfinite(xv) & np.isfinite(yv)
    if ok.sum() < 30:
        return {"n": int(ok.sum())}
    xv, yv = xv[ok], yv[ok]
    return {"r": float(np.corrcoef(xv, yv)[0, 1]), "slope": float(np.polyfit(xv, yv, 1)[0]),
            "pred_rms": rms(xv), "melt_rms": rms(yv), "n": int(ok.sum())}


class Grid:
    def __init__(self, x, y):
        self.x0, self.y0, self.dx, self.dy = x[0], y[0], x[1] - x[0], y[1] - y[0]

    def at(self, field, X, Y):
        return map_coordinates(np.asarray(field, float), [(Y - self.y0) / self.dy, (X - self.x0) / self.dx], order=1,
                               cval=np.nan, mode="constant")


def flowlines(tx, ty, grid, seeds, n):
    pos = seeds.astype(float).copy()
    out = [pos.copy()]
    for _ in range(n - 1):
        u, v = grid.at(tx, pos[:, 0], pos[:, 1]), grid.at(ty, pos[:, 0], pos[:, 1])
        mid = pos + 0.5 * STEP * np.c_[u, v]
        u, v = grid.at(tx, mid[:, 0], mid[:, 1]), grid.at(ty, mid[:, 0], mid[:, 1])
        pos = pos + STEP * np.c_[u, v]
        out.append(pos.copy())
    return np.stack(out, 1)


def main() -> int:
    pk = package_fields()
    px, py, H250 = pk["x"], pk["y"], pk["mean"]
    vx, vy = np.nan_to_num(pk["vx"]), np.nan_to_num(pk["vy"])
    spd250 = np.hypot(vx, vy)
    mres = np.load(MELT)
    mask = mres["mask"].astype(bool)
    melt = np.where(mask, mres["melt"], np.nan)
    gx, gy = mres["x"], mres["y"]
    res = float(gx[1] - gx[0])

    # ---- estimator D fields (diag_alongflow_speckle.forcing + highpass, 500 m) ------------------------------
    cvx, cvy, cH = coarse(vx), coarse(vy), coarse(H250)
    cvx, cvy, cH = (a[: melt.shape[0], : melt.shape[1]] for a in (cvx, cvy, cH))
    spd500 = np.hypot(cvx, cvy)
    tx5, ty5 = cvx / np.maximum(spd500, 1), cvy / np.maximum(spd500, 1)
    adv500 = spd500 * (tx5 * np.gradient(cH, res, axis=1) - ty5 * np.gradient(cH, res, axis=0))
    k = int(round(2500 / res)) | 1
    melt_hp, adv_hp = highpass(melt, mask, k), highpass(adv500, mask, k)
    out = {"D_map_cells": {}, "D_lines": {}, "B_lines": {}, "B_map_flowlines": {}}
    for name, (lo, hi) in SPEED_SETS.items():
        sel = mask & (spd500 > lo) & (spd500 <= hi)
        out["D_map_cells"][name] = fit(adv_hp[sel], melt_hp[sel])

    # ---- the flow-following radar segments -----------------------------------------------------------------
    p = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{PICKS_TAG}.parquet")
    p = p[np.isfinite(p.H_hydro_C) & np.isfinite(p.thickness) & (p.quality <= 2)]
    s_H, s_vx, s_vy = (interpolator(px, py, f) for f in (H250, vx, vy))
    s_melt, s_mhp, s_ahp = (interpolator(gx, gy, f) for f in (melt, melt_hp, adv_hp))
    D = {n: ([], []) for n in SPEED_SETS}
    B = {n: ([], []) for n in SPEED_SETS}
    nseg = 0
    for sg in segments_xy(p):
        pts = np.column_stack([sg["y"], sg["x"]])
        ux, uy = s_vx(pts), s_vy(pts)
        speed = np.hypot(ux, uy)
        tx, ty = np.gradient(sg["x"]), np.gradient(sg["y"])
        tn = np.hypot(tx, ty)
        u_par = (ux * tx + uy * ty) / np.where(tn > 0, tn, np.nan)
        mu, sp = np.nanmean(u_par), np.nanmean(speed)
        if not (np.isfinite(mu) and sp >= ALONG_SPEED and abs(mu) >= ALONG * sp):
            continue
        Hl = fill_gaps(sg["s"], s_H(pts))
        ml = fill_gaps(sg["s"], s_melt(pts))
        if Hl is None or ml is None or sg["s"][-1] < 2 * BAND[1] * 1e3:
            continue
        nseg += 1
        # D: the diag's high-passed fields sampled at the segment points
        mh, ah = s_mhp(pts), s_ahp(pts)
        # B: Butterworth 2.5-5 km along the segment of melt and of u dH/ds built on the line
        adv_l = u_par * np.gradient(Hl, DS)
        kt = int(round(BAND[1] * 1e3 / 4 / DS))
        sl = slice(kt, sg["s"].size - kt)
        mb, ab = filt(ml, DS, *BAND)[sl], filt(np.nan_to_num(adv_l), DS, *BAND)[sl]
        for name, (lo, hi) in SPEED_SETS.items():
            m = (speed > lo) & (speed <= hi)
            D[name][0].append(ah[m])
            D[name][1].append(mh[m])
            mm = m[sl]
            B[name][0].append(ab[mm])
            B[name][1].append(mb[mm])
    for name in SPEED_SETS:
        out["D_lines"][name] = fit(np.concatenate(D[name][0]), np.concatenate(D[name][1]))
        out["B_lines"][name] = fit(np.concatenate(B[name][0]), np.concatenate(B[name][1]))
    out["lines_used"] = nseg

    # ---- map-wide flowlines through the time-mean velocity ---------------------------------------------------
    g250, g500 = Grid(px, py), Grid(gx, gy)
    tx, ty = np.where(spd250 > 0, vx / np.maximum(spd250, 1), 0), np.where(spd250 > 0, vy / np.maximum(spd250, 1), 0)
    jj, ii = np.nonzero(mask & (spd500 > 500))
    seeds = np.c_[gx[ii], gy[jj]]
    n = int(LENGTH / STEP) + 1
    lines = flowlines(tx, ty, g250, seeds, n)
    X, Y = lines[..., 0].ravel(), lines[..., 1].ravel()
    shp = lines.shape[:2]
    Hs = g250.at(H250, X, Y).reshape(shp)
    sps = g250.at(spd250, X, Y).reshape(shp)
    ms = g500.at(melt, X, Y).reshape(shp)
    ok = np.all(np.isfinite(Hs), 1) & np.all(np.isfinite(ms), 1) & np.all(np.isfinite(sps), 1)
    Hs, sps, ms = Hs[ok], sps[ok], ms[ok]
    adv = sps * np.gradient(Hs, STEP, axis=1)
    kt = int(round(BAND[1] * 1e3 / 4 / STEP))
    ab = np.stack([filt(a, STEP, *BAND) for a in adv])[:, kt:n - kt]
    mb = np.stack([filt(m, STEP, *BAND) for m in ms])[:, kt:n - kt]
    mean_speed = sps.mean(1)
    for name, (lo, hi) in SPEED_SETS.items():
        sel = (mean_speed > lo) & (mean_speed <= hi)
        out["B_map_flowlines"][name] = {**fit(ab[sel].ravel(), mb[sel].ravel()), "flowlines": int(sel.sum())}
    out["map_flowlines_total"] = int(ok.sum())
    out["note"] = ("D = diag_alongflow_speckle recipe (5-cell boxcar high-pass, 500 m, 2x2-coarsened time-mean H_obs); "
                   "B = Butterworth 2.5-5 km along flow of melt and of u dH/ds (250 m time-mean H_obs on the line); "
                   "slope = OLS of melt (negative = melt) on u dH/ds; lines = flow-following radar segments; "
                   "map = 12 km flowlines from every fast floating 500 m cell")

    js = json.loads(OUT.with_suffix(".json").read_text())
    js["reconcile"] = out
    OUT.with_suffix(".json").write_text(json.dumps(js, indent=1, default=float))
    for est in ("D_map_cells", "D_lines", "B_lines", "B_map_flowlines"):
        print(est)
        for name, e in out[est].items():
            if "r" in e:
                print(f"  {name:10s} r {e['r']:+.2f} slope {e['slope']:+.3f} pred rms {e['pred_rms']:.1f} melt rms "
                      f"{e['melt_rms']:.1f} n {e['n']}" + (f" ({e['flowlines']} flowlines)" if "flowlines" in e else ""))
            else:
                print(f"  {name:10s} n {e['n']} (too few)")
    print(f"lines used {nseg}; flowlines {ok.sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
