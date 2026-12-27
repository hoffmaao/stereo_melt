"""PIG: the STANDING surface offset between flotation and radar thickness along the airborne radar lines.

The graph melt inverse reads thickness from the surface by flotation. Where the shelf is not locally
hydrostatic (bridged channels, inherited basal relief, marine ice) the flotation thickness differs from
the true thickness by a field that is fixed in space, and the transport operator turns its along-flow
gradient into melt: ``m_est - m = u d(delta_H)/ds`` (negative = melt convention, delta_H = H_flot - H_true).
Real melt patterns of 5 m/yr at 1.5 km make only ~0.15 m of standing surface relief, so a "standing surface
field" layer only pays if the measured offset at 2-5 km is several times larger. This script measures it:

    delta_s = s - H_radar / r - firn = (H_flot - H_radar) / r            [metres of surface]

along every continuous OPR radar segment on the shelf (``pig.compare_radar_thickness`` picks, the pairing,
firn handling and segment rules of ``radar_admittance``), with three surfaces for ``H_flot``:

* ``lidar``   -- the ATM lidar flown with the radar (``H_hydro_C``): no time mismatch, the cleanest estimate;
* ``pkg_mean`` -- the time-mean of the graph package's flotation thickness ``H_obs`` (what the graph sees,
  but cell-to-cell differences in which epochs a cell holds alias the thinning trend into speckle);
* ``pkg_trend`` -- the package's per-cell linear trend evaluated at the flight time (removes that aliasing).

Each segment is high-passed at 10 km and band-passed 1-2.5 / 2.5-5 / 5-10 km (zero-phase Butterworth along
the track)
rms and NMAD are tabulated per band, per speed class (|u| > 1500, 500-1500, < 500 m/yr) and per
distance to the grounding line. On segments that follow the flow (|u_par| >= 0.8 |u|, |u| >= 300 m/yr) it
averages the along-flow power spectra of delta_s, of the surface relief itself and of the radar thickness, and
tests the leak: ``r u d(delta_s)/ds`` in the 2.5-5 km band against the time-mean graph melt sampled along the
segment and band-passed the same way (slope ~ +1 means standing offsets drive the graph's trunk speckle).
A single radar flight cannot tell a standing offset from one advected with the ice, but the DEM record can:
the package's per-cell trend surface keeps standing relief and averages advected relief away, so the regression
of its band-passed surface on the coincident lidar surface is the STANDING POWER FRACTION of the surface relief
(reported per band, along- and cross-flow, per speed class), and ``u dH_f/ds`` of that trend surface is the
leak the graph itself can commit (variant ``Hf_pkg_trend``
``Hf_lidar`` is the instantaneous surface).

Writes ``processed/radar_standing_offset.json`` and ``processed/radar_standing_offset.png``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_VELOCITY=fused $PY -u -m pig.scripts.radar_standing_offset
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import stereo_melt.envsetup  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

from pig import config  # noqa: E402
from pig.plot_accretion_drafts import INK, INK2, SLOT, style  # noqa: E402
from pig.scripts.radar_admittance import DS, MAX_GAP, MIN_LEN, PICKS_TAG  # noqa: E402
from stereo_melt.io.bedmachine import MASK_GROUNDED_ICE, interp_bedmachine_mask_at  # noqa: E402

PKG = Path("/wd2/projects/graph_melt/data/pig_full_is2ctempo_all4_graph_alt_is2grid_eolis_ctempo_lvis_atm_radar"
           "_hat1y_c2_v100_replane_vg500_tdseqb.npz")
MELT = Path("/wd2/projects/graph_melt/outputs/pig_full_sequential_500m_all4acq_k1_t4spde_budget_diffice/result.npz")
OUT = config.PROCESSED_DIR / "radar_standing_offset"

BANDS = {"hp10": (None, 10.0), "bp1-2.5": (1.0, 2.5), "bp2.5-5": (2.5, 5.0), "bp5-10": (5.0, 10.0)}   # km
SPEED_CLASSES = {"fast>1500": (1500.0, np.inf), "mid500-1500": (500.0, 1500.0), "slow<500": (0.0, 500.0)}
GL_CLASSES = {"gl<10km": (0.0, 10.0), "gl10-30km": (10.0, 30.0), "gl>30km": (30.0, np.inf)}
VARIANTS = ("lidar", "pkg_mean", "pkg_trend")
SURFACES = ("s_lidar", "s_pkg_trend", "s_pkg_mean")
LEAK_VARIANTS = ("delta_lidar", "delta_pkg_trend", "Hf_lidar", "Hf_pkg_trend")
CROSS = 0.5                   # |u_par| / |u| below which a segment counts as cross-flow
ALONG = 0.8                   # |u_par| / |u| for a segment to count as along-flow (radar_decay_eta)
ALONG_SPEED = 300.0           # m/yr
LEAK_BAND = "bp2.5-5"
LAM_GRID = np.geomspace(0.6, 20.0, 40)   # km, common wavelength grid for the averaged spectra
T_REF = 2016.0


def segments_xy(p: pd.DataFrame):
    """``radar_admittance.segments`` with the track coordinates kept: resampled every DS along each stretch."""
    p = p.sort_values("time")
    for _, g in p.groupby("frame"):
        x, y = g.x.to_numpy(), g.y.to_numpy()
        step = np.hypot(np.diff(x), np.diff(y))
        cut = np.flatnonzero((step > MAX_GAP) | (np.diff(g.time.values).astype("timedelta64[s]").astype(float) > 5))
        for part in np.split(np.arange(len(g)), cut + 1):
            if part.size < 20:
                continue
            gx, gy = x[part], y[part]
            s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))])
            if s[-1] < MIN_LEN:
                continue
            keep = np.concatenate([[True], np.diff(s) > 0])
            s = s[keep]
            grid = np.arange(0.0, s[-1], DS)
            hr = np.interp(grid, s, g.thickness.to_numpy()[part][keep])
            hh = np.interp(grid, s, g.H_hydro_C.to_numpy()[part][keep])
            if not (np.isfinite(hr).all() and np.isfinite(hh).all()):
                continue
            t = pd.Timestamp(g.time.iloc[part[0]])
            yield dict(s=grid, hr=hr, hc=hh, x=np.interp(grid, s, gx[keep]), y=np.interp(grid, s, gy[keep]),
                       frame=g.frame.iloc[0], year=t.year + (t.dayofyear - 1) / 365.25)


def interpolator(x, y, field):
    """Bilinear sampler of a (y, x) field with y descending; NaN outside and next to NaN cells."""
    return RegularGridInterpolator((y[::-1], x), np.asarray(field, float)[::-1], bounds_error=False, fill_value=np.nan)


def fill_gaps(s, z, max_frac=0.1):
    bad = ~np.isfinite(z)
    if bad.mean() > max_frac or (~bad).sum() < 2:
        return None
    if bad.any():
        z = z.copy()
        z[bad] = np.interp(s[bad], s[~bad], z[~bad])
    return z


def detrend(z):
    i = np.arange(z.size)
    return z - np.polyval(np.polyfit(i, z, 1), i)


def filt(z, ds, lo_km, hi_km):
    """Zero-phase Butterworth (order 4) along the track: band-pass lo-hi km, or high-pass below hi km."""
    fs = 1.0 / ds
    if lo_km is None:
        sos = butter(4, 1.0 / (hi_km * 1e3), btype="highpass", fs=fs, output="sos")
    else:
        sos = butter(4, [1.0 / (hi_km * 1e3), 1.0 / (lo_km * 1e3)], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, detrend(z))


def band_ok(length_m, band):
    lo, hi = BANDS[band]
    return length_m >= 2.0 * hi * 1e3


def trim(n, band):
    """Samples to drop at each end after filtering (a quarter of the longest wavelength)."""
    return int(round(BANDS[band][1] * 1e3 / 4 / DS))


def nmad(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def rms(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


def psd(z, ds):
    """One-sided periodogram (m^2 per cycle/m) of a detrended, Hanning-windowed series; wavelengths in km."""
    w = np.hanning(z.size)
    Z = np.fft.rfft(detrend(z) * w)
    f = np.fft.rfftfreq(z.size, ds)
    P = 2.0 * np.abs(Z) ** 2 * ds / np.sum(w ** 2)
    return (1.0 / f[1:]) / 1e3, P[1:]


def package_fields():
    """Time-mean and per-cell linear-trend coefficients of the package flotation thickness, firn, speed."""
    z = np.load(PKG)
    x, y, t = z["x"], z["y"], z["t_yr"]
    H = z["H_obs"]
    print(f"package {H.shape} at {float(z['res_m']):g} m, {t.min():.1f}-{t.max():.1f}", flush=True)
    n = np.zeros(H.shape[1:])
    s1 = np.zeros_like(n)
    s2 = np.zeros_like(n)
    sy = np.zeros_like(n)
    sty = np.zeros_like(n)
    for i0 in range(0, t.size, 128):
        h = H[i0:i0 + 128].astype(float)
        w = np.isfinite(h)
        tt = (t[i0:i0 + 128] - T_REF)[:, None, None]
        h = np.where(w, h, 0.0)
        n += w.sum(0)
        s1 += (w * tt).sum(0)
        s2 += (w * tt ** 2).sum(0)
        sy += h.sum(0)
        sty += (h * tt).sum(0)
    del H
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n >= 3, sy / n, np.nan)
        det = n * s2 - s1 ** 2
        slope = np.where((n >= 6) & (det > 0), (n * sty - s1 * sy) / det, np.nan)
        icpt = (sy - slope * s1) / n
    vx, vy = np.nanmean(z["vx"], 0), np.nanmean(z["vy"], 0)
    xx, yy = np.meshgrid(x, y)
    grounded = interp_bedmachine_mask_at(config.BEDMACHINE_NC, xx, yy, mask_value=MASK_GROUNDED_ICE)
    gl_dist = distance_transform_edt(~grounded) * float(z["res_m"])
    print(f"  cells with >= 6 epochs: {(n >= 6).mean():.0%}; median epochs/cell on the domain "
          f"{np.median(n[z['domain']]):.0f}", flush=True)
    return dict(x=x, y=y, mean=mean, icpt=icpt, slope=slope, nepoch=n, firn=z["firn"], vx=vx, vy=vy, gl=gl_dist,
                rho_i=float(z["rho_i"]), rho_w=float(z["rho_w"]), domain=z["domain"])


def main() -> int:
    p = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{PICKS_TAG}.parquet")
    p = p[np.isfinite(p.H_hydro_C) & np.isfinite(p.thickness) & (p.quality <= 2)]
    segs = list(segments_xy(p))
    print(f"{len(segs)} radar/lidar segments >= {MIN_LEN / 1e3:g} km, "
          f"{sum(s['s'].size for s in segs) * DS / 1e3:.0f} km of track", flush=True)
    pk = package_fields()
    r = pk["rho_w"] / (pk["rho_w"] - pk["rho_i"])
    samp = {k: interpolator(pk["x"], pk["y"], pk[k]) for k in ("mean", "icpt", "slope", "firn", "vx", "vy", "gl")}
    mres = np.load(MELT)
    melt = np.where(mres["mask"], mres["melt"], np.nan)
    samp_melt = interpolator(mres["x"], mres["y"], melt)

    # ---- per-segment series -------------------------------------------------------------------------------
    rows = []          # one record per segment: band-passed delta per variant, speed, gl distance
    along, cross = [], []
    dropped = {"outside_package_domain": 0, "package_gaps>10%": 0}
    for i, sg in enumerate(segs):
        pts = np.column_stack([sg["y"], sg["x"]])
        hm = fill_gaps(sg["s"], samp["mean"](pts))
        icpt, slope = samp["icpt"](pts), samp["slope"](pts)
        ht = fill_gaps(sg["s"], icpt + slope * (sg["year"] - T_REF))
        firn = fill_gaps(sg["s"], samp["firn"](pts), 0.5)
        if hm is None or ht is None or firn is None:
            frac = np.mean(~np.isfinite(samp["mean"](pts)))
            dropped["outside_package_domain" if frac > 0.5 else "package_gaps>10%"] += 1
            continue
        vx, vy = samp["vx"](pts), samp["vy"](pts)
        speed = np.hypot(vx, vy)
        tx, ty = np.gradient(sg["x"]), np.gradient(sg["y"])
        tn = np.hypot(tx, ty)
        u_par = (vx * tx + vy * ty) / np.where(tn > 0, tn, np.nan)
        gl = samp["gl"](pts) / 1e3                                     # km
        H = {"lidar": sg["hc"], "pkg_mean": hm, "pkg_trend": ht}
        delta = {v: (H[v] - sg["hr"]) / r for v in VARIANTS}          # metres of surface
        surf = {"s_lidar": sg["hc"] / r + firn, "s_pkg_trend": ht / r + firn, "s_pkg_mean": hm / r + firn}
        length = sg["s"][-1]
        rec = dict(seg=i, s=sg["s"], x=sg["x"], y=sg["y"], speed=speed, u_par=u_par, gl=gl, length=length,
                   H_mean=float(np.mean(sg["hr"])), year=sg["year"], delta=delta, surf=surf, hr=sg["hr"])
        rec["bands"] = {}
        for b in BANDS:
            if not band_ok(length, b):
                continue
            k = trim(sg["s"].size, b)
            sl = slice(k, sg["s"].size - k)
            rec["bands"][b] = {v: filt(delta[v], DS, *BANDS[b])[sl] for v in VARIANTS}
            rec["bands"][b].update({v: filt(surf[v], DS, *BANDS[b])[sl] for v in SURFACES})
            rec["bands"][b]["slice"] = sl
        rows.append(rec)
        mu = np.nanmean(u_par)
        sp = np.nanmean(speed)
        if np.isfinite(mu) and sp >= ALONG_SPEED and abs(mu) >= ALONG * sp:
            along.append(len(rows) - 1)
        elif np.isfinite(mu) and sp >= ALONG_SPEED and abs(mu) <= CROSS * sp:
            cross.append(len(rows) - 1)
    print(f"{len(rows)} segments sampled on the package grid ({dropped}); {len(along)} follow the flow, "
          f"{len(cross)} cross it", flush=True)

    # ---- amplitude statistics per band / variant / class ----------------------------------------------------
    def classify(val, classes):
        out = np.full(val.shape, "", dtype=object)
        for name, (lo, hi) in classes.items():
            out[(val >= lo) & (val < hi)] = name
        return out

    stats = {}
    rng = np.random.default_rng(0)
    for b in BANDS:
        stats[b] = {}
        pooled = {v: [] for v in VARIANTS + SURFACES}
        spd, gld, orient, sid = [], [], [], []
        for j, rec in enumerate(rows):
            if b not in rec["bands"]:
                continue
            sl = rec["bands"][b]["slice"]
            for v in pooled:
                pooled[v].append(rec["bands"][b][v])
            spd.append(rec["speed"][sl])
            gld.append(rec["gl"][sl])
            orient.append(np.full(rec["speed"][sl].size, "along" if j in along else ("cross" if j in cross else "oblique")))
            sid.append(np.full(rec["speed"][sl].size, j))
        if not spd:
            continue
        spd, gld, orient, sid = np.concatenate(spd), np.concatenate(gld), np.concatenate(orient), np.concatenate(sid)
        pooled = {v: np.concatenate(a) for v, a in pooled.items()}
        sc, gc = classify(spd, SPEED_CLASSES), classify(gld, GL_CLASSES)
        # standing power fraction: slope of the trend surface on the coincident lidar surface
        sf = {}
        for name, m in ([("all", np.ones(spd.size, bool))] + [(o, orient == o) for o in ("along", "cross")]
                        + [(f"along_{c}", (orient == "along") & (sc == c)) for c in SPEED_CLASSES]
                        + [(f"cross_{c}", (orient == "cross") & (sc == c)) for c in SPEED_CLASSES]):
            if m.sum() < 100:
                continue
            a_, b_ = pooled["s_lidar"][m], pooled["s_pkg_trend"][m]
            ids = sid[m]
            useg = np.unique(ids)
            boot = []
            for _ in range(500):
                pick = rng.choice(useg, useg.size, replace=True)
                sel = np.concatenate([np.flatnonzero(ids == q) for q in pick])
                boot.append(np.sum(a_[sel] * b_[sel]) / np.sum(a_[sel] ** 2))
            frac = float(np.sum(a_ * b_) / np.sum(a_ ** 2))
            sf[name] = {"standing_power_fraction": frac, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                        "standing_rms_m": float(np.sqrt(max(frac, 0)) * rms(a_)),
                        "r": float(np.corrcoef(a_, b_)[0, 1]), "rms_lidar_m": rms(a_), "rms_pkg_trend_m": rms(b_),
                        "segments": int(useg.size), "km": float(m.sum() * DS / 1e3)}
        stats[b]["_standing"] = sf
        for v in pooled:
            entry = {"all": {"rms_m": rms(pooled[v]), "nmad_m": nmad(pooled[v]), "km": float(spd.size * DS / 1e3)}}
            for name in SPEED_CLASSES:
                m = sc == name
                entry[name] = {"rms_m": rms(pooled[v][m]), "nmad_m": nmad(pooled[v][m]), "km": float(m.sum() * DS / 1e3)}
            for name in GL_CLASSES:
                m = gc == name
                entry[name] = {"rms_m": rms(pooled[v][m]), "nmad_m": nmad(pooled[v][m]), "km": float(m.sum() * DS / 1e3)}
            stats[b][v] = entry
        stats[b]["_hist"] = {name: pooled["lidar"][sc == name] for name in SPEED_CLASSES}
        stats[b]["_hist_pkg"] = {name: pooled["pkg_trend"][sc == name] for name in SPEED_CLASSES}

    # ---- along-flow spectra -------------------------------------------------------------------------------
    spec = {k: np.zeros(LAM_GRID.size) for k in VARIANTS + SURFACES + ("hr_over_r",)}
    wsum = np.zeros(LAM_GRID.size)
    for i in along:
        rec = rows[i]
        series = {**{v: rec["delta"][v] for v in VARIANTS}, **rec["surf"], "hr_over_r": rec["hr"] / r}
        for k, z in series.items():
            lam, P = psd(z, DS)
            ok = lam < rec["length"] / 2e3
            Pi = np.interp(np.log(LAM_GRID), np.log(lam[ok][::-1]), P[ok][::-1], left=np.nan, right=np.nan)
            good = np.isfinite(Pi)
            spec[k][good] += Pi[good] * rec["length"]
            if k == "lidar":
                wsum[good] += rec["length"]
    spec = {k: np.where(wsum > 0, v / np.where(wsum > 0, wsum, 1), np.nan) for k, v in spec.items()}
    f_grid = 1.0 / (LAM_GRID * 1e3)                       # cycles/m
    amp = {k: np.sqrt(v * f_grid) for k, v in spec.items()}   # rms per e-fold of wavelength (m)

    def at(lam_km, arr):
        return float(np.interp(np.log(lam_km), np.log(LAM_GRID), arr))

    # ---- the leak: r u d(delta)/ds vs the graph melt, 2.5-5 km band on along-flow segments -----------------
    leak = {v: [] for v in LEAK_VARIANTS}
    gm = []
    seg_r = []
    for i in along:
        rec = rows[i]
        if LEAK_BAND not in rec["bands"]:
            continue
        sl = rec["bands"][LEAK_BAND]["slice"]
        m = fill_gaps(rec["s"], samp_melt(np.column_stack([rec["y"], rec["x"]])))
        if m is None:
            continue
        mb = filt(m, DS, *BANDS[LEAK_BAND])[sl]
        u = rec["u_par"][sl]
        src = {"delta_lidar": "lidar", "delta_pkg_trend": "pkg_trend", "Hf_lidar": "s_lidar", "Hf_pkg_trend": "s_pkg_trend"}
        for v in LEAK_VARIANTS:
            d = np.gradient(rec["bands"][LEAK_BAND][src[v]], DS)   # d/ds of the band-passed series (m of surface / m)
            leak[v].append(r * u * d)                               # m/yr; positive = apparent accretion
        gm.append(mb)
        if mb.size > 20:
            seg_r.append(float(np.corrcoef(leak["Hf_pkg_trend"][-1], mb)[0, 1]))
    gm = np.concatenate(gm) if gm else np.array([])
    leak = {v: (np.concatenate(a) if a else np.array([])) for v, a in leak.items()}
    leak_res = {}
    for v in LEAK_VARIANTS:
        ok = np.isfinite(leak[v]) & np.isfinite(gm)
        if ok.sum() < 10:
            continue
        lx, ly = leak[v][ok], gm[ok]
        cc = float(np.corrcoef(lx, ly)[0, 1])
        slope_ols = float(np.sum(lx * ly) / np.sum(lx ** 2))
        # total least squares slope (both sides noisy)
        sxx, syy, sxy = np.var(lx), np.var(ly), np.cov(lx, ly)[0, 1]
        slope_tls = float((syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)) if sxy != 0 else np.nan
        leak_res[v] = {"r": cc, "slope_ols_melt_on_leak": slope_ols, "slope_tls": slope_tls,
                       "leak_rms_m_per_yr": rms(lx), "graph_melt_band_rms_m_per_yr": rms(ly),
                       "n_samples": int(ok.sum()), "km": float(ok.sum() * DS / 1e3)}
    leak_res["per_segment_r_Hf_pkg_trend_median"] = float(np.median(seg_r)) if seg_r else float("nan")
    leak_res["segments"] = len(seg_r)

    # ---- report --------------------------------------------------------------------------------------------
    res = {"segments": len(rows), "along_flow_segments": len(along), "track_km": float(sum(x["length"] for x in rows) / 1e3),
           "r": r, "bands_km": BANDS, "speed_classes_m_per_yr": {k: list(v) for k, v in SPEED_CLASSES.items()},
           "gl_distance_classes_km": {k: list(v) for k, v in GL_CLASSES.items()},
           "dropped_segments": dropped, "cross_flow_segments": len(cross),
           "note": "delta_s = (H_flot - H_radar)/r in metres of surface (x r for thickness); negative = melt convention; "
                   "leak = r u d(.)/ds (positive = apparent accretion) regressed on the graph melt; standing_power_fraction "
                   "= slope of the package trend surface on the coincident lidar surface, band-passed",
           "stats": {b: {v: e for v, e in d.items() if not v.startswith("_")} for b, d in stats.items()},
           "standing_fraction": {b: d["_standing"] for b, d in stats.items()},
           "along_flow_spectrum": {"lambda_km": LAM_GRID.round(3).tolist(),
                                   **{f"amp_{k}_m": np.round(a, 4).tolist() for k, a in amp.items()},
                                   **{f"psd_{k}_m2_per_cpm": v.tolist() for k, v in spec.items()}},
           "amp_at_2.5km_m": {k: at(2.5, a) for k, a in amp.items()},
           "amp_at_5km_m": {k: at(5.0, a) for k, a in amp.items()},
           "leak_2.5-5km": leak_res,
           "segment_table": [{"seg": x["seg"], "x": float(x["x"].mean()), "y": float(x["y"].mean()),
                              "length_km": x["length"] / 1e3, "year": x["year"], "H_m": x["H_mean"],
                              "speed": float(np.nanmean(x["speed"])), "along_flow": i in along,
                              **{f"rms_{b}_{v}": rms(x["bands"][b][v]) for b in BANDS if b in x["bands"]
                                 for v in VARIANTS}}
                             for i, x in enumerate(rows)]}
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))

    print(f"\ndelta_s rms / NMAD (m of surface) per band, variant, class  [r = {r:.2f}]")
    for b in BANDS:
        if b not in stats:
            continue
        for v in VARIANTS + SURFACES:
            e = stats[b][v]
            line = f"  {b:8s} {v:9s} all {e['all']['rms_m']:.2f}/{e['all']['nmad_m']:.2f} ({e['all']['km']:.0f} km)"
            for name in list(SPEED_CLASSES) + list(GL_CLASSES):
                line += f" | {name} {e[name]['rms_m']:.2f}/{e[name]['nmad_m']:.2f} ({e[name]['km']:.0f})"
            print(line, flush=True)
    print("\nstanding power fraction of the surface relief (trend surface on lidar surface):")
    for b in BANDS:
        if b in stats:
            for k, e in stats[b]["_standing"].items():
                print(f"  {b:8s} {k:18s} fraction {e['standing_power_fraction']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}] "
                      f"r {e['r']:+.2f}  lidar rms {e['rms_lidar_m']:.2f} -> standing {e['standing_rms_m']:.2f} m "
                      f"({e['segments']} seg, {e['km']:.0f} km)", flush=True)
    print("\nalong-flow amplitude (rms per e-fold of wavelength, m):")
    for k in amp:
        print(f"  {k:10s} 2.5 km {at(2.5, amp[k]):.3f}  5 km {at(5.0, amp[k]):.3f}", flush=True)
    print(f"\nleak r u d(delta)/ds vs graph melt, {LEAK_BAND} km, {leak_res['segments']} along-flow segments:")
    for v in LEAK_VARIANTS:
        if v in leak_res:
            e = leak_res[v]
            print(f"  {v:14s} r {e['r']:+.2f} slope(OLS) {e['slope_ols_melt_on_leak']:+.2f} slope(TLS) {e['slope_tls']:+.2f} "
                  f"leak rms {e['leak_rms_m_per_yr']:.1f} melt-band rms {e['graph_melt_band_rms_m_per_yr']:.1f} m/yr "
                  f"({e['km']:.0f} km)", flush=True)

    # ---- figure ---------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(13, 10.5))
    a = ax[0, 0]
    sp = np.hypot(pk["vx"], pk["vy"])
    a.contourf(pk["x"] / 1e3, pk["y"] / 1e3, np.where(pk["domain"], sp, np.nan), levels=[0, 500, 1500, 5000],
               colors=["#f2f2f2", "#dddddd", "#c4c4c4"])
    a.contour(pk["x"] / 1e3, pk["y"] / 1e3, pk["gl"] / 1e3, levels=[0.25], colors=[INK2], linewidths=0.6)
    for rec in rows:
        if LEAK_BAND not in rec["bands"]:
            continue
        sl = rec["bands"][LEAK_BAND]["slice"]
        z = rec["bands"][LEAK_BAND]["lidar"]
        win = int(2500 / DS)
        loc = np.sqrt(np.convolve(z ** 2, np.ones(win) / win, mode="same"))
        sc = a.scatter(rec["x"][sl] / 1e3, rec["y"][sl] / 1e3, c=loc, s=2, cmap="magma_r", vmin=0, vmax=4.0,
                       rasterized=True)
    cb = fig.colorbar(sc, ax=a, shrink=0.8, pad=0.02)
    cb.set_label("|delta_s| 2.5-5 km band, local rms (m)", color=INK2)
    a.set_aspect("equal")
    a.set_xlabel("x (km)", color=INK2)
    a.set_ylabel("y (km)", color=INK2)
    a.set_title(f"(a) standing offset lidar - radar, 2.5-5 km band ({len(rows)} segments; grey = |u| 500/1500)",
                loc="left", fontsize=10, color=INK)
    style(a, "y")

    a = ax[0, 1]
    bins = np.linspace(-8, 8, 81)
    for j, name in enumerate(SPEED_CLASSES):
        h = stats[LEAK_BAND]["_hist"][name]
        if h.size:
            a.hist(h, bins=bins, histtype="step", color=SLOT[j], lw=1.4, density=True,
                   label=f"{name}: rms {rms(h):.2f} NMAD {nmad(h):.2f} m ({h.size * DS / 1e3:.0f} km)")
        hp = stats[LEAK_BAND]["_hist_pkg"][name]
        if hp.size:
            a.hist(hp, bins=bins, histtype="step", color=SLOT[j], lw=0.9, ls="--", density=True)
    a.axvspan(-0.15, 0.15, color="#eeeeee", zorder=0)
    a.set_xlabel("delta_s, 2.5-5 km band (m of surface); solid lidar, dashed package trend", color=INK2)
    a.set_ylabel("density", color=INK2)
    a.set_title("(b) by speed class (grey: 0.15 m = relief of 5 m/yr melt at 1.5 km)", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8)
    style(a, "y")

    a = ax[1, 0]
    for j, (k, lab, ls) in enumerate([("hr_over_r", "radar thickness / r", "-"),
                                      ("lidar", "delta_s: lidar - radar (instantaneous)", "-"),
                                      ("pkg_trend", "delta_s: package trend - radar", "--"),
                                      ("s_lidar", "surface relief, lidar (instantaneous)", "-"),
                                      ("s_pkg_trend", "surface relief, package trend (standing)", "--")]):
        a.loglog(LAM_GRID, amp[k], ls, color=SLOT[[0, 1, 1, 2, 2][j]], label=lab)
    a.axhline(0.15, color=INK2, lw=0.8, ls=":")
    a.axvline(2.5, color=INK2, lw=0.5)
    a.axvline(5, color=INK2, lw=0.5)
    a.set_xlabel("along-flow wavelength (km)", color=INK2)
    a.set_ylabel("rms per e-fold of wavelength (m)", color=INK2)
    a.set_title(f"(c) along-flow spectra, {len(along)} flow-following segments", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8)
    style(a, "y")

    a = ax[1, 1]
    for j, (v, lab) in enumerate([("Hf_pkg_trend", "u dH_f/ds, standing surface"), ("delta_lidar", "r u d(delta_s)/ds, lidar")]):
        if v not in leak_res:
            continue
        ok = np.isfinite(leak[v]) & np.isfinite(gm)
        a.scatter(leak[v][ok][::5], gm[ok][::5], s=3, color=SLOT[j], alpha=0.3, rasterized=True,
                  label=f"{lab}: slope {leak_res[v]['slope_ols_melt_on_leak']:+.2f}, r {leak_res[v]['r']:+.2f}")
    lim = float(np.nanpercentile(np.abs(gm), 99.5)) * 1.5 if gm.size else 50.0
    xx = np.array([-lim, lim])
    a.plot(xx, xx, color=INK2, lw=0.8, ls=":", label="1:1")
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.legend(frameon=False, fontsize=8, markerscale=3)
    a.set_xlabel("predicted leak, 2.5-5 km (m/yr; + = apparent accretion)", color=INK2)
    a.set_ylabel("graph melt, 2.5-5 km band along track (m/yr)", color=INK2)
    a.set_title("(d) predicted leak vs graph melt, flow-following segments", loc="left", fontsize=10, color=INK)
    style(a, "y")
    fig.suptitle("PIG: standing surface offset along the OPR radar lines", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"wrote {OUT.with_suffix('.json')} and {OUT.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PIG_VELOCITY", "fused")
    raise SystemExit(main())
