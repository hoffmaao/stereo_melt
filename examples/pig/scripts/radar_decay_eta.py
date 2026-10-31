"""PIG: the effective viscosity from the along-flow decay of inherited basal topography in radar thickness.

In the linearised Stokes layer a thickness anomaly that is not maintained by melt (topography advected in from
the grounding zone) relaxes as the slowest free mode of the layer: its surface/thickness ratio is a function of
``kH`` only (0.75 at 3H, 0.92 at 4.5H, phase 0 -- what the radar/ATM admittance of PIG shows), and its amplitude
decays at a rate ``c(kH) / t_r`` with ``c ~ 0.05`` for ``lambda >= 3H`` and ``t_r = 2 eta / (rho_i g H)``.
Carried at speed ``u`` the anomaly therefore decays over ``L = u t_r / c`` along the flow. The ratio carries no
viscosity information; the decay length does. Along every radar track segment that follows the flow this script
band-passes the radar thickness anomaly to ``3H <= lambda <= 6H``, follows the band's rms amplitude downstream in
windows, fits the e-folding length ``L``, and converts it to ``t_r = c L / u`` and ``eta = t_r rho_i g H / 2``.
Features created by melt downstream bias ``L`` long (eta high); the sign of the fitted slope says which dominates.

Reads the OPR picks with the ATM-matched flotation thickness (``pig.compare_radar_thickness``), reuses the segment
and velocity helpers of ``radar_admittance``, and compares with the n = 3 secant viscosity field of the flow
inversion (``pig_eta_field_250m_dual_20260730_t0era5``). Writes ``results/pig_radar_decay_eta.json`` and
``figures/pig_radar_decay_eta.png``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_VELOCITY=fused $PY -m pig.scripts.radar_decay_eta
"""
from __future__ import annotations

import json
import os

import stereo_melt.envsetup  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

from pig import config  # noqa: E402
from pig.scripts.radar_admittance import DS, PICKS_TAG, mean_velocity, segments  # noqa: E402
from stereo_melt.constants import rhoi  # noqa: E402

G = 9.81
YR = 365.25 * 86400.0
BAND = (3.0, 6.0)             # lambda / H kept
C_DECAY = 0.05                # slowest free-mode decay rate x t_r for lambda >= 3H (graph_melt bridging, 2026-10-31)
WIN_H = 6.0                   # rms window (in H) along the track
ALONG = 0.8                   # |u_par| / |u| for a segment to count as along-flow
ETA_FIELD = "pig_eta_field_250m_dual_20260730_t0era5.npz"


def bandpass(z, ds, H, band):
    """Fourier band-pass of a detrended series to ``band[0] H <= lambda <= band[1] H``."""
    n = z.size
    w = np.hanning(n)
    Z = np.fft.rfft((z - np.polyval(np.polyfit(np.arange(n), z, 1), np.arange(n))) * w)
    lam = np.full(Z.size, np.inf)
    f = np.fft.rfftfreq(n, ds)
    lam[1:] = 1.0 / f[1:]
    keep = (lam >= band[0] * H) & (lam <= band[1] * H)
    return np.fft.irfft(Z * keep, n) / np.maximum(w, 0.2)


def eta_interp():
    z = np.load(config.PROCESSED_DIR / ETA_FIELD)
    x, y, eta = z["x"].astype(float), z["y"].astype(float), np.asarray(z["eta_pas"], float)
    if y[0] > y[-1]:
        y, eta = y[::-1], eta[::-1]
    return RegularGridInterpolator((y, x), np.log10(np.where(eta > 0, eta, np.nan)), bounds_error=False,
                                   fill_value=np.nan)


def main() -> int:
    p = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{PICKS_TAG}.parquet")
    p = p[np.isfinite(p.H_hydro_C) & np.isfinite(p.thickness) & (p.quality <= 2)]
    segs = list(segments(p))
    vel = mean_velocity(segs)
    log_eta = eta_interp()
    rows = []
    for s, (vx, vy) in zip(segs, vel):
        if not (np.isfinite(vx) and np.isfinite(vy)):
            continue
        speed = float(np.hypot(vx, vy))
        c, si = np.cos(s["ang"]), np.sin(s["ang"])
        u_par = vx * c + vy * si
        if abs(u_par) < ALONG * speed or speed < 300.0:
            continue
        hr, hh = s["hr"], s["hh"]
        if u_par < 0:                                     # orient the track downstream
            hr, hh = hr[::-1], hh[::-1]
        H = float(np.mean(hr))
        br = bandpass(hr, DS, H, BAND)
        bh = bandpass(hh, DS, H, BAND)
        win = max(8, int(round(WIN_H * H / DS)))
        n_win = br.size // win
        if n_win < 3:
            continue
        xs, ar, ah = [], [], []
        for j in range(n_win):
            sl = slice(j * win, (j + 1) * win)
            xs.append((j + 0.5) * win * DS)
            ar.append(np.sqrt(np.mean(br[sl] ** 2)))
            ah.append(np.sqrt(np.mean(bh[sl] ** 2)))
        xs, ar, ah = np.array(xs), np.array(ar), np.array(ah)
        slope, icpt = np.polyfit(xs, np.log(ar), 1)        # d ln A / dx; decay = -slope
        coh = float(np.corrcoef(br, bh)[0, 1])
        L = -1.0 / slope if slope < 0 else np.inf
        t_r = C_DECAY * L / abs(u_par) if np.isfinite(L) else np.inf          # yr
        eta = t_r * YR * rhoi * G * H / 2 if np.isfinite(t_r) else np.inf
        rows.append(dict(frame=str(s["frame"]), year=int(s["year"]), x=float(s["x"]), y=float(s["y"]),
                         length_km=float(hr.size * DS / 1e3), H_m=H, speed=speed, along=float(abs(u_par) / speed),
                         rms_3_6H_m=float(np.sqrt(np.mean(br ** 2))), ratio_flot_radar=float(np.sqrt(np.mean(bh ** 2)) /
                         max(np.sqrt(np.mean(br ** 2)), 1e-9)), corr_flot_radar=coh,
                         dlnA_dx_per_km=float(slope * 1e3), L_km=float(L / 1e3) if np.isfinite(L) else None,
                         t_r_yr=float(t_r) if np.isfinite(t_r) else None,
                         log10_eta_decay=float(np.log10(eta)) if np.isfinite(eta) else None,
                         log10_eta_flow=float(log_eta((s["y"], s["x"]))), n_windows=int(n_win)))
    t = pd.DataFrame(rows)
    print(f"{len(segs)} segments; {len(t)} along the flow (|u_par| >= {ALONG:g} |u|, speed >= 300 m/yr), "
          f"{t.length_km.sum():.0f} km", flush=True)
    dec = t[np.isfinite(t.dlnA_dx_per_km)]
    print(f"d ln A / dx (per km) in the {BAND[0]:g}-{BAND[1]:g}H band: median {dec.dlnA_dx_per_km.median():+.3f}, "
          f"IQR {dec.dlnA_dx_per_km.quantile(0.25):+.3f}..{dec.dlnA_dx_per_km.quantile(0.75):+.3f}; "
          f"{int((dec.dlnA_dx_per_km < 0).sum())} of {len(dec)} decay downstream", flush=True)
    # pooled: every window's log amplitude against travel time x / u, decay rate = C_DECAY / t_r
    g = dec[dec.dlnA_dx_per_km < 0]
    if len(g):
        print(f"decaying segments: L median {g.L_km.median():.0f} km, t_r median {g.t_r_yr.median():.2f} yr, "
              f"log10 eta {g.log10_eta_decay.median():.2f} (flow inversion at the same places "
              f"{g.log10_eta_flow.median():.2f}); flotation/radar rms ratio {g.ratio_flot_radar.median():.2f}, "
              f"corr {g.corr_flot_radar.median():.2f}", flush=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = config.RESULTS_DIR / "pig_radar_decay_eta.json"
    out.write_text(json.dumps({"band_H": BAND, "c_decay": C_DECAY, "window_H": WIN_H, "segments": rows}, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].hist(dec.dlnA_dx_per_km, bins=25, color="0.6")
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].set_xlabel(f"d ln A / dx (per km), radar thickness {BAND[0]:g}-{BAND[1]:g}H band")
    ax[0].set_ylabel("along-flow segments")
    ax[1].scatter(dec.speed, dec.dlnA_dx_per_km, c=dec.corr_flot_radar, cmap="viridis", vmin=0, vmax=1, s=28)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("speed (m/yr)")
    ax[1].set_ylabel("d ln A / dx (per km)")
    ax[1].set_title("colour: corr(flotation, radar) in band", fontsize=10)
    if len(g):
        ax[2].scatter(g.log10_eta_flow, g.log10_eta_decay, s=30, color="C0")
        lim = [12.5, 15.5]
        ax[2].plot(lim, lim, "k-", lw=0.8)
        ax[2].set_xlim(lim)
        ax[2].set_ylim(lim)
    ax[2].set_xlabel("log10 eta, flow inversion (n = 3 secant)")
    ax[2].set_ylabel("log10 eta, along-flow decay")
    fig.suptitle("PIG: viscosity from the downstream decay of inherited thickness anomalies (OPR radar)")
    fig.tight_layout()
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "pig_radar_decay_eta.png", dpi=130)
    print(f"wrote {out} and figures/pig_radar_decay_eta.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
