"""PIG: does flotation thickness follow radar thickness the way the bridging transfer says?

For melt-driven thickness anomalies the bridging operator's transfer
``T(k) = G_h / (f_b (G_h - G_s))`` is exactly the ratio of the thickness read from
the surface by flotation to the true thickness. Radar measures the true thickness;
the ATM lidar on the same aircraft, at the same time, gives the flotation thickness
``r (f - d)``. Along each continuous floating stretch of track their cross-spectrum
gives the empirical admittance ``Z(k) = S_hr / S_rr`` (flotation over radar; unbiased
by noise in the flotation series) and the coherence, binned in lambda/H. The theory
curve is ``T`` evaluated along each segment's track direction with its own mean
thickness and velocity (rotated into the track frame), ``alpha_scale`` 0.34 (the E1b
calibration) and 1.0 (raw theory), weighted like the data.

Input: ``pig.compare_radar_thickness``'s parquet (radar picks with the ATM-matched
flotation thickness ``H_hydro_C``). Writes ``results/pig_radar_admittance.json`` and
``figures/pig_radar_admittance.png``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.scripts.radar_admittance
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
import xarray as xr  # noqa: E402

from pig import config  # noqa: E402
from pig.plot_accretion_drafts import INK, INK2, SLOT, style  # noqa: E402
from stereo_melt.constants import rhoi, rhow  # noqa: E402
from stereo_melt.dynamics.bridging_restoration import _bridging_transfer  # noqa: E402

PICKS_TAG = "is2ctempo_sheltilt_qcey_graph_tilt_tidetime"
DS = 50.0                     # along-track resampling (m); ATM nadir blocks are ~55 m apart
MIN_LEN = 10_000.0            # shortest segment (m)
MAX_GAP = 150.0               # a larger jump between picks starts a new segment (m)
BINS = np.geomspace(0.5, 40.0, 22)   # lambda / H


def segments(p: pd.DataFrame):
    """Continuous along-track stretches with both thicknesses, resampled every DS."""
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
            ang = np.arctan2(gy[-1] - gy[0], gx[-1] - gx[0])
            yield dict(hr=hr, hh=hh, x=gx.mean(), y=gy.mean(), ang=ang, frame=g.frame.iloc[0],
                       year=pd.Timestamp(g.time.iloc[0]).year)


def mean_velocity(segs):
    """Time-mean fused velocity (m/yr) at each segment's centre."""
    from pig.run_melt import load_velocity_on_grid
    mask = xr.open_dataset(config.PROCESSED_DIR / f"pig_min_extent_250m_{PICKS_TAG}_{config.START_TIME}_"
                           f"{config.END_TIME}.nc")["min_extent_mask"]
    t = pd.date_range("2015-06-01", "2022-06-01", freq="365D")
    tmpl = xr.DataArray(np.zeros((t.size, mask.y.size, mask.x.size), np.float32), dims=("time", "y", "x"),
                        coords={"time": t, "y": mask.y, "x": mask.x})
    vx, vy, _ = load_velocity_on_grid(tmpl)
    vx = vx.mean("time") if "time" in vx.dims else vx
    vy = vy.mean("time") if "time" in vy.dims else vy
    out = []
    for s in segs:
        out.append((float(vx.interp(x=s["x"], y=s["y"]).values), float(vy.interp(x=s["x"], y=s["y"]).values)))
    return out


def transfer_along(H, u_par, u_perp, k, alpha_scale):
    """T at along-track wavenumbers ``k`` (rad/m) for flow (u_par, u_perp) in the track frame."""
    n = 4096
    T, kx, ky, _, _ = _bridging_transfer(2, n, DS, DS, H, u_par, u_perp, 1e14, alpha_scale, rhoi, rhow, 9.81,
                                         0.0, 1e-14)
    T, kx = np.asarray(T)[0], np.asarray(kx)[0] if np.ndim(kx) == 2 else np.asarray(kx)
    pos = kx > 0
    return np.interp(k, kx[pos], T[pos].real) + 1j * np.interp(k, kx[pos], T[pos].imag)


def main() -> int:
    p = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{PICKS_TAG}.parquet")
    p = p[np.isfinite(p.H_hydro_C) & np.isfinite(p.thickness) & (p.quality <= 2)]
    segs = list(segments(p))
    print(f"{len(segs)} segments >= {MIN_LEN / 1e3:g} km, {sum(s['hr'].size for s in segs) * DS / 1e3:.0f} km of track",
          flush=True)
    vel = mean_velocity(segs)
    nb = BINS.size - 1
    acc = {k: np.zeros(nb, complex if k == "hr" else float) for k in ("rr", "hh", "hr")}
    th = {a: np.zeros(nb, complex) for a in (0.34, 1.0)}
    wsum = np.zeros(nb)
    nseg = np.zeros(nb, int)
    for s, (vx, vy) in zip(segs, vel):
        hr, hh = s["hr"] - np.polyval(np.polyfit(np.arange(s["hr"].size), s["hr"], 1), np.arange(s["hr"].size)), \
            s["hh"] - np.polyval(np.polyfit(np.arange(s["hh"].size), s["hh"], 1), np.arange(s["hh"].size))
        w = np.hanning(hr.size)
        R, Hh = np.fft.rfft(hr * w), np.fft.rfft(hh * w)
        k = 2 * np.pi * np.fft.rfftfreq(hr.size, DS)[1:]
        R, Hh = R[1:], Hh[1:]
        Hm = float(np.mean(s["hr"]))
        lam_H = (2 * np.pi / k) / Hm
        b = np.digitize(lam_H, BINS) - 1
        ok = (b >= 0) & (b < nb) & (2 * np.pi / k < hr.size * DS / 2)
        c, si = np.cos(s["ang"]), np.sin(s["ang"])
        u_par, u_perp = vx * c + vy * si, -vx * si + vy * c
        for a in th:
            Tk = transfer_along(Hm, u_par if np.isfinite(u_par) else 0.0, u_perp if np.isfinite(u_perp) else 0.0,
                                k, a)
            np.add.at(th[a], b[ok], Tk[ok] * np.abs(R[ok]) ** 2)
        np.add.at(acc["rr"], b[ok], np.abs(R[ok]) ** 2)
        np.add.at(acc["hh"], b[ok], np.abs(Hh[ok]) ** 2)
        np.add.at(acc["hr"], b[ok], Hh[ok] * np.conj(R[ok]))
        np.add.at(wsum, b[ok], np.abs(R[ok]) ** 2)
        for bb in np.unique(b[ok]):
            nseg[bb] += 1
    mid = np.sqrt(BINS[:-1] * BINS[1:])
    good = nseg >= 5
    Z = acc["hr"] / np.where(acc["rr"] > 0, acc["rr"], np.nan)
    coh = np.abs(acc["hr"]) ** 2 / (acc["rr"] * acc["hh"])
    T34, T10 = th[0.34] / wsum, th[1.0] / wsum
    res = {"segments": len(segs), "track_km": float(sum(s["hr"].size for s in segs) * DS / 1e3),
           "lambda_over_H": mid[good].round(3).tolist(), "n_segments": nseg[good].tolist(),
           "admittance_gain": np.abs(Z[good]).round(3).tolist(),
           "admittance_phase_deg": np.degrees(np.angle(Z[good])).round(1).tolist(),
           "coherence": coh[good].round(3).tolist(),
           "theory_gain_alpha0.34": np.abs(T34[good]).round(3).tolist(),
           "theory_gain_alpha1.0": np.abs(T10[good]).round(3).tolist()}
    (config.RESULTS_DIR / "pig_radar_admittance.json").write_text(json.dumps(res, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].semilogx(mid[good], np.abs(Z[good]), "o-", color=SLOT[0], label="radar/ATM admittance |Z|")
    ax[0].semilogx(mid[good], np.abs(T34[good]), "-", color=SLOT[1], label="transfer |T|, alpha_scale 0.34")
    ax[0].semilogx(mid[good], np.abs(T10[good]), "--", color=SLOT[1], label="transfer |T|, alpha_scale 1.0")
    ax[0].axhline(1, color=INK2, lw=0.8)
    ax[0].set_xlabel("wavelength / ice thickness", color=INK2)
    ax[0].set_ylabel("flotation thickness / radar thickness", color=INK2)
    ax[0].set_title("(a) gain", loc="left", fontsize=10, color=INK)
    ax[0].legend(frameon=False, fontsize=8)
    style(ax[0], "y")
    ax[1].semilogx(mid[good], coh[good], "o-", color=SLOT[2])
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("wavelength / ice thickness", color=INK2)
    ax[1].set_ylabel("coherence", color=INK2)
    ax[1].set_title("(b) coherence", loc="left", fontsize=10, color=INK)
    style(ax[1], "y")
    fig.suptitle(f"PIG: radar vs ATM flotation thickness along {len(segs)} track segments "
                 f"({res['track_km']:.0f} km)", fontsize=10, color=INK, x=0.01, ha="left")
    path = config.BASIN_DIR / "figures" / "pig_radar_admittance.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    for i in np.flatnonzero(good):
        print(f"  lambda/H {mid[i]:5.2f}: |Z| {abs(Z[i]):.2f} phase {np.degrees(np.angle(Z[i])):+5.0f} "
              f"coh {coh[i]:.2f} | |T| 0.34 {abs(T34[i]):.2f} 1.0 {abs(T10[i]):.2f}  ({nseg[i]} seg)", flush=True)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PIG_VELOCITY", "fused")
    raise SystemExit(main())
