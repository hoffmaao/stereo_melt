"""PIG: which FORM of non-hydrostatic response does the radar support, at the flow-inversion fluidity?

Along the floating radar segments of ``pig.scripts.radar_admittance`` the ratio of
flotation thickness (ATM lidar) to radar thickness is measured twice: ``S_hr / S_rr``
(biased LOW by radar noise) and ``S_hh / S_rh`` (biased HIGH by flotation noise); the
truth lies between. Candidates carry NO fitted scale -- the viscosity is the flow
inversion's (``pig_eta_field``) at each segment:

  advected   Stubblefield steady layer, advection parameter from the flow eta (alpha_scale 1)
  adv x0.34  the same with the twin-fitted factor (reference: what the operator uses)
  static     the same layer with no advection (u = 0)
  flotation  Z = 1
  plate      1 / (1 + (k L)^4), ONE fitted flexural length L (empirical; reported with
             the rigidity it implies)

Scored by the residual of ``H_flot - Z H_radar`` over lambda/H in [2, 13], relative
to flotation, pooled and by speed / track orientation; also prints the thickness the
fluidity inversion used against the radar's.

    cd examples && $PY -m pig.scripts.radar_bridging_form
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

from pig import config  # noqa: E402
from pig.plot_accretion_drafts import INK, INK2, SLOT, style  # noqa: E402
from pig.scripts.radar_admittance import BINS, DS, PICKS_TAG, mean_velocity, segments  # noqa: E402
from stereo_melt.constants import rhoi, rhow  # noqa: E402
from stereo_melt.dynamics.bridging_restoration import _bridging_transfer  # noqa: E402

ETA = config.PROCESSED_DIR / "pig_eta_field_250m_dual_20260730_t0era5.npz"
INV = config.PROCESSED_DIR / "pig_eta_inv_inputs.npz"
BAND = (2.0, 13.0)
G = 9.81


def layer(H, u_par, u_perp, k, eta, alpha_scale):
    T, kx, _, _, _ = _bridging_transfer(2, 4096, DS, DS, H, u_par, u_perp, eta, alpha_scale, rhoi, rhow, G, 0.0, 1e-14)
    T = np.asarray(T)[0]
    kx = np.asarray(kx)
    kx = kx[0] if kx.ndim == 2 else kx
    pos = kx > 0
    return np.interp(k, kx[pos], T[pos].real) + 1j * np.interp(k, kx[pos], T[pos].imag)


def main() -> int:
    p = pd.read_parquet(config.DATA_DIR / "OPR" / f"pig_shelf_picks_vs_hydrostatic_{PICKS_TAG}.parquet")
    inv = np.load(INV)
    ix = np.rint((p.x.to_numpy() - inv["x"][0]) / (inv["x"][1] - inv["x"][0])).astype(int).clip(0, inv["x"].size - 1)
    yy = inv["y"]
    iy = np.rint((p.y.to_numpy() - yy[0]) / (yy[1] - yy[0])).astype(int).clip(0, yy.size - 1)
    p["H_inv"] = inv["H"][iy, ix]
    print("thickness used by the fluidity inversion (flotation, canon stack median, BedMachine firn) minus radar:")
    for c, g in p.groupby("collection"):
        d = (g.H_inv - g.thickness).to_numpy()
        d = d[np.isfinite(d)]
        print(f"   {c[:4]}: median {np.median(d):+6.1f} m ({np.median(d) / np.median(g.thickness) * 100:+.1f} %), "
              f"NMAD {1.4826 * np.median(np.abs(d - np.median(d))):.0f} m, n {d.size}")

    q = p[np.isfinite(p.H_hydro_C) & np.isfinite(p.thickness) & (p.quality <= 2)]
    segs = list(segments(q))
    vel = mean_velocity(segs)
    z = np.load(ETA)
    ex, ey, eta = z["x"], z["y"], z["eta_pas"]
    names = ["advected", "adv x0.34", "static", "flotation"]
    nb = BINS.size - 1
    S = {k: np.zeros(nb, complex) for k in ("rr", "hh", "hr")}
    TH = {n: np.zeros(nb, complex) for n in names}
    wsum = np.zeros(nb)
    rows, spec = [], []
    for s, (vx, vy) in zip(segs, vel):
        e = float(eta[np.abs(ey - s["y"]).argmin(), np.abs(ex - s["x"]).argmin()])
        if not (np.isfinite(e) and np.isfinite(vx)):
            continue
        n = s["hr"].size
        t = np.arange(n)
        hr = s["hr"] - np.polyval(np.polyfit(t, s["hr"], 1), t)
        hh = s["hh"] - np.polyval(np.polyfit(t, s["hh"], 1), t)
        w = np.hanning(n)
        R, Hh = np.fft.rfft(hr * w)[1:], np.fft.rfft(hh * w)[1:]
        k = 2 * np.pi * np.fft.rfftfreq(n, DS)[1:]
        Hm = float(np.mean(s["hr"]))
        lam = 2 * np.pi / k / Hm
        c, si = np.cos(s["ang"]), np.sin(s["ang"])
        up, uq = vx * c + vy * si, -vx * si + vy * c
        T = {"advected": layer(Hm, up, uq, k, e, 1.0), "adv x0.34": layer(Hm, up, uq, k, e, 0.34),
             "static": layer(Hm, 0.0, 0.0, k, e, 1.0), "flotation": np.ones(k.size, complex)}
        band = (lam > BAND[0]) & (lam < BAND[1])
        b = np.digitize(lam, BINS) - 1
        ok = (b >= 0) & (b < nb)
        for key, val in (("rr", np.abs(R) ** 2), ("hh", np.abs(Hh) ** 2), ("hr", Hh * np.conj(R))):
            np.add.at(S[key], b[ok], val[ok])
        for nme in names:
            np.add.at(TH[nme], b[ok], (T[nme] * np.abs(R) ** 2)[ok])
        np.add.at(wsum, b[ok], (np.abs(R) ** 2)[ok])
        spec.append((k[band], R[band], Hh[band]))
        rows.append(dict(speed=float(np.hypot(vx, vy)), eta=e, H=Hm,
                         along=abs(np.cos(s["ang"] - np.arctan2(vy, vx))),
                         **{nme: float(np.sum(np.abs(Hh[band] - T[nme][band] * R[band]) ** 2)) for nme in names},
                         tot=float(np.sum(np.abs(Hh[band]) ** 2))))
    t = pd.DataFrame(rows)
    # one-parameter plate: pooled best flexural length
    Ls = np.geomspace(50.0, 5000.0, 60)
    mis = [sum(float(np.sum(np.abs(Hh - R / (1 + (k * L) ** 4)) ** 2)) for k, R, Hh in spec) for L in Ls]
    L = float(Ls[int(np.argmin(mis))])
    t["plate"] = [float(np.sum(np.abs(Hh - R / (1 + (k * L) ** 4)) ** 2)) for k, R, Hh in spec]
    names_all = names + ["plate"]
    print(f"\n{len(t)} segments; flow-inversion eta at them: median {t.eta.median():.2e} Pa s "
          f"(IQR {t.eta.quantile(.25):.1e}..{t.eta.quantile(.75):.1e})")
    print(f"plate: best flexural length L = {L:.0f} m (wavelength 2 pi L = {2 * np.pi * L / 1e3:.1f} km, "
          f"{2 * np.pi * L / t.H.median():.1f} H); elastic-equivalent rigidity rho_w g L^4 = {rhow * G * L ** 4:.1e} N m")
    print("residual power of (flotation - Z x radar), lambda/H 2-13, relative to Z = 1 (lower = better):")
    groups = {"all": np.ones(len(t), bool), "fast >2 km/yr": t.speed > 2000, "slow": t.speed <= 2000,
              "along flow": t.along > 0.7, "across flow": t.along < 0.4}
    res = {"plate_L_m": L, "eta_median": float(t.eta.median()), "scores": {}}
    for gname, m in groups.items():
        m = np.asarray(m)
        sc = {nme: float(t.loc[m, nme].sum() / t.loc[m, "flotation"].sum()) for nme in names_all}
        res["scores"][gname] = sc
        print(f"   {gname:14s} ({int(m.sum()):2d} seg): " + "  ".join(f"{nme} {v:.2f}" for nme, v in sc.items()))
    mid = np.sqrt(BINS[:-1] * BINS[1:])
    good = (mid > 1.5) & (S["rr"].real > 0)
    z_lo = np.abs(S["hr"]) / S["rr"].real
    z_hi = S["hh"].real / np.abs(S["hr"])
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.fill_between(mid[good], z_lo[good], np.minimum(z_hi[good], 3), color=SLOT[0], alpha=0.25,
                    label="radar/ATM: between the two noise-biased estimates")
    ax.plot(mid[good], z_lo[good], color=SLOT[0], lw=1)
    for nme, col, ls in (("advected", SLOT[1], "-"), ("adv x0.34", SLOT[1], "--"), ("static", SLOT[2], "-")):
        ax.plot(mid[good], np.abs(TH[nme][good] / wsum[good]), color=col, ls=ls, label=f"{nme} layer, flow-inversion eta")
    Hmed = t.H.median()
    ax.plot(mid[good], 1 / (1 + (2 * np.pi / (mid[good] * Hmed) * L) ** 4), color=SLOT[3], label=f"plate, L = {L:.0f} m (fitted)")
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("wavelength / ice thickness", color=INK2)
    ax.set_ylabel("flotation thickness / radar thickness", color=INK2)
    ax.set_title("PIG: forms of the non-hydrostatic response vs radar (no fitted fluidity)", fontsize=10, color=INK,
                 loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax, "y")
    path = config.BASIN_DIR / "figures" / "pig_radar_bridging_form.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    res["lambda_over_H"] = mid[good].round(2).tolist()
    res["Z_low"], res["Z_high"] = z_lo[good].round(3).tolist(), z_hi[good].round(3).tolist()
    for nme in names:
        res[f"T_{nme}"] = np.abs(TH[nme][good] / wsum[good]).round(3).tolist()
    (config.RESULTS_DIR / "pig_radar_bridging_form.json").write_text(json.dumps(res, indent=1))
    print("lambda/H: Z_low..Z_high | advected | adv x0.34 | static")
    for i in np.flatnonzero(good):
        print(f"   {mid[i]:5.1f}: {z_lo[i]:.2f}..{min(z_hi[i], 9.99):.2f} | {abs(TH['advected'][i] / wsum[i]):.2f} | "
              f"{abs(TH['adv x0.34'][i] / wsum[i]):.2f} | {abs(TH['static'][i] / wsum[i]):.2f}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PIG_VELOCITY", "fused")
    raise SystemExit(main())
