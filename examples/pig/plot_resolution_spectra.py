"""PIG: where the melt products' resolution limits come from -- signal and noise spectra.

For a run of ``pig.compare_accretion_drafts`` (full stack + two interleaved half
stacks), the radial PSD of the full-stack melt is signal + noise and
``PSD[A - B] / 4`` is the noise of the full stack (``pig.plot_noise_floor``);
lambda(SNR=1) is where their difference falls below the noise. This plots both
spectra for the canon and corrected Eulerian and Lagrangian runs, lists the
crossing over the whole shelf and per speed class, and, for the Eulerian (whose
runs keep their terms), splits the noise into the dH/dt and flux-divergence
terms -- which term limits resolution, at which scale.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.plot_resolution_spectra
"""
from __future__ import annotations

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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from pig import config  # noqa: E402
from pig.plot_accretion_drafts import INK, INK2, SLOT, style  # noqa: E402
from pig.plot_noise_floor import crossing  # noqa: E402
from stereo_melt.spectra import radial_psd  # noqa: E402

TAG = "is2ctempo_sheltilt_qcey"
FIX = f"{TAG}_graph_tilt_tidetime"
RUNS = (("eulerian", TAG, "Eulerian, canon"), ("eulerian", FIX, "Eulerian, exact tilt + re-timed tides"),
        ("eulerian_alt4", TAG, "Eulerian, + edited altimetry"),
        ("lagrangian", TAG, "Lagrangian path, canon"), ("lagrangian", FIX, "Lagrangian path, exact tilt + re-timed tides"))
PSD_KW = dict(dx_km=0.25, taper_px=6, fmin=1 / 40)


def load(method, tag, var="melt_rate"):
    p = config.PROCESSED_DIR
    return {s: xr.open_dataset(p / f"pig_accretion_draft_250m_{tag}_{method}_{s}.nc")[var].values
            for s in ("full", "A", "B")}


def spectra(d, mask):
    ys, xs = np.where(mask)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    m = mask[sl]
    k, pf, _ = radial_psd(np.nan_to_num(d["full"][sl]), m, **PSD_KW)
    _, pd_, _ = radial_psd(np.nan_to_num((d["A"] - d["B"])[sl]), m, **PSD_KW)
    pn = pd_ / 4.0
    snr = (pf - pn) / pn
    kc = crossing(k, snr)
    return k, pf, pn, snr, (1.0 / kc if np.isfinite(kc) else np.nan)


def main() -> int:
    from pig.run_melt import load_stack, load_velocity_on_grid
    runs = {lab: load(m, t) for m, t, lab in RUNS}
    common = np.ones_like(next(iter(runs.values()))["full"], bool)
    for d in runs.values():
        for v in d.values():
            common &= np.isfinite(v)
    st = load_stack(f"pig_stack_250m_{TAG}")
    vx, vy, _ = load_velocity_on_grid(st)
    spd = np.hypot(vx.mean("time"), vy.mean("time")).values
    regions = {"shelf": common, "slow < 0.5 km/yr": common & (spd < 500), "fast > 2 km/yr": common & (spd > 2000)}
    table = {}
    for lab, d in runs.items():
        table[lab] = {r: spectra(d, m)[4] for r, m in regions.items()}
        print(f"  {lab:46s} " + "  ".join(f"{r}: {v:5.2f} km" for r, v in table[lab].items()), flush=True)

    # Eulerian noise by term: dH/dt vs flux divergence (melt = dHdt + flux_div - SMB)
    terms = {}
    for tag, lab in ((TAG, "canon"), (FIX, "exact tilt + re-timed tides")):
        for var in ("dHdt", "flux_div"):
            k, pf, pn, _, _ = spectra(load("eulerian", tag, var), common)
            terms[(lab, var)] = (k, pf, pn)

    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)
    panels = (("Eulerian", [0, 1, 2]), ("Lagrangian path", [3, 4]))
    for col, (title, idx) in enumerate(panels):
        ax, bx = axs[0, col], axs[1, col]
        for j, i in enumerate(idx):
            m, t, lab = RUNS[i]
            k, pf, pn, snr, lam = spectra(runs[lab], common)
            wl = 1.0 / k
            sig = pf - pn
            ax.loglog(wl, np.where(sig > 0, sig, np.nan), color=SLOT[j], lw=2, label=f"{lab}: signal")
            ax.loglog(wl, pn, color=SLOT[j], lw=1.5, ls="--", label="noise (half-stack)")
            bx.semilogx(wl, snr, color=SLOT[j], lw=2, label=f"{lab}: lambda(SNR=1) {lam:.2f} km")
            if np.isfinite(lam):
                bx.axvline(lam, color=SLOT[j], lw=0.8, ls=":")
        for a in (ax, bx):
            a.invert_xaxis()
            style(a, "both")
        ax.set_title(f"{title}: power spectra of the melt map (shelf, {common.sum() * 0.0625:.0f} km2)",
                     fontsize=10, color=INK)
        ax.set_ylabel("PSD of b (m/yr)^2 km^2", color=INK2)
        ax.legend(fontsize=7, frameon=False)
        bx.axhline(1.0, color=INK2, lw=0.8)
        bx.set_ylim(-0.5, 12)
        bx.set_xlabel("wavelength (km)", color=INK2)
        bx.set_ylabel("signal / noise", color=INK2)
        bx.legend(fontsize=7, frameon=False)
    ax, bx = axs[0, 2], axs[1, 2]
    for j, lab in enumerate(("canon", "exact tilt + re-timed tides")):
        for var, ls in (("dHdt", "-"), ("flux_div", "--")):
            k, pf, pn = terms[(lab, var)]
            ax.loglog(1 / k, pn, color=SLOT[j], ls=ls, lw=1.8, label=f"{lab}: {'dH/dt' if var == 'dHdt' else 'div(H u)'} noise")
    ax.invert_xaxis()
    style(ax, "both")
    ax.set_title("Eulerian noise by term (half-stack)", fontsize=10, color=INK)
    ax.set_ylabel("noise PSD (m/yr)^2 km^2", color=INK2)
    ax.legend(fontsize=7, frameon=False)
    k, _, pn_d = terms[("canon", "dHdt")]
    _, _, pn_f = terms[("canon", "flux_div")]
    bx.semilogx(1 / k, pn_f / pn_d, color=SLOT[0], lw=2, label="canon")
    k2, _, pn_d2 = terms[("exact tilt + re-timed tides", "dHdt")]
    _, _, pn_f2 = terms[("exact tilt + re-timed tides", "flux_div")]
    bx.semilogx(1 / k2, pn_f2 / pn_d2, color=SLOT[1], lw=2, label="exact tilt + re-timed tides")
    bx.set_yscale("log")
    bx.axhline(1.0, color=INK2, lw=0.8)
    bx.invert_xaxis()
    style(bx, "both")
    bx.set_xlabel("wavelength (km)", color=INK2)
    bx.set_ylabel("noise PSD: div(H u) / dH/dt", color=INK2)
    bx.legend(fontsize=7, frameon=False)
    fig.suptitle("PIG melt: what sets the resolution limit (signal and half-stack noise spectra)", fontsize=11, color=INK)
    out = config.FIGURES_DIR / "pig_resolution_spectra.png"
    fig.savefig(out, dpi=140)
    (config.RESULTS_DIR / "pig_resolution_lambda.json").write_text(json.dumps(table, indent=1))
    print(f"wrote {out}")
    # numbers for the text
    for lab in ("canon", "exact tilt + re-timed tides"):
        k, _, d_ = terms[(lab, "dHdt")]
        _, _, f_ = terms[(lab, "flux_div")]
        for wl in (20.0, 5.0, 2.0, 1.0, 0.6):
            i = int(np.argmin(np.abs(1 / k - wl)))
            print(f"  {lab:28s} {wl:4.1f} km: noise div(Hu)/dHdt = {f_[i] / d_[i]:6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
