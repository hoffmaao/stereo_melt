"""PIG accretion: figures comparing the draft stack tools with the existing solvers.

Reads what ``pig.compare_accretion_drafts`` (PIG, full + half-stacks + strip
bootstrap) and ``elmer_synth/scripts/score_accretion_drafts_twin.py`` (the twin
whose true melt is <= 0) wrote; nothing is re-solved.

1. ``pig_accretion_twin_maps``      truth vs each method on the twin; any blue is error
2. ``pig_accretion_trunk_tools``    fast trunk: the per-observation tools beside the Eulerian
3. ``pig_accretion_trunk_matched``  fast trunk: each regularised method beside the Eulerian
                                    smoothed to the SAME trunk noise, and their difference
4. ``pig_accretion_by_method``      accretion by speed class, significant accretion, shelf flux
5. ``pig_accretion_flowline``       melt along a trunk flowline, Eulerian with its 2-sigma band
6. ``pig_accretion_noise_maps``     where the noise is: half-stack sigma maps

Melt panels use the workspace melt colormap (symlog), differences a linear
diverging scale; categorical series take the reference palette's slots in
order.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.plot_accretion_drafts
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

from stereo_melt import envsetup  # noqa: F401,E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from scipy import ndimage  # noqa: E402

from pig import config  # noqa: E402
from stereo_melt import stack_timeseries as sts  # noqa: E402
from stereo_melt.colormaps import add_melt_colorbar, melt_cmap, melt_norm  # noqa: E402
from stereo_melt.kinematics import flux_divergence  # noqa: E402

TAG = "is2ctempo_sheltilt_qcey"
W = f"{config.START_TIME}_{config.END_TIME}"
P, R, FIG = config.PROCESSED_DIR, config.RESULTS_DIR, config.FIGURES_DIR
TWIN = _REPO / "examples" / "elmer_synth" / "results"
TRUNK = (448, 612, 422, 576)          # rows/cols of the fast-trunk window (pig.prep_bpinn_trunk)
PX_KM2 = 0.0625
RHO_I = 918.0
LIN = 2.0     # symlog linear zone (m/yr) = the accretion threshold every metric here uses
# reference categorical palette, slots in fixed order
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"


def draft(method: str, split: str = "full") -> xr.Dataset:
    return xr.open_dataset(P / f"pig_accretion_draft_250m_{TAG}_{method}_{split}.nc")


def nan_gauss(a: np.ndarray, s: float) -> np.ndarray:
    if s <= 0:
        return a
    f = np.isfinite(a)
    num = ndimage.gaussian_filter(np.where(f, a, 0.0), s)
    den = ndimage.gaussian_filter(f.astype(float), s)
    return np.where(f, num / np.maximum(den, 1e-9), np.nan)


def local_sigma(A: np.ndarray, B: np.ndarray, size: int = 9) -> np.ndarray:
    d2 = np.where(np.isfinite(A - B), (A - B) ** 2 / 4.0, np.nan)
    w = np.isfinite(d2).astype(float)
    loc = ndimage.uniform_filter(np.nan_to_num(d2), size) / np.maximum(ndimage.uniform_filter(w, size), 1e-9)
    return np.sqrt(np.where(w > 0, loc, np.nan))


def melt_colorbar(fig, im, **kw):
    """The workspace melt colorbar, minus the ticks that crowd inside the +-LIN linear zone."""
    cb = add_melt_colorbar(fig, im, **kw)
    t = [v for v in cb.get_ticks() if v == 0 or abs(v) >= LIN]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{v:g}" for v in t])
    return cb


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def map_panel(ax, field, title, norm=None, cmap=None, extent=None):
    ax.imshow(np.where(np.isfinite(field), 0.5, np.nan), cmap="Greys", vmin=0, vmax=1, extent=extent)
    im = ax.imshow(field, cmap=cmap or melt_cmap(), norm=norm or melt_norm(vmax=300, linthresh=LIN), extent=extent,
                   interpolation="nearest")
    ax.set_title(title, fontsize=9.5, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK2)
    return im


# ------------------------------------------------------------------------------------------ inputs

def load_pig():
    from pig.run_melt import load_stack, load_velocity_on_grid
    stack = load_stack(f"pig_stack_250m_{TAG}")
    vx, vy, _ = load_velocity_on_grid(stack)
    vxm = vx.mean("time", skipna=True) if "time" in vx.dims else vx
    vym = vy.mean("time", skipna=True) if "time" in vy.dims else vy
    methods = ("eulerian", "edit", "edit_k5", "nbr", "screens", "edit_screens", "piecewise",
               "piecewise_pool", "lagrangian")
    f = {m: {s: draft(m, s).melt_rate.values for s in ("full", "A", "B")} for m in methods}
    # the ATL15 split rebuilt from the Eulerian's own terms (as in the scorer): H-bar pooled 1 km
    f["hbar_pool_1km"] = {}
    for s in ("full", "A", "B"):
        d = draft("eulerian", s)
        a_eff = d.dHdt + d.flux_div - d.melt_rate
        Hp = sts.pool_reference_surface(d.H_f_mean, 4.0, weights=d["count"])
        f["hbar_pool_1km"][s] = (d.dHdt + flux_divergence(Hp, vxm, vym) - a_eff).values
    canon_m = xr.open_dataset(R / f"pig_melt_250m_{TAG}_{W}.nc")
    canon_b = xr.open_dataset(P / f"pig_melt_bridging_250m_{TAG}_{W}.nc")
    # the same canon set as the scorer, so the common pixel set (and the bootstrap flux band) match it
    canon = {"Lagrangian path": canon_m.melt_rate_lagrangian.values,
             "monolithic v2": canon_b.monolithic_v2.values, "restored local+Helm": canon_b.restored_local_helm.values,
             "Eulerian+Helm": canon_b.eulerian_helm.values}
    spd = np.hypot(vxm, vym).values
    boot = xr.open_dataset(P / f"pig_accretion_bootstrap_250m_{TAG}_eulerian.nc")
    return f, canon, spd, vxm.values, vym.values, boot


# ------------------------------------------------------------------------------------------ figures

def fig_twin():
    z = np.load(TWIN / "accretion_drafts_twin_gpatch_steady_pigreal.npz")
    rows = {r["method"]: r for r in json.loads((TWIN / "accretion_drafts_twin_gpatch_steady_pigreal.json").read_text())}
    x, y = z["x"] / 1e3, z["y"] / 1e3
    xs = (x >= 3) & (x <= 21)
    ys = (y >= 1) & (y <= 11)
    ext = [x[xs][0], x[xs][-1], y[ys][-1], y[ys][0]]

    def crop(a):
        return a[np.ix_(ys, xs)]

    panels = [("Truth (prescribed melt)", z["truth"], None),
              ("Eulerian, error-free stack", z["eulerian_on_error-free_stack__full"], "eulerian on error-free stack"),
              ("Eulerian (production)", z["eulerian__full"], "eulerian"),
              ("5σ editing", z["edit_k5__full"], "edit_k5"),
              ("Per-strip screens", z["screens__full"], "screens"),
              ("Piecewise time model", z["piecewise__full"], "piecewise"),
              ("Piecewise + uncertainty-weighted pooling", z["piecewise_pool__full"], "piecewise_pool"),
              ("Lagrangian path (existing)", z["Lagrangian_path_[existing]__full"], "Lagrangian path [existing]"),
              ("Eulerian smoothed 0.8 km", z["eulerian,_smoothed_0.8_km__full"], "eulerian, smoothed 0.8 km")]
    fig, axs = plt.subplots(3, 3, figsize=(14.5, 7.6), constrained_layout=True)
    norm = melt_norm(vmax=30, linthresh=LIN)
    im = None
    for ax, (t, f, key) in zip(axs.flat, panels):
        sub = "" if key is None else f"\nfalse accretion {rows[key]['false_acc']:.0f}%  ·  nrmse {rows[key]['nrmse']:.2f}"
        im = map_panel(ax, crop(f), t + sub, norm=norm, extent=ext)
    melt_colorbar(fig, im, ax=list(axs.flat), shrink=0.7, pad=0.01,
                      label="ḃ (m ice a⁻¹), negative = melt; |ḃ| < 2 linear (dark)\ntruth is ≤ 0, so any blue is error")
    fig.suptitle("Twin with PIG-like strip errors (scored window, x 3–21 km, y 1–11 km)", fontsize=11, color=INK)
    out = FIG / "pig_accretion_twin_maps.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def fig_trunk_tools(f):
    r0, r1, c0, c1 = TRUNK
    panels = [("Eulerian (production)", "eulerian"), ("5σ editing", "edit_k5"), ("Neighbour editing", "nbr"),
              ("Per-strip screens", "screens"), ("Piecewise time model", "piecewise")]
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.6), constrained_layout=True)
    im = None
    for ax, (t, m) in zip(axs, panels):
        a = f[m]["full"][r0:r1, c0:c1]
        acc = np.nanmean(a[np.isfinite(a)] > 2) * 100
        im = map_panel(ax, a, f"{t}\nḃ > +2 m/yr on {acc:.0f}% of px")
    melt_colorbar(fig, im, ax=list(axs), shrink=0.85, pad=0.01,
                      label="ḃ (m ice a⁻¹), negative = melt; |ḃ| < 2 linear (dark)")
    fig.suptitle("PIG fast trunk: the per-observation tools leave the Eulerian's accretion bands in place",
                 fontsize=11, color=INK)
    out = FIG / "pig_accretion_trunk_tools.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def matched_sigma(f, method, fast):
    """Gaussian width (px) at which the smoothed Eulerian has the method's trunk noise."""
    def noise(A, B):
        d = (A - B)[fast] / 2.0
        d = d[np.isfinite(d)]
        return float(np.sqrt(np.mean(d * d)))
    target = noise(f[method]["A"], f[method]["B"])
    grid = np.array([0.0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12])
    nz = np.array([noise(nan_gauss(f["eulerian"]["A"], s), nan_gauss(f["eulerian"]["B"], s)) for s in grid])
    order = np.argsort(nz)
    return float(np.interp(target, nz[order], grid[order])), target


def fig_trunk_matched(f, spd):
    r0, r1, c0, c1 = TRUNK
    fast = np.isfinite(f["eulerian"]["full"]) & (spd >= 2000)
    rows = [("Piecewise + uncertainty-weighted pooling", "piecewise_pool"),
            ("Mean thickness pooled 1 km (rate unsmoothed)", "hbar_pool_1km"),
            ("Lagrangian path (existing)", "lagrangian")]
    fig, axs = plt.subplots(3, 3, figsize=(14.2, 13.2), constrained_layout=True)
    im_m = im_d = None
    dnorm = plt.Normalize(-60, 60)
    for i, (t, m) in enumerate(rows):
        s_px, noise = matched_sigma(f, m, fast)
        a = f[m]["full"]
        sm = nan_gauss(f["eulerian"]["full"], s_px)
        aw, sw = a[r0:r1, c0:c1], sm[r0:r1, c0:c1]
        acc_a = np.nanmean(aw[np.isfinite(aw)] > 2) * 100
        acc_s = np.nanmean(sw[np.isfinite(sw)] > 2) * 100
        im_m = map_panel(axs[i, 0], aw, f"{t}\ntrunk noise {noise:.0f} m/yr · ḃ > +2 on {acc_a:.0f}% of px")
        map_panel(axs[i, 1], sw, f"Eulerian smoothed {s_px * 0.25:.2f} km (same trunk noise)\n"
                                 f"ḃ > +2 on {acc_s:.0f}% of px")
        d = aw - sw
        ok = np.isfinite(d)
        im_d = map_panel(axs[i, 2], d, f"difference (left − middle)\nmean {np.mean(d[ok]):+.1f}, rms {np.sqrt(np.mean(d[ok] ** 2)):.1f} m/yr",
                         norm=dnorm, cmap="RdBu_r")
    melt_colorbar(fig, im_m, ax=list(axs[:, :2].flat), shrink=0.5, pad=0.01,
                      label="ḃ (m ice a⁻¹), negative = melt; |ḃ| < 2 linear (dark)")
    cb = fig.colorbar(im_d, ax=list(axs[:, 2]), shrink=0.5, pad=0.01)
    cb.set_label("method − smoothed (m ice a⁻¹); red = method melts less, blue = melts more", color=INK2)
    fig.suptitle("PIG fast trunk: each regularised method next to plain smoothing at the same noise", fontsize=11, color=INK)
    out = FIG / "pig_accretion_trunk_matched.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fig_by_method(f, canon, spd, boot):
    scores = json.loads((P / f"pig_accretion_draft_scores_{TAG}.json").read_text())
    by = {(r["method"], r["region"]): r for r in scores}
    order = [("Existing solvers", [("Eulerian (production)", "eulerian"), ("Eulerian+Helm", "Eulerian+Helm [canon]"),
                                   ("restored local+Helm", "restored local+Helm [canon]"),
                                   ("monolithic v2", "monolithic v2 [canon]"), ("Lagrangian path", "lagrangian")]),
             ("InSAR-style drafts", [("3σ editing", "edit"), ("5σ editing", "edit_k5"), ("neighbour editing", "nbr"),
                                     ("per-strip screens", "screens"), ("editing + screens", "edit_screens"),
                                     ("piecewise time model", "piecewise")]),
             ("Regularised drafts", [("piecewise + weighted pooling", "piecewise_pool"),
                                     ("mean thickness pooled 1 km", "H-bar pooled 1 km"),
                                     ("mean thickness along-flow 2 km", "H-bar along-flow 2 km")]),
             ("Reference: plain smoothing", [("Eulerian smoothed 0.5 km", "eulerian, Gaussian 0.5 km"),
                                             ("Eulerian smoothed 1 km", "eulerian, Gaussian 1 km")])]
    labels, keys, ypos, gaps = [], [], [], []
    y = 0.0
    for g, items in order:
        gaps.append((y, g))
        for lab, k in items:
            labels.append(lab)
            keys.append(k)
            ypos.append(y)
            y -= 1.0
        y -= 0.8
    ypos = np.array(ypos)
    fig, axs = plt.subplots(1, 3, figsize=(17, 8.4), sharey=True, constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.5, 1.0, 1.1]})
    classes = (("slow <0.5 km/yr", SLOT[0], "slow (<0.5 km/yr)"), ("mid 0.5-2", SLOT[1], "mid (0.5–2)"),
               ("fast >2 km/yr", SLOT[2], "fast (>2 km/yr)"))
    ax = axs[0]
    for j, (reg, c, lab) in enumerate(classes):
        xs = [by[(k, reg)]["acc2"] for k in keys]
        ax.plot(xs, ypos, "o", color=c, ms=8, mec="white", mew=1.0, label=lab, zorder=3)
    for yy, k in zip(ypos, keys):
        vals = [by[(k, reg)]["acc2"] for reg, _, _ in classes]
        ax.plot([min(vals), max(vals)], [yy, yy], color=GRID, lw=1.5, zorder=1)
    ax.set_xlabel("pixels with ḃ > +2 m/yr (%)", color=INK2)
    ax.set_title("Accretion by ice-speed class", fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    ax = axs[1]
    sig = [by[(k, "all")]["sig_acc"] for k in keys]
    for yy, v in zip(ypos, sig):
        if np.isfinite(v):
            ax.plot([0, v], [yy, yy], color=SLOT[0], lw=2, solid_capstyle="round")
            ax.plot(v, yy, "o", color=SLOT[0], ms=7, mec="white", mew=1.0)
        else:
            ax.text(0.1, yy, "no half-stacks", fontsize=8, color=INK2, va="center")
    ax.set_xlabel("shelf pixels accreting beyond 2σ (%)", color=INK2)
    ax.set_title("Significant accretion (half-stack σ)", fontsize=10.5, color=INK, loc="left")
    style(ax)
    ax = axs[2]
    flux = [by[(k, "all")]["flux"] for k in keys]
    # strip-bootstrap spread of the Eulerian flux on the scorer's common pixels
    common = np.ones_like(f["eulerian"]["full"], bool)
    for d in f.values():
        for v in d.values():
            common &= np.isfinite(v)
    for v in canon.values():
        common &= np.isfinite(v)
    reps = boot.melt_boot.values
    fb = -np.nansum(np.where(common[None], reps, 0.0), axis=(1, 2)) * PX_KM2 * 1e6 * RHO_I / 1e12
    f0 = by[("eulerian", "all")]["flux"]
    sd = float(np.std(fb, ddof=1))
    ax.axvspan(f0 - 2 * sd, f0 + 2 * sd, color=GRID, alpha=0.7, lw=0)
    ax.text(f0, ypos[-1] - 0.9, f"grey: Eulerian ±2σ\n(strip bootstrap, ±{2 * sd:.1f} Gt/yr)", fontsize=8, color=INK2,
            ha="center", va="top")
    for yy, v in zip(ypos, flux):
        ax.plot(v, yy, "o", color=SLOT[0], ms=7, mec="white", mew=1.0)
        ax.text(v + 0.4, yy, f"{v:.1f}", fontsize=8, color=INK2, va="center")
    ax.set_xlabel("melt flux on the common pixels (Gt/yr)", color=INK2)
    ax.set_title("Integrated melt", fontsize=10.5, color=INK, loc="left")
    style(ax)
    axs[0].set_yticks(ypos)
    axs[0].set_yticklabels(labels, fontsize=9.5, color=INK)
    for yg, g in gaps:
        axs[0].text(-0.02, yg + 0.55, g, transform=axs[0].get_yaxis_transform(), ha="right", fontsize=9.5,
                    color=INK2, fontweight="bold")
    n = by[("eulerian", "all")]["n"]
    fig.suptitle(f"PIG, every method on the same {n:,} floating pixels", fontsize=11, color=INK)
    out = FIG / "pig_accretion_by_method.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def trace_flowline(vx, vy, r_start, c_start, step_px=1.0, max_steps=400):
    """Streamline from a seed, downstream along the time-mean flow (rows run down the y axis)."""
    path = [(r_start, c_start)]
    r, c = float(r_start), float(c_start)
    for _ in range(max_steps):
        u = ndimage.map_coordinates(np.nan_to_num(vx), [[r], [c]], order=1)[0]
        v = ndimage.map_coordinates(np.nan_to_num(vy), [[r], [c]], order=1)[0]
        sp = np.hypot(u, v)
        if not np.isfinite(sp) or sp < 50:
            break
        c += u / sp * step_px
        r -= v / sp * step_px
        if not (0 <= r < vx.shape[0] - 1 and 0 <= c < vx.shape[1] - 1):
            break
        path.append((r, c))
    return np.array(path)


def sample(field, path):
    fin = np.isfinite(field).astype(float)
    val = ndimage.map_coordinates(np.nan_to_num(field), path.T, order=1)
    w = ndimage.map_coordinates(fin, path.T, order=1)
    return np.where(w > 0.75, val / np.maximum(w, 1e-9), np.nan)


def fig_flowline(f, spd, vx, vy, boot):
    r0, r1, c0, c1 = TRUNK
    fast = np.where(spd >= 2500, spd, 0)
    sub = fast[r0:r1, c0:c1]
    rows_fin = np.where(np.isfinite(f["eulerian"]["full"][r0:r1, c0:c1]).any(1))[0]
    rs = rows_fin.min() + 10
    cs = int(np.argmax(sub[rs]))
    path = trace_flowline(vx, vy, r0 + rs, c0 + cs)
    e_full = f["eulerian"]["full"]
    keep = np.isfinite(sample(e_full, path))
    path = path[: np.where(keep)[0].max() + 1]           # stop where the Eulerian field ends
    dist = np.arange(len(path)) * 0.25
    sd = sample(boot.melt_sd.values, path)
    series = [("Eulerian (production)", e_full, SLOT[0], 1.3),
              ("Eulerian smoothed 1 km", nan_gauss(e_full, 4.0), SLOT[1], 2.0),
              ("mean thickness pooled 1 km", f["hbar_pool_1km"]["full"], SLOT[2], 2.0),
              ("Lagrangian path", f["lagrangian"]["full"], SLOT[3], 2.0)]
    fig, axs = plt.subplots(1, 2, figsize=(16.5, 5.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 2.4]})
    pad = 12
    m0, m1 = int(max(path[:, 0].min() - pad, 0)), int(min(path[:, 0].max() + pad, e_full.shape[0]))
    n0, n1 = int(max(path[:, 1].min() - pad, 0)), int(min(path[:, 1].max() + pad, e_full.shape[1]))
    im = map_panel(axs[0], e_full[m0:m1, n0:n1], "Eulerian ḃ along the trunk, with the flowline (● = start)")
    axs[0].plot(path[:, 1] - n0, path[:, 0] - m0, color=INK, lw=1.6)
    axs[0].plot(path[0, 1] - n0, path[0, 0] - m0, "o", color=INK, ms=6)
    melt_colorbar(fig, im, ax=axs[0], shrink=0.8, pad=0.01, label="ḃ (m ice a⁻¹); |ḃ| < 2 linear")
    ax = axs[1]
    e = sample(e_full, path)
    ax.fill_between(dist, e - 2 * sd, e + 2 * sd, color=GRID, alpha=0.8, lw=0,
                    label="Eulerian ±2σ (strip bootstrap)")
    ax.axhline(0, color=INK2, lw=0.8)
    for lab, fld, c, lw in series:
        ax.plot(dist, sample(fld, path), color=c, lw=lw, label=lab)
    pos = e > 2
    sig = e - 2 * sd > 0
    ax.set_xlabel("distance downstream from the start (km)", color=INK2)
    ax.set_ylabel("ḃ (m ice a⁻¹), negative = melt", color=INK2)
    ax.set_title(f"Melt along the flowline: the Eulerian accretes on {pos.mean() * 100:.0f}% of the path, but its "
                 f"±2σ band clears zero on only {sig.mean() * 100:.0f}%", fontsize=10.5, color=INK, loc="left")
    ax.set_xlim(0, dist[-1])
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2)
    style(ax, grid_axis="y")
    out = FIG / "pig_accretion_flowline.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def fig_noise(f, spd):
    panels = [("Eulerian (production)", "eulerian"), ("Lagrangian path", "lagrangian"),
              ("piecewise + weighted pooling", "piecewise_pool"), ("mean thickness pooled 1 km", "hbar_pool_1km")]
    ref = f["eulerian"]["full"]
    ys, xs = np.where(np.isfinite(ref))
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    fig, axs = plt.subplots(1, 4, figsize=(19, 5.2), constrained_layout=True)
    norm = LogNorm(1, 300)
    im = None
    for ax, (t, m) in zip(axs, panels):
        s = local_sigma(f[m]["A"], f[m]["B"])
        okf = np.isfinite(s) & (spd >= 2000)
        oks = np.isfinite(s) & (spd < 500)
        im = map_panel(ax, s[r0:r1, c0:c1], f"{t}\nmedian σ: fast {np.median(s[okf]):.0f}, slow {np.median(s[oks]):.1f} m/yr",
                       norm=norm, cmap="Blues")
    cb = fig.colorbar(im, ax=list(axs), shrink=0.8, pad=0.01)
    cb.set_label("noise σ of the full-stack map (m/yr, from disjoint half-stacks)", color=INK2)
    fig.suptitle("Where the noise is", fontsize=11, color=INK)
    out = FIG / "pig_accretion_noise_maps.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> int:
    outs = [fig_twin()]
    print(f"wrote {outs[-1]}", flush=True)
    f, canon, spd, vx, vy, boot = load_pig()
    for fn, args in ((fig_trunk_tools, (f,)), (fig_trunk_matched, (f, spd)), (fig_by_method, (f, canon, spd, boot)),
                     (fig_flowline, (f, spd, vx, vy, boot)), (fig_noise, (f, spd))):
        outs.append(fn(*args))
        print(f"wrote {outs[-1]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
