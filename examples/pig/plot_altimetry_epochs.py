"""PIG: what the altimetry epochs add -- coverage, and the Eulerian melt with and without them.

Reads the month-range stacks of ``pig.build_altimetry_stack`` and the Eulerian
runs of ``pig.compare_accretion_drafts`` (``eulerian`` = DEM strips only;
``eulerian_alt`` = + CryoSat-2 swath (EOLIS, referenced per pass) + ICESat-2,
unedited (``PIG_ALT_EDIT_K=0``); ``eulerian_alt4`` = the same edited against
the strips' own scatter, k = 4, the merge default); nothing is re-solved. Runs
that are not on disk are skipped.

1. ``pig_altimetry_coverage``  epochs per quarter by source; observations per pixel by source
2. ``pig_altimetry_melt``      melt maps, difference from DEM-only, half-stack noise maps
3. ``pig_altimetry_trunk``     the fast trunk, same panels

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.plot_altimetry_epochs
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, f"{_REPO}/examples")
sys.path.insert(0, f"{_REPO}/src")
os.environ.setdefault("PIG_VELOCITY", "fused")
os.environ.pop("PIG_ALT_STACKS", None)          # the DEM stack here is the strips alone

from stereo_melt import envsetup  # noqa: F401,E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402

from pig import config  # noqa: E402
from pig.plot_accretion_drafts import (INK, INK2, LIN, PX_KM2, RHO_I, SLOT, TRUNK, local_sigma,  # noqa: E402
                                       map_panel, melt_colorbar, style)

TAG = "is2ctempo_sheltilt_qcey"
P, FIG = config.PROCESSED_DIR, config.FIGURES_DIR
RUNS = (("eulerian", "DEM strips only"), ("eulerian_alt", "+ altimetry, unedited"),
        ("eulerian_alt4", "+ altimetry, edited against the strips"))
SOURCES = (("DEM strips", SLOT[0]), ("CryoSat-2 swath (EOLIS)", SLOT[1]), ("ICESat-2", SLOT[2]))


def run(method: str, split: str):
    p = P / f"pig_accretion_draft_250m_{TAG}_{method}_{split}.nc"
    return xr.open_dataset(p).melt_rate.values if p.exists() else None


def altstack(src: str):
    from pig.run_melt import load_basin_stack_file
    files = sorted(P.glob(f"pig_altstack_250m_{TAG}_{src}_[0-9]*.nc"))
    if not files:
        return None
    a = xr.concat([load_basin_stack_file(f) for f in files], dim="time").sortby("time")
    a = a.sel(time=slice(np.datetime64(config.START_TIME), np.datetime64(config.END_TIME)))
    _, uniq = np.unique(a.dem_id.values, return_index=True)
    return a.isel(time=np.sort(uniq))


def fig_coverage(dem, alts, shelf):
    stacks = [dem] + alts
    fig = plt.figure(figsize=(15, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.35])
    ax = fig.add_subplot(gs[0, :])
    q = pd.period_range(config.START_TIME, config.END_TIME, freq="Q")
    bottom = np.zeros(q.size)
    for (name, c), st in zip(SOURCES, stacks):
        if st is None:
            continue
        n = pd.Series(1, index=pd.to_datetime(st.time.values).to_period("Q")).groupby(level=0).sum()
        v = n.reindex(q, fill_value=0).values
        ax.bar(q.to_timestamp(), v, width=80, bottom=bottom, color=c, label=f"{name}: {st.sizes['time']} epochs",
               edgecolor="white", linewidth=0.5)
        bottom += v
    ax.set_ylabel("epochs per quarter", color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax, "y")
    ys, xs = np.where(shelf)
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    im = None
    for i, ((name, _), st) in enumerate(zip(SOURCES, stacks)):
        ax = fig.add_subplot(gs[1, i])
        if st is None:
            ax.axis("off")
            continue
        cnt = np.isfinite(st.values).sum(axis=0).astype(float)
        cnt = np.where(shelf & (cnt > 0), cnt, np.nan)
        im = ax.imshow(cnt[r0:r1, c0:c1], norm=LogNorm(1, 300), cmap="viridis", interpolation="nearest")
        med = np.nanmedian(cnt[shelf]) if np.isfinite(cnt[shelf]).any() else 0
        ax.set_title(f"{name}: observations per 250 m pixel\nshelf median {med:.0f}", fontsize=9.5, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    if im is not None:
        cb = fig.colorbar(im, ax=fig.axes[1:], shrink=0.8, pad=0.01)
        cb.set_label("epochs with data (log)", color=INK2)
    fig.suptitle("PIG shelf, 2010-2024: strips and altimetry passes as epochs of one stack", fontsize=11, color=INK)
    out = FIG / "pig_altimetry_coverage.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def flux(a, msk):
    return float(-np.nansum(np.where(msk, a, np.nan)) * PX_KM2 * 1e6 * RHO_I / 1e12)


def fig_melt(fields, common, window=None, name="pig_altimetry_melt"):
    have = [(m, t) for m, t in RUNS if m in fields]
    r0, r1, c0, c1 = window if window else (0, common.shape[0], 0, common.shape[1])
    if window is None:
        ys, xs = np.where(common)
        r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    def crop(a):
        return np.where(common, a, np.nan)[r0:r1, c0:c1]

    ncol = len(have)
    fig, axs = plt.subplots(3, ncol, figsize=(4.6 * ncol, 13.2 if window is None else 11.0),
                            constrained_layout=True, squeeze=False)
    base = fields["eulerian"]["full"]
    sig = {m: (local_sigma(fields[m]["A"], fields[m]["B"]) if "A" in fields[m] else None) for m, _ in have}
    im_m = im_d = im_s = None
    for j, (m, t) in enumerate(have):
        f = fields[m]["full"]
        sub = common[r0:r1, c0:c1]
        a = crop(f)
        acc = np.mean(a[sub] > LIN) * 100
        im_m = map_panel(axs[0, j], a, f"{t}\n{flux(f, common):.1f} Gt/yr · ḃ > +2 m/yr on {acc:.0f}% of px")
        if m == "eulerian":
            axs[1, j].axis("off")
            axs[1, j].text(0.5, 0.5, "reference", ha="center", va="center", color=INK2, transform=axs[1, j].transAxes)
        else:
            d = crop(f - base)
            im_d = map_panel(axs[1, j], d, f"{t} minus DEM-only\nrms {np.sqrt(np.nanmean(d[sub] ** 2)):.1f} m/yr",
                             norm=TwoSlopeNorm(0, -60, 60), cmap="RdBu_r")
        if sig[m] is not None:
            s = crop(sig[m])
            im_s = map_panel(axs[2, j], s, f"half-stack noise σ\nmedian {np.nanmedian(s[sub]):.1f} m/yr",
                             norm=LogNorm(3, 300), cmap="magma")
        else:
            axs[2, j].axis("off")
    melt_colorbar(fig, im_m, ax=list(axs[0]), shrink=0.85, pad=0.01,
                  label="ḃ (m ice a⁻¹), negative = melt; |ḃ| < 2 linear (dark)")
    if im_d is not None:
        cb = fig.colorbar(im_d, ax=list(axs[1]), shrink=0.85, pad=0.01)
        cb.set_label("Δḃ (m/yr): red = melts less than DEM-only", color=INK2)
    if im_s is not None:
        cb = fig.colorbar(im_s, ax=list(axs[2]), shrink=0.85, pad=0.01)
        cb.set_label("σ from the two half-stacks (m/yr, log)", color=INK2)
    fig.suptitle("PIG Eulerian melt: DEM strips alone vs with altimetry epochs"
                 + (" -- fast trunk" if window else ""), fontsize=11, color=INK)
    out = FIG / f"{name}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def main() -> int:
    from pig.run_melt import load_stack
    dem = load_stack(f"pig_stack_250m_{TAG}")
    alts = [altstack("eolis"), altstack("is2")]
    fields = {}
    for m, _ in RUNS:
        d = {s: run(m, s) for s in ("full", "A", "B")}
        if d["full"] is not None:
            fields[m] = {s: v for s, v in d.items() if v is not None}
    if "eulerian" not in fields:
        raise SystemExit("the DEM-only eulerian run is not on disk")
    common = np.ones_like(fields["eulerian"]["full"], dtype=bool)
    for d in fields.values():
        for v in d.values():
            common &= np.isfinite(v)
    shelf = np.isfinite(fields["eulerian"]["full"])
    print(f"runs: {list(fields)}; common px {int(common.sum())} ({common.sum() * PX_KM2:.0f} km2)")
    for out in (fig_coverage(dem, alts, shelf), fig_melt(fields, common),
                fig_melt(fields, common, window=TRUNK, name="pig_altimetry_trunk")):
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
