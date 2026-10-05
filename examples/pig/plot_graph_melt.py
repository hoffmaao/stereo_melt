"""PIG: melt from an altimetry-graph stack against a baseline stack, map by map.

Two rows (Eulerian, Lagrangian path; the ``pig.compare_accretion_drafts`` full-stack
runs), three columns: the baseline, the graph stack, their difference. Melt panels use
the LADDIE symlog scale, the difference a linear one; fluxes are summed over the
pixels both products share inside the baseline's window-minimum extent.

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY -m pig.plot_graph_melt --tag <graph tag> [--base <tag>]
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
import xarray as xr  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from pig import config  # noqa: E402
from pig.plot_accretion_drafts import INK, map_panel  # noqa: E402
from stereo_melt.colormaps import add_melt_colorbar  # noqa: E402
from stereo_melt.constants import rhoi  # noqa: E402

BASE = "is2ctempo_sheltilt_qcey_graph_tilt_tidetime"
TAG = "is2ctempo_sheltilt_qcey_tidetime_graph_alt_is2_eolis_radar_hat1y_c2_v100_replane_maskrej"
W = f"{config.START_TIME}_{config.END_TIME}"


def melt(tag: str, method: str) -> xr.DataArray:
    return xr.open_dataset(config.PROCESSED_DIR / f"pig_accretion_draft_250m_{tag}_{method}_full.nc")["melt_rate"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--diff-max", type=float, default=20.0, help="difference colour limit (m/yr)")
    args = ap.parse_args()
    mask = xr.open_dataset(config.PROCESSED_DIR / f"pig_min_extent_250m_{args.base}_{W}.nc")["min_extent_mask"]
    mask = mask.values.astype(bool)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6), gridspec_kw={"wspace": 0.04, "hspace": 0.18})
    stats = {}
    for row, method in enumerate(("eulerian", "lagrangian")):
        a, b = melt(args.base, method), melt(args.tag, method)
        x, y = a.x.values, a.y.values
        both = mask & np.isfinite(a.values) & np.isfinite(b.values)
        ys, xs = np.where(both)
        win = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        ext = [x[win[1]][0] / 1e3, x[win[1]][-1] / 1e3, y[win[0]][-1] / 1e3, y[win[0]][0] / 1e3]
        cell = abs(x[1] - x[0]) * abs(y[1] - y[0])
        flux = {k: float(-np.sum(v.values[both]) * cell * rhoi / 1e12) for k, v in (("base", a), ("graph", b))}
        d = np.where(both, b.values - a.values, np.nan)
        stats[method] = {"flux_base_gt": flux["base"], "flux_graph_gt": flux["graph"], "pixels": int(both.sum()),
                         "diff_median_m_yr": float(np.nanmedian(d)),
                         "diff_rms_m_yr": float(np.sqrt(np.nanmean(d ** 2))),
                         "graph_blank_px": int((mask & np.isfinite(a.values) & ~np.isfinite(b.values)).sum())}
        for col, (field, title) in enumerate(((np.where(both, a.values, np.nan),
                                               f"{method}: baseline ({flux['base']:.1f} Gt/yr)"),
                                              (np.where(both, b.values, np.nan),
                                               f"{method}: altimetry graph ({flux['graph']:.1f} Gt/yr)"))):
            im = map_panel(axes[row, col], field[win], title, extent=ext)
        add_melt_colorbar(fig, im, ax=axes[row, :2].tolist(), shrink=0.8, pad=0.01)
        ax = axes[row, 2]
        im2 = ax.imshow(d[win], cmap="RdBu_r", norm=TwoSlopeNorm(0, -args.diff_max, args.diff_max), extent=ext,
                        interpolation="nearest")
        ax.set_title(f"graph - baseline (median {stats[method]['diff_median_m_yr']:+.2f}, rms "
                     f"{stats[method]['diff_rms_m_yr']:.1f} m/yr)", fontsize=9.5, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im2, ax=ax, shrink=0.8, pad=0.01, label="m ice/yr")
    fig.suptitle(f"PIG melt: {args.tag} vs {args.base}", fontsize=10, color=INK, x=0.01, ha="left")
    path = config.BASIN_DIR / "figures" / f"pig_graph_melt_{args.tag}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    (config.RESULTS_DIR / f"pig_graph_melt_{args.tag}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
