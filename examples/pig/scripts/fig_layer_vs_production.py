"""Pine Island's melt map from the same data under three readings of the surface: floating ice, the manuscript's production correction, the layer form.

    PY pig/scripts/fig_layer_vs_production.py OUT.png LABEL [LABEL ...] [--titles "a" "b" ...] [--vmax 200] [--zoom x0 x1 y0 y1]     (from examples/)

Labels after pig_full_sequential_500m_all4acq_k1_t4spde ("-" = floating). Raw cells, LADDIE colours (negative = melt)."""
import argparse, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from stereo_melt.colormaps import melt_cmap, melt_norm  # noqa: E402

RUN = "/wd2/projects/graph_melt/outputs/pig_full_sequential_500m_all4acq_k1_t4spde"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("labels", nargs="+"); ap.add_argument("--titles", nargs="*", default=[])
    ap.add_argument("--vmax", type=float, default=200.0); ap.add_argument("--zoom", type=float, nargs=4, default=None, help="km"); a = ap.parse_args()
    runs = []
    for lab in a.labels:
        r = Path(RUN + ("" if lab == "-" else lab)); z = np.load(r / "result.npz", allow_pickle=True)
        runs.append((z["x"] / 1e3, z["y"] / 1e3, np.where(z["mask"], z["melt"], np.nan), json.load(open(r / "summary.json"))["flux_gt_yr"]))
    x, y, m, _ = runs[0]; jj, ii = np.nonzero(np.isfinite(m)); lim = a.zoom or (x[ii].min() - 2, x[ii].max() + 2, y[jj].min() - 2, y[jj].max() + 2)
    n = len(runs); w = 7.0; fig, ax = plt.subplots(1, n, figsize=(w * n, w * (lim[3] - lim[2]) / (lim[1] - lim[0]) + .9), constrained_layout=True, squeeze=False)
    for i, (q, (x, y, m, flux)) in enumerate(zip(ax[0], runs)):
        up = y[0] < y[-1]; ext = [x[0], x[-1], min(y[0], y[-1]), max(y[0], y[-1])]
        im = q.imshow(m, cmap=melt_cmap(), norm=melt_norm(vmax=a.vmax), extent=ext, origin="lower" if up else "upper", interpolation="nearest")
        q.set(xlim=lim[:2], ylim=lim[2:]); q.set_facecolor("0.93"); q.tick_params(labelsize=9); q.set_title(f"{a.titles[i] if i < len(a.titles) else a.labels[i]}: {flux:.1f} Gt/yr", fontsize=13)
        if i: q.set_yticklabels([])
    fig.colorbar(im, ax=ax[0], shrink=.85, pad=.01).set_label("m/yr, negative = melt", fontsize=11)
    fig.savefig(a.out, dpi=220); print(a.out)


if __name__ == "__main__":
    main()
