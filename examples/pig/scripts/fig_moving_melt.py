"""Pine Island melt split into the map fixed in space and the part that travels with the ice (graph_melt run_trunk --moving-melt).

    PY pig/scripts/fig_moving_melt.py RESULT_DIR OUT.png [--years 2014 2018 2022] [--fixed FIXED_ONLY_DIR]     (from examples/)

Top: the fixed map and the total melt in three years; bottom: the change of the fixed map against the run without a moving part and the
moving part in the same years (zero mean in time at every spot). Raw cells, LADDIE colours (negative = melt)."""
import argparse, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from stereo_melt.colormaps import melt_cmap, melt_norm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("result"); ap.add_argument("out"); ap.add_argument("--years", type=float, nargs=3, default=[2014.0, 2018.0, 2022.0])
    ap.add_argument("--fixed", default=None, help="run without a moving part; default: the first pass of this run"); ap.add_argument("--vmax", type=float, default=200.0)
    ap.add_argument("--zoom", type=float, nargs=4, default=None, help="x0 x1 y0 y1 (km)"); ap.add_argument("--name", default="Pine Island"); a = ap.parse_args()
    z, s = np.load(Path(a.result) / "result.npz", allow_pickle=True), json.load(open(Path(a.result) / "summary.json"))
    m, x, y, t = z["mask"], z["x"] / 1e3, z["y"] / 1e3, z["knots"]
    nan = lambda f: np.where(m, f, np.nan)  # noqa: E731
    fixed, mv = nan(z["melt"]), np.stack([nan(q) for q in z["melt_moving"]])
    ref = nan(np.load(Path(a.fixed) / "result.npz")["melt"] if a.fixed else z["melt_fixed_only"])
    ext = [x[0], x[-1], y[0], y[-1]]; W = dict(origin="lower", extent=ext, interpolation="nearest")
    if y[0] > y[-1]:
        ext = [x[0], x[-1], y[-1], y[0]]; W = dict(origin="upper", extent=ext, interpolation="nearest")
    jj, ii = np.nonzero(m); lim = a.zoom or (x[ii].min() - 2, x[ii].max() + 2, y[jj].min() - 2, y[jj].max() + 2); asp = (lim[3] - lim[2]) / (lim[1] - lim[0])
    fig, ax = plt.subplots(2, 4, figsize=(20, 2 * 4.25 * asp + 1.7), constrained_layout=True)
    norm = melt_norm(vmax=a.vmax); vd = max(5.0, float(np.nanpercentile(np.abs(mv), 98))); vd = float(np.ceil(vd / 5) * 5); K = [int(np.argmin(np.abs(t - yr))) for yr in a.years]
    im = ax[0, 0].imshow(fixed, cmap=melt_cmap(), norm=norm, **W); ax[0, 0].set_title("fixed in space (mean of the record)", fontsize=13)
    ic = ax[1, 0].imshow(ref - fixed, cmap="RdBu_r", vmin=-vd, vmax=vd, **W); ax[1, 0].set_title("change of the fixed map: with minus without\na travelling part", fontsize=12)
    ax[1, 0].images[0].set_data(fixed - ref); ax[1, 0].images[0].set_cmap("RdBu")
    for c, k in enumerate(K):
        ax[0, c + 1].imshow(fixed + mv[k], cmap=melt_cmap(), norm=norm, **W); ax[0, c + 1].set_title(f"total melt, {t[k]:.0f}", fontsize=13)
        ax[1, c + 1].imshow(mv[k], cmap="RdBu", vmin=-vd, vmax=vd, **W); ax[1, c + 1].set_title(f"part that travels with the ice, {t[k]:.0f}", fontsize=13)
    for q in ax.ravel(): q.set_xlim(lim[0], lim[1]); q.set_ylim(lim[2], lim[3]); q.set_aspect("equal"); q.tick_params(labelsize=9); q.set_facecolor("0.93")
    for q in ax[:, 1:].ravel(): q.set_yticklabels([])
    for q in ax[0]: q.set_xticklabels([])
    fig.colorbar(im, ax=ax[0], shrink=.85, pad=.01).set_label("m/yr, negative = melt", fontsize=11); fig.colorbar(ic, ax=ax[1], shrink=.85, pad=.01).set_label("m/yr, red = more melt", fontsize=11)
    q = s["moving_melt"]; names = [f"{b[0] / 1e3:.1f}-{b[1] / 1e3:.1f} km relief" for b in q["bands_m"]] * (q["slope"] != "only") + ["base slope"] * bool(q["slope"]) + ["relief's own flow (1 = as calculated)"]
    see = m & (x >= lim[0]) & (x <= lim[1]) & (y[:, None] >= lim[2]) & (y[:, None] <= lim[3]); rms = lambda f: float(np.sqrt(np.mean(f[..., see] ** 2)))  # noqa: E731
    fig.suptitle(f"{a.name}: {s['flux_gt_yr']:.1f} Gt/yr for the whole shelf; in this window the travelling part is {rms(mv):.1f} m/yr rms, the fixed map {rms(fixed):.0f} m/yr", fontsize=14)
    print("amplitudes", ", ".join(f"{n} {v:+.2f}" for n, v in zip(names, q["amplitude"])), "history", q["history"])
    fig.savefig(a.out, dpi=200); print(a.out)


if __name__ == "__main__":
    main()
