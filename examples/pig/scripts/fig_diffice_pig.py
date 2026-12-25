"""Pine Island: the DIFFICE_jax viscosity shared across the knots (pig/scripts/diffice_knots.py) against the icepack
dual inversion, and the advection number A = t_r |u| / H that enters the non-hydrostatic transfer.

Row 1: log10 mu per knot (the shared field on each knot's own extent). Row 2: the icepack dual field (Glen n = 3,
secant) on the first knot's extent, the difference, the velocity misfit of the last knot, the scatter of the two
viscosities on common cells, and the distribution of A over the floating cells from both (fig:transfer d).

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && $PY pig/scripts/fig_diffice_pig.py   # -> pig/figures/diffice_pig_k5.png, results/diffice/pig_k5_summary.json
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

ROOT = Path("/wd2/projects/stereo_melt/examples/pig")
G, RHO_I = 9.81, 918.0
YR = 365.25 * 86400


def grid(xy, v, x, y):
    Z = np.full((y.size, x.size), np.nan)
    i = np.clip(np.round((xy[:, 1] - y[0]) / (y[1] - y[0])).astype(int), 0, y.size - 1)
    j = np.clip(np.round((xy[:, 0] - x[0]) / (x[1] - x[0])).astype(int), 0, x.size - 1)
    Z[i, j] = v
    return Z


def main():
    z = np.load(ROOT / "results/diffice/pig_k5.npz", allow_pickle=True)
    k = np.load(ROOT / "processed/pig_diffice_knots_k5.npz", allow_pickle=True)
    e = np.load(ROOT / "processed/pig_eta_field_250m_dual_20260730_t0era5.npz", allow_pickle=True)
    x, y, knots = k["x"], k["y"], z["knots"]
    ex, ey = e["x"], e["y"]
    eta_ice = np.where(e["mask"] > 0, e["eta_pas"], np.nan)
    f_ice = RegularGridInterpolator((ey[::-1] if ey[0] > ey[-1] else ey, ex), eta_ice[::-1] if ey[0] > ey[-1] else eta_ice,
                                    bounds_error=False, fill_value=np.nan)
    nk = knots.size
    fig, axes = plt.subplots(2, nk, figsize=(4.2 * nk, 8.6))
    cell_km2 = abs((x[1] - x[0]) * (y[1] - y[0])) / 1e6
    summary = {"knots": knots.tolist(), "per_knot": []}
    A_all, A_ice_all = [], []
    for i, t in enumerate(knots):
        xy, mu, h = z[f"xy_{i}"], z[f"mu_{i}"], z[f"h_{i}"]
        u = np.hypot(z[f"u_obs_{i}"], z[f"v_obs_{i}"])
        t_r = 2 * mu / (RHO_I * G * h) / YR
        A = t_r * u / h
        eta_i = f_ice(np.column_stack([xy[:, 1], xy[:, 0]]))
        A_i = 2 * eta_i / (RHO_I * G * h) / YR * u / h
        ok = np.isfinite(eta_i) & (eta_i > 0)
        M = grid(xy, np.log10(mu), x, y)
        ax = axes[0, i]
        im = ax.pcolormesh(x / 1e3, y / 1e3, M, cmap="viridis", vmin=13.0, vmax=15.0, shading="auto")
        ax.set_title(f"{t:.1f}: log10 mu, median {np.nanmedian(np.log10(mu)):.2f}", fontsize=10, loc="left")
        ax.set_aspect("equal")
        d = np.log10(mu[ok]) - np.log10(eta_i[ok])
        summary["per_knot"].append(dict(t=float(t), log10_mu_p5_50_95=np.percentile(np.log10(mu), [5, 50, 95]).round(3).tolist(),
                                        A_p5_50_95=np.percentile(A, [5, 50, 95]).round(2).tolist(),
                                        A_icepack_same_cells_p5_50_95=np.percentile(A_i[ok], [5, 50, 95]).round(2).tolist(),
                                        log10_diff_vs_icepack_median=float(np.median(d)), log10_diff_nmad=float(1.4826 * np.median(np.abs(d - np.median(d)))),
                                        corr_log10=float(np.corrcoef(np.log10(mu[ok]), np.log10(eta_i[ok]))[0, 1]),
                                        vel_misfit_rms=float(np.sqrt(np.mean((z[f"u_{i}"] - z[f"u_obs_{i}"]) ** 2 + (z[f"v_{i}"] - z[f"v_obs_{i}"]) ** 2))),
                                        area_km2=float(xy.shape[0] * cell_km2)))
        A_all.append(A); A_ice_all.append(A_i[ok])
    plt.colorbar(im, ax=axes[0, :].tolist(), label="log10 viscosity (Pa s)", shrink=0.6, pad=0.01)
    # row 2
    i0, il = 0, nk - 1
    xy0 = z[f"xy_{i0}"]
    E0 = grid(xy0, np.log10(f_ice(np.column_stack([xy0[:, 1], xy0[:, 0]]))), x, y)
    im = axes[1, 0].pcolormesh(x / 1e3, y / 1e3, E0, cmap="viridis", vmin=13.0, vmax=15.0, shading="auto")
    axes[1, 0].set_title(f"icepack dual (n = 3, secant), median {np.nanmedian(E0):.2f}", fontsize=10, loc="left")
    D0 = grid(xy0, np.log10(z[f"mu_{i0}"]), x, y) - E0
    im2 = axes[1, 1].pcolormesh(x / 1e3, y / 1e3, D0, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
    axes[1, 1].set_title(f"{knots[i0]:.1f}: DIFFICE - icepack (log10)", fontsize=10, loc="left")
    plt.colorbar(im2, ax=axes[1, 1], shrink=0.7, pad=0.02)
    xyl = z[f"xy_{il}"]
    du = np.hypot(z[f"u_{il}"] - z[f"u_obs_{il}"], z[f"v_{il}"] - z[f"v_obs_{il}"])
    im3 = axes[1, 2].pcolormesh(x / 1e3, y / 1e3, grid(xyl, du, x, y), cmap="magma", vmin=0, vmax=300, shading="auto")
    axes[1, 2].set_title(f"{knots[il]:.1f}: |u - u_obs| (m/yr), rms {np.sqrt(np.mean(du ** 2)):.0f}", fontsize=10, loc="left")
    plt.colorbar(im3, ax=axes[1, 2], shrink=0.7, pad=0.02)
    for ax in axes[1, :3]:
        ax.set_aspect("equal")
    # scatter on common cells, all knots
    lm = np.concatenate([np.log10(z[f"mu_{i}"]) for i in range(nk)])
    le = np.concatenate([np.log10(f_ice(np.column_stack([z[f"xy_{i}"][:, 1], z[f"xy_{i}"][:, 0]]))) for i in range(nk)])
    ok = np.isfinite(le)
    axes[1, 3].hexbin(le[ok], lm[ok], gridsize=50, bins="log", cmap="Greys", extent=(12.5, 15.5, 12.5, 15.5))
    axes[1, 3].plot([12.5, 15.5], [12.5, 15.5], "k--", lw=1)
    axes[1, 3].set_xlabel("icepack log10 eta"); axes[1, 3].set_ylabel("DIFFICE log10 mu")
    axes[1, 3].set_title(f"all knots, r = {np.corrcoef(le[ok], lm[ok])[0, 1]:.2f}, median diff {np.median(lm[ok] - le[ok]):+.2f}", fontsize=10, loc="left")
    # A distributions
    A_all, A_ice_all = np.concatenate(A_all), np.concatenate(A_ice_all)
    bins = np.logspace(-2, 2.5, 46)
    axes[1, 4].hist(A_ice_all, bins=bins, weights=np.full(A_ice_all.size, cell_km2 / nk), color="0.75", label=f"icepack: median {np.median(A_ice_all):.1f}")
    axes[1, 4].hist(A_all, bins=bins, weights=np.full(A_all.size, cell_km2 / nk), histtype="step", color="C0", lw=2,
                    label=f"DIFFICE: median {np.median(A_all):.1f} ({np.percentile(A_all, 5):.2f}-{np.percentile(A_all, 95):.0f})")
    axes[1, 4].axvline(4.0, color="k", ls="--", lw=1.5, label="Elmer twins")
    axes[1, 4].set_xscale("log"); axes[1, 4].set_xlabel("A = t_r |u| / H"); axes[1, 4].set_ylabel("floating area per knot (km2)")
    axes[1, 4].legend(fontsize=8)
    summary["A_all_p5_50_95"] = np.percentile(A_all, [5, 50, 95]).round(2).tolist()
    summary["A_icepack_p5_50_95"] = np.percentile(A_ice_all, [5, 50, 95]).round(2).tolist()
    fig.suptitle("Pine Island: viscosity shared across five knots from DIFFICE_jax (total thickness, variable density) vs the icepack dual inversion", fontsize=12)
    out = ROOT / "figures" / "diffice_pig_k5.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    (ROOT / "results/diffice/pig_k5_summary.json").write_text(json.dumps(summary, indent=1))
    for p in summary["per_knot"]:
        print(p)
    print("A all", summary["A_all_p5_50_95"], "icepack", summary["A_icepack_p5_50_95"])
    print("wrote", out)


if __name__ == "__main__":
    main()
