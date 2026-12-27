"""PIG: remove each strip's residual horizontal shift from a corrected stack.

pc_align leaves strips a few metres off horizontally (2026-10-23 screen against the alt epoch graph's surface on
ice slower than 20 m/yr: median 6 m, p90 27 m), which reads as an elevation error ``s . grad z`` -- a dipole on
every channel flank and rift. For each strip, on cells slower than ``--gate`` m/yr (fused velocity, record mean;
near-stationary, so the graph's per-pixel surface is not lagging advected topography), the residual from the
graph's surface at the strip's time is fitted as ``sx dz/dx + sy dz/dy + c`` (Tukey IRLS; gradient of that
surface). A shift is applied when it is significant (``|s| / se > --min-z``), explains at least ``--min-rms`` m rms
of elevation, and is under ``--max-shift`` m:

    z_corrected = z - (sx dz/dx + sy dz/dy)      (the strip's own gradient, so fast ice is shifted on its own relief)

Writes the tag ``<stack-tag>_hs`` (+ its min-extent link) and ``results/pig_strip_shifts_<tag>.csv``::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused $PY -u -m pig.scripts.write_strip_shifts \\
        --stack-tag is2ctempo_all3_tidetime_graph_alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane_vg500
"""
from __future__ import annotations

import argparse
import os

import stereo_melt.envsetup  # noqa: F401

import numpy as np
import pandas as pd
import xarray as xr

from pig import config
from pig.run_melt import load_velocity_on_grid

W = f"{config.START_TIME}_{config.END_TIME}"
GRAPH = "pig_epoch_graph_250m_is2ctempo_all3_tidetime_alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane"


def tukey_fit(A, b, n_iter=5, c=4.685):
    """Tukey-biweight IRLS least squares; returns coefficients, their covariance and the final weights."""
    w = np.ones(b.size)
    for _ in range(n_iter):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
        r = b - A @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        u = r / (c * s)
        w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    keep = w > 0
    r = (b - A @ coef)[keep]
    Ak = A[keep] * np.sqrt(w[keep])[:, None]
    cov = np.linalg.pinv(Ak.T @ Ak) * float(np.sum(w[keep] * r ** 2) / max(keep.sum() - A.shape[1], 1))
    return coef, cov, w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack-tag", required=True)
    ap.add_argument("--graph", default=GRAPH, help="epoch-graph directory name under processed/ (its surface)")
    ap.add_argument("--gate", type=float, default=20.0, help="m/yr: fit on cells slower than this")
    ap.add_argument("--min-cells", type=int, default=200)
    ap.add_argument("--min-z", type=float, default=3.0)
    ap.add_argument("--min-rms", type=float, default=0.1, help="m rms of elevation the shift must explain")
    ap.add_argument("--max-shift", type=float, default=100.0)
    ap.add_argument("--res", type=int, default=250)
    a = ap.parse_args()
    from stereo_melt.stack import load_stack, save_stack
    G = config.PROCESSED_DIR / a.graph
    st = load_stack(config.PROCESSED_DIR / f"pig_stack_{a.res}m_{a.stack_tag}_tilt_corrected_{W}.nc").load()
    nodes = pd.read_parquet(G / "nodes.parquet")
    basis = np.load(G / "pixels.npz")["basis"]
    sp = xr.open_dataset(G / "solution_pixels.nc")
    knots = [v for v in sp.data_vars if v.startswith("knot_")]
    C = np.stack([sp[k].values for k in knots])               # absolute surface at each knot (m)
    if not (np.allclose(sp.x.values, st.x.values) and np.allclose(sp.y.values, st.y.values)):
        raise SystemExit("graph surface grid and stack grid differ")
    vx, vy, _ = load_velocity_on_grid(st)
    spd = np.hypot(vx.mean("time", skipna=True) if "time" in vx.dims else vx,
                   vy.mean("time", skipna=True) if "time" in vy.dims else vy).values
    slow = spd < a.gate                                        # NaN speed (off the velocity domain) fails
    node_of = {d: i for i, d in enumerate(nodes.dem_id.astype(str))}
    dx = float(st.x.values[1] - st.x.values[0])
    dy = float(st.y.values[1] - st.y.values[0])               # negative: north-up
    data = st.values.astype(float, copy=True)
    rows = []
    for k, d in enumerate(st.dem_id.values.astype(str)):
        n = node_of.get(d)
        if n is None:
            continue
        z = data[k]
        m = slow & np.isfinite(z)
        if m.sum() < a.min_cells:
            continue
        surf = np.tensordot(basis[n], C, axes=(0, 0))
        gy, gx = np.gradient(surf, dy, dx)
        ok = m & np.isfinite(gx) & np.isfinite(gy) & np.isfinite(surf)
        if ok.sum() < a.min_cells:
            continue
        A = np.c_[gx[ok], gy[ok], np.ones(ok.sum())]
        coef, cov, w = tukey_fit(A, z[ok] - surf[ok])
        se = np.sqrt(np.maximum(np.diag(cov)[:2], 1e-12))
        s = float(np.hypot(*coef[:2]))
        zscore = s / float(np.hypot(*se))
        expl = float(np.sqrt(np.mean((A[w > 0, :2] @ coef[:2]) ** 2)))
        apply = zscore > a.min_z and expl >= a.min_rms and s < a.max_shift
        if apply:
            sgy, sgx = np.gradient(z, dy, dx)                   # the strip's own relief (NaN at its edges: unshifted)
            corr = coef[0] * sgx + coef[1] * sgy
            data[k] = np.where(np.isfinite(corr), z - corr, z)
        rows.append((d, int(ok.sum()), float(np.mean(w > 0)), coef[0], coef[1], se[0], se[1], s, zscore, expl, apply))
    tab = pd.DataFrame(rows, columns=["dem_id", "n_slow", "kept", "sx_m", "sy_m", "se_x", "se_y", "shift_m", "z",
                                      "rms_explained_m", "applied"])
    out = st.copy(data=data)
    out.attrs["corrections"] = (str(st.attrs.get("corrections", "")) + f"; per-strip horizontal shifts (fit < "
                                f"{a.gate:g} m/yr vs {a.graph}; z > {a.min_z:g}, rms >= {a.min_rms:g} m)")
    new_tag = f"{a.stack_tag}_hs"
    f_out = config.PROCESSED_DIR / f"pig_stack_{a.res}m_{new_tag}_tilt_corrected_{W}.nc"
    save_stack(out, f_out)
    link = config.PROCESSED_DIR / f"pig_min_extent_{a.res}m_{new_tag}_{W}.nc"
    if not link.exists():
        os.symlink(os.path.realpath(config.PROCESSED_DIR / f"pig_min_extent_{a.res}m_{a.stack_tag}_{W}.nc"), link)
    tab.to_csv(config.RESULTS_DIR / f"pig_strip_shifts_{new_tag}.csv", index=False)
    ap_ = tab[tab.applied]
    print(f"  {len(tab)} strips fitted (>= {a.min_cells} cells < {a.gate:g} m/yr): |shift| median "
          f"{tab.shift_m.median():.1f} m; applied to {len(ap_)} (median {ap_.shift_m.median():.1f} m, explaining "
          f"median {ap_.rms_explained_m.median():.2f} m rms)", flush=True)
    print(f"  wrote {f_out.name} (tag {new_tag})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
