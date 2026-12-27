"""PIG: short-window advected ties over the grounded trunk AND the shelf, so grounded overlaps that advect onto the
shelf set strip datums (``stereo_melt.graph.advected_ties``).

The alt epoch graph observes static grounded ice and floating ice only, and the 2026-10-24 advected datum network
tied strips on floating cells only, so a strip's overlaps on the fast grounded trunk (and every trunk-only strip)
constrained nothing. Here each strip carries one plane over its whole footprint plus a floating-only offset (the
tide / IBE residual), and is tied

- to every strip within ``--pair-days`` and every altimetry pass of ``--sources`` within ``--alt-days``, after
  advecting with the fused velocity at the pair's mid time and adding the prior material derivative ``Ds/Dt dt``;
- grounded ``Ds/Dt = a - H div(u) + u . grad(b)`` (BedMachine thickness and bed, RACMO SMB), floating
  ``(a + m - H div(u)) / R`` (the production drafts' Lagrangian melt and Eulerian mean thickness), both on the
  record-mean velocity, smoothed 1 km; one correction ``gamma`` per ``--gamma-tile`` tile is solved;
- anchored (``e = 0``, ``--anchor`` m) on the graph's static-control cells and on floating ice slower than
  ``--slow`` m/yr, where the graph's datums already hold.

ATM is held out by default (``--holdout atm``): every strip within ``--holdout-days`` of an ATM flight is scored
before / after on grounded fast (>= ``--fast-grounded`` m/yr), grounded slow, floating fast (>= 500 m/yr) and
floating slow cells. For an ICESat-2 hold-out, drop ``is2grid`` from ``--sources`` and pass ``--holdout is2grid``.
For another graph, pass its stack, graph label and raw altimetry tag (``--stack-tag``, ``--graph``, ``--alt-tag``).

Measured 2026-10-28 (diagnostic, not adopted): corrections are small (median 0.05 m). On the all3 best stack, held-out
IS2 on the fast grounded trunk 0.47 -> 0.41 m median (117 pairs) and on the fast shelf 0.68 -> 0.63 m; on the all4
stack, held-out ATM on the fast shelf 0.57 -> 0.46 m but on the trunk 0.36 -> 0.40 m (45 pairs). Production melt on
the corrected stack is unchanged (same half partition: Lagrangian noise 5.1 -> 4.9 m/yr, Eulerian 38.2 -> 38.4).

Writes ``results/pig_trunk_ties_<label>_{strips,gamma}.csv``, ``..._links.parquet``, ``..._holdout_<src>.csv`` and,
with ``--write-stack``, the corrected stack ``<stack-tag>_trk<label>`` (+ its min-extent link)::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && PIG_VELOCITY=fused PIG_END_TIME=2025-01-01 nohup $PY -u -m pig.scripts.trunk_ties --label v1 \\
        > pig/logs/trunk_ties_v1.log 2>&1 &
"""
from __future__ import annotations

import os

os.environ.setdefault("PIG_VELOCITY", "fused")

import stereo_melt.envsetup  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from pig import config  # noqa: E402
from stereo_melt.graph.advected_ties import (LINK_COLUMNS, TieGrid, advect_sample, anchor_rows,  # noqa: E402
                                             correction_field, grounded_material_derivative, nan_gaussian,
                                             solve_ties, strip_altimetry_ties, strip_strip_ties)

W = f"{config.START_TIME}_{config.END_TIME}"
GRAPH = "is2ctempo_all3_tidetime_alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane"
STACK = "is2ctempo_all3_tidetime_graph_alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane_vg500_tdseqb"
ALT_TAG = "is2ctempo_all3"
R = 1027.0 / (1027.0 - 918.0)
SOURCE_SIGMA = {"is2grid": 0.15, "lvis": 0.2, "atm": 0.15, "ctempo": 0.5, "eolis": 0.8}


def log(msg: str, t0=[time.time()]) -> None:
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def bedmachine_on_grid(x, y):
    """BedMachine thickness, bed and mask on the stack grid (bilinear; mask nearest)."""
    bm = xr.open_dataset(config.BEDMACHINE_NC)
    sub = bm[["thickness", "bed", "mask"]].sel(x=slice(x.min() - 2000, x.max() + 2000),
                                                 y=slice(y.max() + 2000, y.min() - 2000)).load()
    H = sub.thickness.astype(float).interp(x=x, y=y).values
    bed = sub.bed.astype(float).interp(x=x, y=y).values
    mask = sub["mask"].interp(x=x, y=y, method="nearest").values
    return H, bed, mask


def material_derivative(st, ux, uy, wfloat, draft_tag):
    """Prior Ds/Dt (m/yr): grounded mass conservation over the bed, floating from the production drafts."""
    from pig.compare_accretion_drafts import out_path
    from pig.run_melt import load_smb_on_grid
    x, y = st.x.values, st.y.values
    dxm = float(x[1] - x[0])
    a = load_smb_on_grid(st)
    a = np.asarray(a.values if hasattr(a, "values") else a, float)
    a = a.mean(0) if a.ndim == 3 else a
    H, bed, mask = bedmachine_on_grid(x, y)
    grounded = grounded_material_derivative(H, bed, ux, uy, a, dxm, smooth_cells=4.0)
    melt = xr.open_dataset(out_path("lagrangian", "full", draft_tag)).melt_rate.values
    Hf = xr.open_dataset(out_path("eulerian", "full", draft_tag)).H_f_mean.values
    div = np.gradient(np.nan_to_num(ux), dxm, axis=1) + np.gradient(np.nan_to_num(uy), -dxm, axis=0)
    floating = nan_gaussian((a + melt - Hf * div) / R, 4.0)
    ice = np.isin(mask, (1, 2, 3))                                   # rock, grounded, floating (not ocean)
    d = np.where(wfloat >= 1.0, floating, np.where(wfloat <= 0.0, grounded, np.nan))
    d = np.where(ice, d, np.nan)
    return d, mask


def altimetry_passes(sources, x, y, offsets, alt_tag=ALT_TAG):
    """(source, time, rows, cols, values - solved pass offset) for every pass of ``sources`` in the window."""
    out = []
    for src in sources:
        files = sorted(config.PROCESSED_DIR.glob(f"pig_altstack_250m_{alt_tag}_{src}_[0-9]*.nc"))
        n0 = len(out)
        for f in files:
            ds = xr.open_dataset(f)
            v = ds[list(ds.data_vars)[0]]
            if not (np.array_equal(v.x.values, x) and np.array_equal(v.y.values, y)):
                raise SystemExit(f"{f.name} is not on the stack grid")
            keep = np.flatnonzero((v.time.values >= np.datetime64(config.START_TIME))
                                  & (v.time.values < np.datetime64(config.END_TIME)))
            ids = ds.dem_id.values.astype(str)
            for b in range(0, keep.size, 64):
                blk = keep[b:b + 64]
                vals = v.isel(time=blk).values
                for i, ti in enumerate(blk):
                    r, c = np.nonzero(np.isfinite(vals[i]))
                    if r.size:
                        out.append((src, v.time.values[ti], r, c, vals[i][r, c] - offsets.get(ids[ti], 0.0)))
            ds.close()
        log(f"  {src}: {len(out) - n0} passes from {len(files)} file(s)")
    return out


def holdout_table(Z, t, ids, passes, grid, corr, classes, max_days):
    """Per (strip, pass, class): median of advected strip minus pass, before and after the correction."""
    fin = np.isfinite(Z)
    tp = np.array([p[1] for p in passes], dtype="datetime64[ns]")
    rows = []
    for k in range(len(t)):
        dts = (tp - t[k]) / np.timedelta64(1, "D")
        for j in np.flatnonzero(np.abs(dts) <= max_days):
            src, _, r, c, za = passes[j]
            dty = dts[j] / 365.25
            u, v = grid.velocity(t[k] + (tp[j] - t[k]) / 2)
            val, good = advect_sample(Z[k], fin[k], r, c, u, v, dty, grid.dx)
            ok = good & np.isfinite(grid.dsdt[r, c])
            if ok.sum() < 10:
                continue
            rr, cc = r[ok], c[ok]
            d = val[ok] + grid.dsdt[rr, cc] * dty - za[ok]
            ck = corr(k, rr, cc)
            for lab, m in classes(rr, cc):
                if m.sum() >= 10:
                    rows.append((ids[k], str(t[k])[:10], src, j, float(dts[j]), lab, int(m.sum()),
                                 float(np.median(d[m])), float(np.median((d - ck)[m]))))
    return pd.DataFrame(rows, columns=["dem_id", "time", "source", "pass", "dt_days", "ice", "n", "before_m", "after_m"])


def summarize(H: pd.DataFrame) -> dict:
    out = {}
    for ice, q in H.groupby("ice"):
        g = q.assign(gain=q.before_m.abs() - q.after_m.abs()).groupby("dem_id").gain.median()
        out[ice] = {"pairs": int(len(q)), "strips": int(q.dem_id.nunique()),
                    "median_abs_before": float(q.before_m.abs().median()),
                    "median_abs_after": float(q.after_m.abs().median()),
                    "rms_before": float(np.sqrt(np.mean(q.before_m ** 2))),
                    "rms_after": float(np.sqrt(np.mean(q.after_m ** 2))),
                    "over1m_before": int((q.before_m.abs() > 1).sum()), "over1m_after": int((q.after_m.abs() > 1).sum()),
                    "strips_improved": float((g > 0).mean())}
        r = out[ice]
        log(f"  {ice:15s}: {r['pairs']:4d} pairs / {r['strips']:3d} strips | median |off| {r['median_abs_before']:.2f} -> "
            f"{r['median_abs_after']:.2f} m | rms {r['rms_before']:.2f} -> {r['rms_after']:.2f} | > 1 m "
            f"{r['over1m_before']} -> {r['over1m_after']} | strips improved {100 * r['strips_improved']:.0f} %")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--stack-tag", default=STACK, help="tilt-corrected stack to tie (and correct)")
    ap.add_argument("--graph", default=GRAPH, help="epoch-graph directory label (plane centroids, pass offsets)")
    ap.add_argument("--draft-tag", default=None, help="production drafts for the floating Ds/Dt (default stack tag)")
    ap.add_argument("--sources", default="is2grid,lvis,ctempo,eolis")
    ap.add_argument("--holdout", default="atm", help="altimetry source(s) to score against ('' = none)")
    ap.add_argument("--holdout-days", type=float, default=45.0)
    ap.add_argument("--pair-days", type=float, default=30.0)
    ap.add_argument("--alt-days", type=float, default=10.0)
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--gamma-tile", type=int, default=64)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--sig-d0", type=float, default=1.0)
    ap.add_argument("--sig-tilt", type=float, default=2e-5)
    ap.add_argument("--sig-df", type=float, default=0.5)
    ap.add_argument("--sig-gamma", type=float, default=1.0)
    ap.add_argument("--sig-model", type=float, default=0.15)
    ap.add_argument("--anchor", type=float, default=0.15, help="sigma (m) of e = 0 on trusted cells; 0 = none")
    ap.add_argument("--slow", type=float, default=500.0, help="floating cells slower than this are trusted (m/yr)")
    ap.add_argument("--fast-grounded", type=float, default=300.0, help="grounded 'trunk' speed for scoring (m/yr)")
    ap.add_argument("--no-gamma", action="store_true")
    ap.add_argument("--write-stack", action="store_true")
    ap.add_argument("--alt-tag", default=ALT_TAG, help="altimetry-stack tag (the graph's raw tag)")
    a = ap.parse_args()
    from pig.run_melt import load_velocity_on_grid
    from stereo_melt.corrections.post_coreg import _build_feathered_floating_mask
    from stereo_melt.stack import load_stack, save_stack

    res_dir = config.BASIN_DIR / "results"
    stem = res_dir / f"pig_trunk_ties_{a.label}"
    st = load_stack(config.PROCESSED_DIR / f"pig_stack_250m_{a.stack_tag}_tilt_corrected_{W}.nc").load()
    Z = st.values.astype(np.float32)
    t = st.time.values
    ids = st.dem_id.values.astype(str)
    x, y = st.x.values, st.y.values
    X, Y = np.meshgrid(x, y)
    log(f"stack {a.stack_tag}: {Z.shape}")
    vx, vy, vsrc = load_velocity_on_grid(st)
    if "time" in vx.dims:
        vt = vx.time.values
        vxt, vyt = vx.values.astype(np.float32), vy.values.astype(np.float32)
        ux, uy = np.nanmean(vxt, 0), np.nanmean(vyt, 0)
    else:
        vt, vxt, vyt = None, None, None
        ux, uy = vx.values, vy.values
    spd = np.hypot(ux, uy)
    log(f"velocity {vsrc}: {'%d slices' % vt.size if vt is not None else 'fixed'}")
    wfloat = _build_feathered_floating_mask(x, y, config.BEDMACHINE_NC, 3000.0)
    dsdt, bm_mask = material_derivative(st, ux, uy, wfloat, a.draft_tag or a.stack_tag)
    g_ok, f_ok = np.isfinite(dsdt) & (wfloat <= 0), np.isfinite(dsdt) & (wfloat >= 1)
    log(f"prior Ds/Dt: grounded {g_ok.sum()} cells (trunk >= {a.fast_grounded:g} m/yr median "
        f"{np.nanmedian(dsdt[g_ok & (spd >= a.fast_grounded)]):.2f} m/yr), floating {f_ok.sum()} cells "
        f"(fast median {np.nanmedian(dsdt[f_ok & (spd >= 500)]):.2f} m/yr)")
    grid = TieGrid(x=x, y=y, ux=ux, uy=uy, dsdt=dsdt, wfloat=wfloat, tile=a.tile, gamma_tile=a.gamma_tile,
                   min_cells=a.min_cells, vt=vt, vx_t=vxt, vy_t=vyt)

    G = config.PROCESSED_DIR / f"pig_epoch_graph_250m_{a.graph}"
    nodes = pd.read_parquet(G / "solution_nodes.parquet")
    centre_of = dict(zip(nodes.dem_id.astype(str), zip(nodes.xbar, nodes.ybar)))
    centres = np.array([centre_of.get(i, (np.nan, np.nan)) for i in ids], float)
    miss = ~np.isfinite(centres[:, 0])
    if miss.any():                                     # strips the graph never saw: centroid of the footprint
        for k in np.flatnonzero(miss):
            f = np.isfinite(Z[k])
            centres[k] = X[f].mean(), Y[f].mean()
    alt = nodes[nodes.source != "strip"]
    offsets = dict(zip(alt.dem_id.astype(str), (alt.dz + alt.group_bias).astype(float)))
    passes = altimetry_passes([s for s in a.sources.split(",") if s], x, y, offsets, a.alt_tag)

    log(f"strip-strip ties (<= {a.pair_days:g} d)")
    links = strip_strip_ties(Z, t, grid, max_days=a.pair_days)
    log(f"  {len(links)} strip ties; strip-altimetry ties (<= {a.alt_days:g} d)")
    links += strip_altimetry_ties(Z, t, passes, grid, max_days=a.alt_days)
    if a.anchor > 0:
        px = np.load(G / "pixels.npz")
        static = np.zeros(X.shape, bool)
        static.flat[px["flat_index"]] = True
        trusted = (static & (wfloat <= 0)) | ((wfloat >= 1) & (spd < a.slow))
        n0 = len(links)
        links += anchor_rows(Z, grid, trusted)
        log(f"  {len(links) - n0} anchor rows (static grounded + floating < {a.slow:g} m/yr)")
    L = pd.DataFrame(links, columns=LINK_COLUMNS)
    for (src, ice), q in L.groupby(["source", "ice"]):
        log(f"  {src:8s} {ice:8s}: {len(q):6d} rows, median |m| {q.median_m.abs().median():.2f} m")
    sol = solve_ties(L, centres, sig_d0=a.sig_d0, sig_tilt=a.sig_tilt, sig_df=a.sig_df,
                     sig_gamma=1e-6 if a.no_gamma else a.sig_gamma, sig_model=a.sig_model, sig_anchor=a.anchor,
                     source_sigma=SOURCE_SIGMA)
    S = sol.strips.assign(dem_id=ids[sol.strips.k.to_numpy()], time=t[sol.strips.k.to_numpy()])
    grounded_ties = L[(L.source != "anchor") & (L.ice == "grounded")]
    S["n_grounded_ties"] = pd.Series(np.r_[grounded_ties.k, grounded_ties.l[grounded_ties.l >= 0]]).value_counts() \
        .reindex(S.k).fillna(0).astype(int).to_numpy()
    S.to_csv(f"{stem}_strips.csv", index=False)
    sol.gamma.to_csv(f"{stem}_gamma.csv", index=False)
    sol.links.to_parquet(f"{stem}_links.parquet")
    log(f"{len(S)} strips solved ({(S.n_grounded_ties > 0).sum()} with grounded ties): |d0| median "
        f"{S.d0.abs().median():.2f} m, p90 {S.d0.abs().quantile(.9):.2f}; |df| median {S.df.abs().median():.2f}; tilt "
        f"rms {np.sqrt(np.mean(S.dx ** 2 + S.dy ** 2)) * 1e6:.1f} mm/km; gamma rms "
        f"{np.sqrt(np.mean(sol.gamma.gamma ** 2)):.2f} m/yr")
    srow = {int(q.k): q for q in sol.strips.itertuples(index=False)}

    def corr(k, r, c):
        q = srow.get(int(k))
        if q is None:
            return np.zeros(r.size)
        return (q.d0 + q.dx * (X[r, c] - centres[k, 0]) + q.dy * (Y[r, c] - centres[k, 1])) + wfloat[r, c] * q.df

    report = {"label": a.label, "args": vars(a), "solve": sol.info}
    if a.holdout:
        hp = altimetry_passes(a.holdout.split(","), x, y, {}, a.alt_tag)            # raw: never seen by the ties or the graph
        ice_g, ice_f = (wfloat <= 0) & (bm_mask != 0), wfloat >= 1

        def classes(r, c):
            g, f, s = ice_g[r, c], ice_f[r, c], spd[r, c]
            return (("grounded_fast", g & (s >= a.fast_grounded)), ("grounded_slow", g & (s < a.fast_grounded)),
                    ("floating_fast", f & (s >= 500)), ("floating_slow", f & (s < 500)))

        H = holdout_table(Z, t, ids, hp, grid, corr, classes, a.holdout_days)
        H.to_csv(f"{stem}_holdout_{a.holdout.replace(',', '_')}.csv", index=False)
        log(f"held-out {a.holdout} (+-{a.holdout_days:g} d), before -> after:")
        report["holdout"] = summarize(H)
    json.dump(report, open(f"{stem}.json", "w"), indent=1, default=str)
    if a.write_stack:
        data = st.values.astype(np.float32, copy=True)
        for k, q in srow.items():
            data[k] -= correction_field(q, centres[k], X, Y, wfloat).astype(np.float32)
        out = st.copy(data=data)
        out.attrs["corrections"] = str(st.attrs.get("corrections", "")) + f"; advected trunk + shelf ties ({a.label})"
        new = f"{a.stack_tag}_trk{a.label}"
        save_stack(out, config.PROCESSED_DIR / f"pig_stack_250m_{new}_tilt_corrected_{W}.nc")
        link = config.PROCESSED_DIR / f"pig_min_extent_250m_{new}_{W}.nc"
        if not link.exists():
            os.symlink(os.path.realpath(config.PROCESSED_DIR / f"pig_min_extent_250m_{a.stack_tag}_{W}.nc"), link)
        log(f"wrote stack {new}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
