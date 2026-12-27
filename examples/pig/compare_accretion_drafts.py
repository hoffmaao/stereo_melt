"""PIG: draft stack-time-series tools (InSAR / altimetry practice) vs the existing solvers' accretion.

Each draft either preprocesses the canon 250 m stack or replaces the Eulerian
solver's time model, and then feeds the PRODUCTION Eulerian budget unchanged,
so the only difference from the shipped Eulerian product is the draft itself.
Every method is solved on the full stack and on the two interleaved
half-stacks of ``pig.run_noise_floor`` (alternating epochs: same span,
disjoint strips), so its noise floor, resolution and accretion are measured
with one instrument for all methods.

Methods (``stereo_melt.stack_timeseries``):

* ``eulerian``       the production Eulerian (robust dH/dt, time-mean H) -- reference
* ``edit``           + scaled-residual editing (ICESat-2 ATL14/15 ATBD sec. 3.4.7), k=3, 6 passes
* ``edit_k5``        the same at k=5, 3 passes (moving trunk topography is not Gaussian misfit)
* ``nbr``            + neighbour-consistency editing (after LiCSBAS's stc index)
* ``screens``        + per-epoch low-pass screens (common-scene stacking), 2 km
* ``edit_screens``   ``edit`` then ``screens``
* ``piecewise``      time-series first: per-pixel piecewise-linear H(t) on 2.4 yr
                     knots with a curvature prior; window-mean H and end-to-end
                     rate referred to one common window
* ``piecewise_pool`` ``piecewise`` with knot fields pooled by inverse-variance
                     Gaussian weighting (sigma 2 px), the ATL15 spatial prior
* ``lagrangian``     the production Lagrangian path solver (pig.run_melt's
                     arguments), so the existing solver with the least accretion
                     gets the same half-split noise and significance

The scorer also rebuilds, from the ``eulerian`` runs' own terms and without
new solves, the plain Gaussian-smoothed Eulerian (the matched-resolution
baseline any regularised draft must beat) and the ATL15 split of the
regularisation: the window-mean thickness pooled before the flux divergence,
isotropically or along the flow only, with dH/dt left unsmoothed.

Run one (method, split) per process (``--split full|A|B``)::

    PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
    cd examples && OMP_NUM_THREADS=1 nohup $PY -u -m pig.compare_accretion_drafts \
        --method edit --split A > pig/logs/acc_edit_A.log 2>&1 &

Score every method on disk against the canon solvers (Lagrangian path,
Eulerian+Helmholtz, restored local+Helmholtz, monolithic v2)::

    $PY -m pig.compare_accretion_drafts --score

Altimetry epochs (``pig.build_altimetry_stack``) join the stack through the
loader (``PIG_ALT_STACKS=eolis,is2``, optionally ``PIG_EPOCH_WEIGHTS=1``); give
such runs a ``--label`` (e.g. ``_alt``) and ``--crop`` (solve on the shelf's
bounding box, written back on the full grid: dH/dt and H-bar bit-identical, the
melt to 1e-10 m/yr, at a fraction of the memory and half the time), and score them with ``--extra eulerian_alt``; ``--extra
eulerian@<tag>`` scores a run on another stack variant against this one.

Epoch bootstrap of one method on the full stack (whole strips resampled)::

    $PY -u -m pig.compare_accretion_drafts --method eulerian --bootstrap 24 --jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, f"{_REPO}/examples")
sys.path.insert(0, f"{_REPO}/src")
os.environ.setdefault("PIG_VELOCITY", "fused")

from stereo_melt import envsetup  # noqa: F401,E402

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import ndimage  # noqa: E402

from pig import config  # noqa: E402
from stereo_melt.freeboard import freeboard_to_thickness  # noqa: E402
from stereo_melt.kinematics import flux_divergence  # noqa: E402
from stereo_melt.melt import eulerian_melt_rate  # noqa: E402
from stereo_melt import stack_timeseries as sts  # noqa: E402

TAG = "is2ctempo_sheltilt_qcey"
W = f"{config.START_TIME}_{config.END_TIME}"
METHODS = ("eulerian", "edit", "edit_k5", "nbr", "screens", "edit_screens", "piecewise", "piecewise_pool",
           "lagrangian")
RHO_I_FLUX = 918.0
CROP_MARGIN_PX = 32         # > the widest filter support here (screens: 8 px sigma, 4 sigma)
PX_AREA = 250.0 * 250.0
SPEED_CLASSES = (("all", 0.0, np.inf), ("slow <0.5 km/yr", 0.0, 500.0),
                 ("mid 0.5-2", 500.0, 2000.0), ("fast >2 km/yr", 2000.0, np.inf))


def out_path(method: str, split: str, tag: str = TAG) -> Path:
    return config.PROCESSED_DIR / f"pig_accretion_draft_250m_{tag}_{method}_{split}.nc"


def load_inputs(tag: str, window: tuple[int, int, int, int] | None = None, split: str = "full",
                crop: bool = False, split_ref: str = ""):
    """Masked stack + velocity, SMB, firn on the basin grid (``window``: rows/cols to keep).

    ``crop`` keeps the floating mask's bounding box plus a margin wider than any filter
    here, after every field has been built on the full grid (the velocity fusion is
    domain-dependent), so the solve inside it is the full-grid solve (dH/dt and H-bar
    bit-identical, the divergence to rounding); returns the full grid's (y, x) as the
    last element for writing back.
    """
    from pig.run_melt import (_maybe_smooth_velocity, apply_min_extent, load_floating_mask, load_smb_on_grid,
                              load_stack, load_velocity_on_grid)
    from stereo_melt.io.bedmachine import load_firn_on_grid
    # a half-stack is dealt per source (strips, then each altimetry source) before any pass is
    # referenced to the strips, so the halves share no data; DEM-only stacks split as before
    ref = split_ref_ids(split_ref) if split_ref and split != "full" else None
    epochs = None if split == "full" else (lambda s: s.isel(time=split_index(s, split, ref)))
    stack = load_stack(f"pig_stack_250m_{tag}", epochs=epochs)
    floating = apply_min_extent(load_floating_mask(stack), f"_250m_{tag}",
                                str(config.START_TIME), str(config.END_TIME))
    stack = stack.where(floating)
    vx, vy, vel_source = load_velocity_on_grid(stack)
    vx, vy, vsm = _maybe_smooth_velocity(vx, vy)              # opt-in PIG_VEL_SMOOTH_KM, as run_melt
    if vsm:
        vel_source = f"{vel_source} + {vsm:g} km Gaussian"
    a_dot = load_smb_on_grid(stack)
    firn = load_firn_on_grid(stack, config.BEDMACHINE_NC)
    full = (stack.y.values, stack.x.values)
    if crop and window is None:
        rows, cols = np.where(np.asarray(floating))
        m = CROP_MARGIN_PX
        window = (max(rows.min() - m, 0), min(rows.max() + 1 + m, stack.sizes["y"]),
                  max(cols.min() - m, 0), min(cols.max() + 1 + m, stack.sizes["x"]))
    if window is not None:
        r0, r1, c0, c1 = window
        sl = dict(y=slice(r0, r1), x=slice(c0, c1))
        stack, vx, vy = stack.isel(**sl), vx.isel(**sl), vy.isel(**sl)
        a_dot = a_dot.isel(**sl) if isinstance(a_dot, xr.DataArray) else a_dot
        firn = firn.isel(**sl) if isinstance(firn, xr.DataArray) else firn
    return stack, vx, vy, a_dot, firn, vel_source, full


def split_index(stack: xr.DataArray, split: str, ref: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Epochs of a half-stack: alternate in time. ``ref``: the (A, B) ``dem_id`` sets of a reference stack's split,
    so a stack variant that dropped strips is split on the reference partition (dropping one strip otherwise
    re-deals every later epoch to the other half, and the half-split noise compares different partitions);
    epochs the reference lacks alternate among themselves."""
    order = np.argsort(stack.time.values)
    if split == "full":
        return np.sort(order)
    k = 0 if split == "A" else 1
    if ref is None:
        return np.sort(order[k::2])
    ids = stack.dem_id.values.astype(str)
    known = np.isin(ids, ref[0]) | np.isin(ids, ref[1])
    new = order[~known[order]]
    return np.sort(np.r_[np.flatnonzero(np.isin(ids, ref[k])), new[k::2]])


def split_ref_ids(tag: str) -> tuple[np.ndarray, np.ndarray]:
    """The (A, B) ``dem_id`` sets of stack ``tag``'s own split (for ``--split-ref``)."""
    from pig.run_melt import load_stack
    st = load_stack(f"pig_stack_250m_{tag}")
    ids = st.dem_id.values.astype(str)
    return ids[split_index(st, "A")], ids[split_index(st, "B")]


def solve(method: str, st: xr.DataArray, vx, vy, a_dot, firn, verbose: bool = True) -> xr.Dataset:
    """Run one method on the freeboard stack ``st``; returns the Eulerian-style Dataset."""
    info = {}
    if method in ("piecewise", "piecewise_pool"):
        H = freeboard_to_thickness(st, d=firn)
        fit = sts.piecewise_trend(H, knot_spacing_yr=2.4, sigma_curv=10.0,
                                  pool_sigma_px=2.0 if method == "piecewise_pool" else 0.0,
                                  verbose=verbose)
        Hm, rate = sts.window_mean_terms(fit)
        vxm = vx.mean("time", skipna=True) if "time" in vx.dims else vx
        vym = vy.mean("time", skipna=True) if "time" in vy.dims else vy
        fd = flux_divergence(Hm, vxm, vym)
        a = a_dot if isinstance(a_dot, xr.DataArray) else xr.DataArray(a_dot)
        melt = rate + fd - a.broadcast_like(Hm)
        info["knot_spacing_yr"] = float(fit.attrs["knot_spacing_yr"])
        return xr.Dataset({"melt_rate": melt, "dHdt": rate, "flux_div": fd, "H_f_mean": Hm,
                           "count": fit["count"]}, attrs=info)
    if method == "lagrangian":
        from stereo_melt.melt import lagrangian_melt_rate
        ds = lagrangian_melt_rate(st, vx, vy, a_dot=a_dot, d=firn, dt_yr=0.05, seed_stride=1,
                                  output="path", aggregator="pair_median", pairs="all",
                                  min_dt_yr=1.5, max_dt_yr=2.5)
        return xr.Dataset({"melt_rate": ds.melt_rate})
    work = st
    if method in ("edit", "edit_screens"):
        work, d = sts.scaled_residual_edit(work, verbose=verbose)
        info["edit_rejected"] = int(d.flags.sum())
    if method == "edit_k5":
        work, d = sts.scaled_residual_edit(work, k=5.0, max_iter=3, verbose=verbose)
        info["edit_rejected"] = int(d.flags.sum())
    if method == "nbr":
        work, d = sts.neighbour_consistency_edit(work, verbose=verbose)
        info["nbr_rejected"] = int(d.flags.sum())
    if method in ("screens", "edit_screens"):
        work, d = sts.epoch_screens(work, sigma_px=8.0, verbose=verbose)
        sc = d.screens.values
        info["screen_rms"] = float(np.sqrt(np.nanmean(sc * sc)))
    from pig.run_melt import epoch_weights
    ds = eulerian_melt_rate(work, vx, vy, a_dot=a_dot, d=firn, robust_dh_dt=True, epoch_sigma=epoch_weights(work))
    ds.attrs.update(info)
    return ds[["melt_rate", "dHdt", "flux_div", "H_f_mean", "count"]].assign_attrs(ds.attrs)


def run_one(args) -> int:
    t0 = time.time()
    window = tuple(int(v) for v in args.window.split(",")) if args.window else None
    st, vx, vy, a_dot, firn, vel_source, full = load_inputs(args.tag, window, args.split, crop=args.crop,
                                                            split_ref=args.split_ref)
    print(f"[{args.method}/{args.split}] {st.sizes['time']} epochs; "
          f"grid {st.sizes['y']}x{st.sizes['x']}; velocity {vel_source[:60]}", flush=True)
    ds = solve(args.method, st, vx, vy, a_dot, firn)
    m = ds.melt_rate.values
    print(f"[{args.method}/{args.split}] {int(np.isfinite(m).sum())} finite px; flux "
          f"{-np.nansum(m) * PX_AREA * RHO_I_FLUX / 1e12:.1f} Gt/yr; accretion>+2 "
          f"{np.nanmean(m[np.isfinite(m)] > 2) * 100:.1f}%  ({time.time() - t0:.0f}s)", flush=True)
    ds.attrs.update(method=args.method + args.label, split=args.split, split_ref=args.split_ref, tag=args.tag,
                    velocity=vel_source,
                    alt_stacks=os.environ.get("PIG_ALT_STACKS", ""), epoch_weights=os.environ.get("PIG_EPOCH_WEIGHTS", ""),
                    alt_edit_k=os.environ.get("PIG_ALT_EDIT_K", "4") if os.environ.get("PIG_ALT_STACKS") else "",
                    n_epochs=int(st.sizes["time"]), window=json.dumps(window),
                    crop=int(args.crop), elapsed_s=float(time.time() - t0))
    if args.crop and not window:
        ds = ds.reindex(y=full[0], x=full[1])                 # back on the full grid, NaN outside
    out = out_path(args.method + args.label, args.split, args.tag) if not window else (
        config.PROCESSED_DIR / f"pig_accretion_draft_smoke_{args.method}_{args.split}.nc")
    ds.to_netcdf(out, encoding={k: {"zlib": True, "complevel": 4} for k in ds.data_vars})
    print(f"wrote {out}", flush=True)
    return 0


def run_bootstrap(args) -> int:
    t0 = time.time()
    stack, vx, vy, a_dot, firn, vel_source, _ = load_inputs(args.tag)
    stack = stack.load()

    def fn(ix):
        return solve(args.method, stack.isel(time=ix), vx, vy, a_dot, firn, verbose=False).melt_rate.values

    print(f"[bootstrap {args.method}] {args.bootstrap} replicates of {stack.sizes['time']} epochs, "
          f"{args.jobs} workers", flush=True)
    reps = sts.epoch_bootstrap(fn, stack.sizes["time"], n_boot=args.bootstrap, seed=0, n_jobs=args.jobs)
    full = fn(np.arange(stack.sizes["time"]))
    # integrate every replicate on ONE pixel set (finite in the full solve and in every replicate):
    # a replicate's own finite set moves with the draw, which would put coverage into the flux spread
    fixed = np.isfinite(full) & np.all(np.isfinite(reps), axis=0)
    flux = -np.sum(np.where(fixed[None], reps, 0.0), axis=(1, 2)) * PX_AREA * RHO_I_FLUX / 1e12
    flux_full = float(-np.sum(np.where(fixed, full, 0.0)) * PX_AREA * RHO_I_FLUX / 1e12)
    sd = np.nanstd(reps, axis=0)
    out = config.PROCESSED_DIR / f"pig_accretion_bootstrap_250m_{args.tag}_{args.method}.nc"
    like = stack.isel(time=0, drop=True)
    xr.Dataset({"melt_sd": like.copy(data=sd), "melt_boot_mean": like.copy(data=np.nanmean(reps, 0)),
                "melt_full": like.copy(data=full), "fixed_mask": like.copy(data=fixed),
                "melt_boot": (("rep",) + like.dims, reps.astype(np.float32)),
                "flux_boot": ("rep", flux)},
               coords=like.coords,
               attrs=dict(method=args.method, n_boot=args.bootstrap, velocity=vel_source, flux_full=flux_full,
                          elapsed_s=float(time.time() - t0))).to_netcdf(out)
    print(f"[bootstrap {args.method}] flux on {int(fixed.sum())} fixed px: full {flux_full:.1f}, replicates "
          f"{np.mean(flux):.1f} +- {np.std(flux, ddof=1):.1f} Gt/yr (n={len(flux)}); per-px sd median "
          f"{np.nanmedian(sd):.1f} m/yr  ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {out}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------- scoring

def _fmt(x: float, fmt: str) -> str:
    return "—" if not np.isfinite(x) else format(x, fmt)


def _nan_gauss(a: np.ndarray, s: float) -> np.ndarray:
    if s <= 0:
        return a
    f = np.isfinite(a)
    num = ndimage.gaussian_filter(np.where(f, a, 0.0), s)
    den = ndimage.gaussian_filter(f.astype(float), s)
    return np.where(f, num / np.maximum(den, 1e-9), np.nan)


def _local_sigma(A: np.ndarray, B: np.ndarray, size: int = 9) -> np.ndarray:
    """Local full-stack noise sigma from the half-split: mean of (A-B)^2/4 over size x size px."""
    d2 = np.where(np.isfinite(A - B), (A - B) ** 2 / 4.0, np.nan)
    w = np.isfinite(d2).astype(float)
    loc = ndimage.uniform_filter(np.nan_to_num(d2), size) / np.maximum(ndimage.uniform_filter(w, size), 1e-9)
    return np.sqrt(np.where(w > 0, loc, np.nan))


def _lam_snr1(full: np.ndarray, A: np.ndarray, B: np.ndarray, mask: np.ndarray) -> float:
    from pig.plot_noise_floor import crossing
    from stereo_melt.spectra import radial_psd
    ys, xs = np.where(mask)
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    msk = mask[r0:r1, c0:c1]
    k, psd_f, _ = radial_psd(np.nan_to_num(full[r0:r1, c0:c1]), msk, 0.25, taper_px=6, fmin=1 / 40)
    _, psd_d, _ = radial_psd(np.nan_to_num((A - B)[r0:r1, c0:c1]), msk, 0.25, taper_px=6, fmin=1 / 40)
    psd_n = psd_d / 4.0
    kc = crossing(k, (psd_f - psd_n) / psd_n)
    return float("nan") if not np.isfinite(kc) else 1.0 / kc


def score(args) -> int:
    from pig.run_melt import load_stack, load_velocity_on_grid
    canon_m = xr.open_dataset(config.RESULTS_DIR / f"pig_melt_250m_{args.tag}_{W}.nc")
    canon_b = xr.open_dataset(config.PROCESSED_DIR / f"pig_melt_bridging_250m_{args.tag}_{W}.nc")
    canon = {"Lagrangian path [canon]": canon_m.melt_rate_lagrangian.values,
             "Eulerian+Helm [canon]": canon_b.eulerian_helm.values,
             "restored local+Helm [canon]": canon_b.restored_local_helm.values,
             "monolithic v2 [canon]": canon_b.monolithic_v2.values}
    drafts = {}
    for m in list(METHODS) + list(args.extra):
        name, _, tag = m.partition("@")                     # method[@tag]: a run on another stack variant
        paths = {s: out_path(name, s, tag or args.tag) for s in ("full", "A", "B")}
        if all(p.exists() for p in paths.values()):
            drafts[m] = {s: xr.open_dataset(p).melt_rate.values for s, p in paths.items()}
    if "eulerian" not in drafts:
        raise SystemExit("eulerian full/A/B not on disk yet -- it is the reference")
    stack = load_stack(f"pig_stack_250m_{args.tag}")
    vx, vy, _ = load_velocity_on_grid(stack)
    vxm = vx.mean("time", skipna=True) if "time" in vx.dims else vx
    vym = vy.mean("time", skipna=True) if "time" in vy.dims else vy
    spd = np.hypot(vxm, vym).values
    for sg in (1.0, 2.0, 4.0, 8.0):
        drafts[f"eulerian, Gaussian {sg * 0.25:g} km"] = {
            k: _nan_gauss(v, sg) for k, v in drafts["eulerian"].items()}
    # the ATL15 split, rebuilt from the Eulerian's own terms: pool H-bar, keep dH/dt
    eds = {sp: xr.open_dataset(out_path("eulerian", sp, args.tag)) for sp in ("full", "A", "B")}
    for label, sg, along in (("H-bar pooled 0.5 km", 2.0, False), ("H-bar pooled 1 km", 4.0, False),
                             ("H-bar along-flow 1 km", 4.0, True), ("H-bar along-flow 2 km", 8.0, True)):
        drafts[label] = {}
        for sp, d in eds.items():
            a_eff = d.dHdt + d.flux_div - d.melt_rate                     # the SMB the solve used
            Hp = sts.pool_reference_surface(d.H_f_mean, sg, weights=d["count"],
                                            flow=(vxm, vym) if along else None)
            drafts[label][sp] = (d.dHdt + flux_divergence(Hp, vxm, vym) - a_eff).values

    common = np.ones_like(drafts["eulerian"]["full"], dtype=bool)
    for v in canon.values():
        common &= np.isfinite(v)
    for d in drafts.values():
        for v in d.values():
            common &= np.isfinite(v)
    print(f"common px (every method's full + halves, and the canon fields): {int(common.sum())} "
          f"({common.sum() * PX_AREA / 1e6:.0f} km2)")
    rows = []
    for name, d in list(drafts.items()) + [(k, {"full": v}) for k, v in canon.items()]:
        full = d["full"]
        has_halves = "A" in d
        sig_loc = _local_sigma(d["A"], d["B"]) if has_halves else None
        lam = _lam_snr1(full, d["A"], d["B"], common) if has_halves else np.nan
        for cname, lo, hi in SPEED_CLASSES:
            msk = common & (spd >= lo) & (spd < hi)
            v = full[msk]
            r = dict(method=name, region=cname, n=int(msk.sum()),
                     flux=float(-v.sum() * PX_AREA * RHO_I_FLUX / 1e12), median=float(np.median(v)),
                     acc2=float((v > 2).mean() * 100), acc_flux=float(v[v > 0].sum() * PX_AREA * RHO_I_FLUX / 1e12),
                     noise=np.nan, signal=np.nan, snr=np.nan, sig_acc=np.nan,
                     lam_snr1_km=lam if cname == "all" else np.nan)
            if has_halves:
                a, b = d["A"][msk], d["B"][msk]
                noise_full = np.sqrt(np.mean(((a - b) / 2.0) ** 2))          # rms of (A-B)/2 = full-stack sigma
                cov = np.mean((a - a.mean()) * (b - b.mean()))
                r.update(noise=float(noise_full), signal=float(np.sqrt(max(cov, 0.0))),
                         snr=float(max(cov, 0.0) / noise_full ** 2),
                         sig_acc=float((v > 2 * sig_loc[msk]).mean() * 100))
            rows.append(r)
    # matched-noise reference: the plain-smoothing path of the Eulerian (0, 0.25 ... 2 km), interpolated
    # at each method's own noise, so a regularised draft is credited only for what smoothing cannot do
    for cname, _, _ in SPEED_CLASSES:
        path = sorted((r for r in rows if r["region"] == cname
                       and (r["method"] == "eulerian" or r["method"].startswith("eulerian, Gaussian"))),
                      key=lambda q: q["noise"])
        nz = np.array([q["noise"] for q in path])
        for r in rows:
            if r["region"] != cname or not np.isfinite(r["noise"]):
                continue
            inside = nz.min() <= r["noise"] <= nz.max()
            for key in ("acc2", "sig_acc", "signal"):
                r[f"{key}_matched"] = (float(np.interp(r["noise"], nz, [q[key] for q in path]))
                                       if inside else float("nan"))
    out = config.PROCESSED_DIR / f"pig_accretion_draft_scores_{args.tag}{args.score_label}.json"
    out.write_text(json.dumps(rows, indent=1))
    for cname, _, _ in SPEED_CLASSES:
        print(f"\n== {cname}")
        print(f"  {'method':32s} {'flux':>6s} {'median':>7s} {'acc>+2%':>8s} {'acc Gt/yr':>9s} "
              f"{'noise':>7s} {'signal':>7s} {'SNR':>6s} {'sig.acc%':>8s} {'λ(SNR=1)':>9s} "
              f"{'acc% @matched smoothing':>23s}")
        for r in rows:
            if r["region"] != cname:
                continue
            f = _fmt
            print(f"  {r['method']:32s} {r['flux']:6.1f} {r['median']:7.1f} {r['acc2']:8.1f} {r['acc_flux']:9.1f} "
                  f"{f(r['noise'], '7.1f'):>7s} {f(r['signal'], '7.1f'):>7s} {f(r['snr'], '6.2f'):>6s} "
                  f"{f(r['sig_acc'], '8.1f'):>8s} {f(r['lam_snr1_km'], '9.2f'):>9s} "
                  f"{f(r.get('acc2_matched', np.nan), '23.1f'):>23s}")
    print(f"\nwrote {out}")
    if args.figure:
        _figure(drafts, canon, common, spd, rows, args)
    return 0


def _figure(drafts, canon, common, spd, rows, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from stereo_melt.colormaps import add_melt_colorbar, melt_cmap, melt_norm
    names = [m for m in METHODS if m in drafts] + list(canon)
    fields = {**{m: drafts[m]["full"] for m in METHODS if m in drafts}, **canon}
    ys, xs = np.where(common)
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol)) + 1
    fig = plt.figure(figsize=(4.2 * ncol, 4.0 * nrow), constrained_layout=True)
    gs = fig.add_gridspec(nrow, ncol)
    cmap, norm = melt_cmap(), melt_norm(vmax=300)
    im = None
    for i, n in enumerate(names):
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        im = ax.imshow(np.where(common, fields[n], np.nan)[r0:r1, c0:c1], cmap=cmap, norm=norm)
        r = next(q for q in rows if q["method"] == n and q["region"] == "all")
        ax.set_title(f"{n}\n{r['flux']:.1f} Gt/yr, accretion>+2 {r['acc2']:.0f}%", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    add_melt_colorbar(fig, im, ax=fig.axes, shrink=0.6, pad=0.01, label="ḃ (m ice a⁻¹), negative = melt")
    ax = fig.add_subplot(gs[nrow - 1, :2])
    for n in list(drafts):
        r = next(q for q in rows if q["method"] == n and q["region"] == "fast >2 km/yr")
        mk = "s" if "Gaussian" in n else "o"
        ax.plot(r["noise"], r["acc2"], mk, ms=8, label=n)
    eul = [next(q for q in rows if q["method"] == n and q["region"] == "fast >2 km/yr")
           for n in drafts if n.startswith("eulerian")]
    eul.sort(key=lambda q: q["noise"])
    ax.plot([q["noise"] for q in eul], [q["acc2"] for q in eul], "k--", lw=1, label="Eulerian smoothing path")
    ax.set_xlabel("fast-trunk noise σ (m/yr, half-split)")
    ax.set_ylabel("fast-trunk pixels with ḃ > +2 m/yr (%)")
    ax.legend(fontsize=7, ncol=2)
    ax = fig.add_subplot(gs[nrow - 1, 2:])
    for n in list(drafts):
        r = next(q for q in rows if q["method"] == n and q["region"] == "all")
        ax.plot(r["lam_snr1_km"], r["sig_acc"], "s" if "Gaussian" in n else "o", ms=8, label=n)
    ax.set_xlabel("resolution λ(SNR=1), km")
    ax.set_ylabel("significant accretion (> 2σ local), % of shelf")
    out = config.FIGURES_DIR / f"pig_accretion_drafts_{args.tag}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS, default="eulerian")
    ap.add_argument("--split", choices=("full", "A", "B"), default="full")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--window", default="", help="r0,r1,c0,c1 smoke-test window (writes a _smoke_ file)")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--crop", action="store_true",
                    help="solve on the floating mask's bounding box (+ margin) and write back on the full "
                         "grid: dH/dt and H-bar bit-identical, melt to 1e-10 m/yr (finite-difference rounding), a "
                         "fraction of the memory -- for stacks with altimetry merged in")
    ap.add_argument("--label", default="", help="output-name suffix, e.g. _alt for a run with PIG_ALT_STACKS set")
    ap.add_argument("--split-ref", default="", help="split the halves on this stack tag's partition (by dem_id), "
                    "to compare a stack variant that dropped strips on the same halves; pair with a --label")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="more runs to score: a labelled method (eulerian_alt) or method@tag for a run on "
                         "another stack variant (eulerian@is2ctempo_sheltilt_qcey_tidetime)")
    ap.add_argument("--score-label", default="",
                    help="suffix for the scores JSON, so a scoring with --extra runs (whose pixels narrow the "
                         "common set) does not overwrite the drafts-only scores the figures read")
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.score:
        return score(args)
    if args.bootstrap:
        return run_bootstrap(args)
    return run_one(args)


if __name__ == "__main__":
    raise SystemExit(main())
