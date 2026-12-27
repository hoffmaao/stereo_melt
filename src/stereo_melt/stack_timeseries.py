r"""Time-series tools for repeat-DEM stacks, borrowed from InSAR and altimetry practice.

DRAFT, opt-in: nothing in the production chain calls this module. Every tool
takes a ``(time, y, x)`` stack (freeboard or thickness; units are carried
through) and returns an edited or corrected stack, or a fitted time model, that
the existing solvers consume unchanged, so each draft can be scored
like-for-like against the solver it feeds.

``scaled_residual_edit``
    Iterative 3-sigma editing of observations against a robust per-pixel
    trend, each residual scaled by its epoch's noise and by a locally
    estimated roughness term, so that misfit from real surface texture is
    not taken for blunders (ICESat-2 ATL14/15 ATBD r005, sec. 3.4.7).
``neighbour_consistency_edit``
    Flags observations whose residual departs from the median residual of
    their 8 neighbours in the same epoch: isolated spikes, not coherent
    features (after the spatio-temporal consistency index of LiCSBAS,
    Morishita et al. 2020).
``epoch_screens``
    Per-epoch low-pass residual screens estimated from the stack's own
    redundancy and removed iteratively (common-scene stacking, Tymofyeyeva &
    Fialko 2015).
``piecewise_trend`` / ``window_mean_terms``
    Per-pixel piecewise-linear time model on fixed knots with a
    second-difference (temporal curvature) prior and Tukey IRLS, optionally
    pooled spatially by inverse-variance Gaussian weighting: a per-pixel
    reduction of the ATL15 space-time fit. ``window_mean_terms`` returns the
    window-mean thickness and rate a budget needs, referred to one common
    window for every pixel.
``epoch_bootstrap``
    Resample whole epochs with replacement and rerun a solver, for
    uncertainty that keeps each strip's spatial correlation (the velocity
    standard deviation of LiCSBAS and MintPy, applied to melt).

The residual model throughout is the robust per-pixel linear trend of
:func:`stereo_melt.kinematics.dh_dt`, the same fit the Eulerian solver uses
for :math:`\partial H/\partial t`.
"""
from __future__ import annotations

import multiprocessing as mp
import warnings
from collections.abc import Callable

import numpy as np
import xarray as xr
from scipy import ndimage

from .kinematics import SECONDS_PER_YEAR, dh_dt

_OFFSETS8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _t_seconds(stack: xr.DataArray) -> np.ndarray:
    """Seconds since the earliest sample, the time origin :func:`dh_dt` uses."""
    t_ns = stack["time"].values.astype("datetime64[ns]").astype("int64")
    return (t_ns - t_ns.min()).astype("float64") * 1e-9


def _trend_residuals(values: np.ndarray, like: xr.DataArray, min_count: int):
    """Robust per-pixel linear trend of ``values`` and the observation residuals."""
    reg = dh_dt(like.copy(data=values), min_count=min_count, robust=True)
    t = _t_seconds(like)
    pred = reg["intercept"].values[None] + reg["slope"].values[None] * t[:, None, None]
    return values - pred, pred


def _epoch_nmad(r: np.ndarray, min_n: int = 20) -> np.ndarray:
    """Per-epoch normalised MAD of residuals; epochs with too few samples take the median."""
    out = np.full(r.shape[0], np.nan)
    for k in range(r.shape[0]):
        v = r[k][np.isfinite(r[k])]
        if v.size >= min_n:
            out[k] = 1.4826 * np.median(np.abs(v - np.median(v)))
    pos = out[np.isfinite(out) & (out > 0)]
    # an error-free stack has zero spread everywhere: unit weights then, not 1/0
    fill = float(np.median(pos)) if pos.size else 1.0
    return np.where(np.isfinite(out) & (out > 0), out, fill)


def _rde(z: np.ndarray) -> float:
    """Robust dispersion estimate: half the 16-84th percentile spread."""
    p16, p84 = np.percentile(z, [16.0, 84.0])
    return 0.5 * float(p84 - p16)


def _local_roughness(r: np.ndarray, sig_k: np.ndarray, window_px: int,
                     cap: float | None, max_samples: int = 20000) -> np.ndarray:
    r"""Per-pixel roughness :math:`\sigma_{surf}` such that the scaled residuals have unit RDE.

    For each ``window_px`` block (stepped by half a window, so every pixel is
    covered by up to four blocks) solve
    :math:`\mathrm{RDE}\,[r / (\sigma_k^2 + \sigma_{surf}^2)^{1/2}] = 1` by
    bisection; zero where the epoch noise alone already explains the spread.
    Each pixel takes the mean over the blocks that cover it.
    """
    K, ny, nx = r.shape
    step = max(window_px // 2, 1)
    acc = np.zeros((ny, nx))
    cnt = np.zeros((ny, nx))
    rng = np.random.default_rng(0)
    sk_cube = np.broadcast_to(sig_k[:, None, None], r.shape)
    for y0 in range(0, ny, step):
        for x0 in range(0, nx, step):
            blk = r[:, y0:y0 + window_px, x0:x0 + window_px]
            fin = np.isfinite(blk)
            if fin.sum() < 50:
                continue
            vals = blk[fin]
            sk = sk_cube[:, y0:y0 + window_px, x0:x0 + window_px][fin]
            if vals.size > max_samples:
                pick = rng.choice(vals.size, max_samples, replace=False)
                vals, sk = vals[pick], sk[pick]

            def f(s, vals=vals, sk=sk):
                return _rde(vals / np.sqrt(sk * sk + s * s)) - 1.0

            if f(0.0) <= 0.0:
                s = 0.0
            else:
                lo, hi = 0.0, max(2.0 * _rde(vals), 1e-6)
                while f(hi) > 0.0:
                    hi *= 2.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if f(mid) > 0.0 else (lo, mid)
                s = hi
            if cap is not None:
                s = min(s, cap)
            acc[y0:y0 + window_px, x0:x0 + window_px] += s
            cnt[y0:y0 + window_px, x0:x0 + window_px] += 1.0
    return np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)


def scaled_residual_edit(
    stack: xr.DataArray,
    k: float = 3.0,
    window_px: int = 80,
    max_iter: int = 6,
    tol: float = 0.01,
    min_count: int = 5,
    roughness_cap: float | None = None,
    sigma_epoch: np.ndarray | None = None,
    verbose: bool = True,
) -> tuple[xr.DataArray, xr.Dataset]:
    r"""Iteratively remove observations whose scaled residual exceeds ``k``.

    Each pass refits the robust per-pixel trend, forms the residual
    :math:`r_{kp}` of every observation, and scales it by
    :math:`(\sigma_k^2 + \sigma_{surf,p}^2)^{1/2}`: ``sigma_epoch`` (default:
    the epoch's residual NMAD) plus a roughness term estimated over
    ``window_px`` blocks so that the scaled residuals have unit robust spread
    (ATL15 uses 20 x 20 km windows; 80 px at 250 m). Observations with
    :math:`|z| > k` are set to NaN. Passes stop after ``max_iter`` (ATL15: six)
    or once the fitted surface moves less than ``tol`` stack units.

    ``roughness_cap`` bounds :math:`\sigma_{surf}` (ATL15 caps it at 2 m of
    elevation) so that a block of genuinely bad data cannot widen its own
    tolerance without limit; the default leaves it uncapped.

    Returns the edited stack and a Dataset with the rejection ``flags``
    ``(time, y, x)``, the final ``roughness`` map and ``epoch_sigma``.
    """
    vals = np.asarray(stack.values, dtype=float).copy()
    flags = np.zeros(vals.shape, dtype=bool)
    pred_prev = None
    s_map = np.zeros(vals.shape[1:])
    sig_k = np.ones(vals.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for it in range(max_iter):
            r, pred = _trend_residuals(vals, stack, min_count)
            sig_k = _epoch_nmad(r) if sigma_epoch is None else np.asarray(sigma_epoch, float)
            s_map = _local_roughness(r, sig_k, window_px, roughness_cap)
            z = r / np.sqrt(sig_k[:, None, None] ** 2 + s_map[None] ** 2)
            new = np.isfinite(z) & (np.abs(z) > k)
            n_new = int(new.sum())
            vals[new] = np.nan
            flags |= new
            moved = (float(np.nanmax(np.abs(pred - pred_prev))) if pred_prev is not None
                     else float("inf"))
            if verbose:
                print(f"  [edit] pass {it + 1}/{max_iter}: rejected {n_new} obs "
                      f"(total {int(flags.sum())}, {flags.sum() / max(np.isfinite(stack.values).sum(), 1) * 100:.2f}%); "
                      f"epoch sigma median {np.median(sig_k):.2f}; roughness median "
                      f"{np.median(s_map[s_map > 0]) if (s_map > 0).any() else 0.0:.2f}, "
                      f"p90 {np.percentile(s_map, 90):.2f}; surface moved {moved:.3f}", flush=True)
            if n_new == 0 or moved < tol:
                break
            pred_prev = pred
    edited = stack.copy(data=vals)
    diag = xr.Dataset(
        {"flags": (stack.dims, flags),
         "roughness": (stack.dims[1:], s_map),
         "epoch_sigma": (("time",), sig_k)},
        coords=stack.coords,
        attrs={"k": k, "window_px": window_px, "method": "ATL15-style scaled-residual editing"},
    )
    return edited, diag


def neighbour_consistency_edit(
    stack: xr.DataArray,
    k: float = 5.0,
    min_neighbours: int = 4,
    min_count: int = 5,
    max_iter: int = 2,
    verbose: bool = True,
) -> tuple[xr.DataArray, xr.Dataset]:
    r"""Remove observations that disagree with their neighbours in the same epoch.

    For every observation the residual from the robust per-pixel trend is
    compared with the median residual of its 8 neighbours in the same epoch
    (static topography cancels in the residual; a feature wider than a few
    pixels is shared by the neighbours and passes). Departures beyond ``k``
    times the epoch's robust spread of departures, with at least
    ``min_neighbours`` finite neighbours, are set to NaN.

    Returns the edited stack and a Dataset with the ``flags``.
    """
    vals = np.asarray(stack.values, dtype=float).copy()
    flags = np.zeros(vals.shape, dtype=bool)
    K, ny, nx = vals.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for it in range(max_iter):
            r, _ = _trend_residuals(vals, stack, min_count)
            new = np.zeros(vals.shape, dtype=bool)
            for e in range(K):
                re = r[e]
                fin = np.isfinite(re)
                if fin.sum() < 50:
                    continue
                pad = np.pad(re, 1, constant_values=np.nan)
                nb = np.stack([pad[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx] for dy, dx in _OFFSETS8])
                nfin = np.isfinite(nb).sum(0)
                med = np.nanmedian(nb, axis=0)
                ok = fin & (nfin >= min_neighbours)
                if ok.sum() < 50:
                    continue
                d = (re - med)[ok]
                scale = 1.4826 * np.median(np.abs(d - np.median(d)))
                if not np.isfinite(scale) or scale <= 0:
                    continue
                bad = np.zeros_like(fin)
                bad[ok] = np.abs(d - np.median(d)) > k * scale
                new[e] = bad
            n_new = int(new.sum())
            vals[new] = np.nan
            flags |= new
            if verbose:
                print(f"  [nbr] pass {it + 1}/{max_iter}: rejected {n_new} obs "
                      f"(total {int(flags.sum())}, {flags.sum() / max(np.isfinite(stack.values).sum(), 1) * 100:.2f}%)",
                      flush=True)
            if n_new == 0:
                break
    edited = stack.copy(data=vals)
    diag = xr.Dataset({"flags": (stack.dims, flags)}, coords=stack.coords,
                      attrs={"k": k, "method": "neighbour-consistency editing"})
    return edited, diag


def epoch_screens(
    stack: xr.DataArray,
    sigma_px: float = 8.0,
    max_iter: int = 3,
    min_count: int = 5,
    min_support: float = 0.2,
    tol: float = 0.01,
    verbose: bool = True,
) -> tuple[xr.DataArray, xr.Dataset]:
    r"""Estimate and remove a smooth error screen for every epoch.

    Each pass fits the robust per-pixel trend to the screen-corrected stack,
    low-passes every epoch's residual map with a NaN-aware Gaussian of
    ``sigma_px`` restricted to that epoch's footprint (cells whose Gaussian
    support is below ``min_support`` get no screen), and adds the result to
    the epoch's screen. Whatever an epoch shares with its neighbours in space
    but not with the other epochs at the same pixels is attributed to that
    epoch, which is how common-scene stacking separates per-acquisition delays
    from deformation.

    Caveat: a real signal the linear trend cannot represent and that is
    coherent over ``sigma_px`` (features advected through the pixel, rate
    changes) is attributed to the epochs as well.

    Returns the corrected stack and a Dataset with the ``screens``.
    """
    raw = np.asarray(stack.values, dtype=float)
    fin_raw = np.isfinite(raw)
    S = np.zeros_like(raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for it in range(max_iter):
            r, _ = _trend_residuals(np.where(fin_raw, raw - S, np.nan), stack, min_count)
            dS = np.zeros_like(raw)
            for e in range(raw.shape[0]):
                re = r[e]
                fin = np.isfinite(re)
                if fin.sum() < 50:
                    continue
                num = ndimage.gaussian_filter(np.where(fin, re, 0.0), sigma_px, mode="constant")
                den = ndimage.gaussian_filter(fin.astype(float), sigma_px, mode="constant")
                dS[e] = np.where(fin & (den >= min_support), num / np.maximum(den, 1e-9), 0.0)
            S += dS
            change = float(np.max(np.abs(dS))) if dS.size else 0.0
            if verbose:
                sc = S[fin_raw]
                print(f"  [screens] pass {it + 1}/{max_iter}: screen rms {np.sqrt(np.mean(sc * sc)):.3f}, "
                      f"max increment {change:.3f}", flush=True)
            if change < tol:
                break
    corrected = stack.copy(data=np.where(fin_raw, raw - S, np.nan))
    diag = xr.Dataset({"screens": (stack.dims, np.where(fin_raw, S, np.nan))}, coords=stack.coords,
                      attrs={"sigma_px": sigma_px, "method": "common-scene epoch screens"})
    return corrected, diag


def _hat_basis(t: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Piecewise-linear (hat) basis of ``knots`` evaluated at times ``t`` -> (len(t), len(knots))."""
    B = np.zeros((t.size, knots.size))
    j = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, knots.size - 2)
    w = (t - knots[j]) / (knots[j + 1] - knots[j])
    rows = np.arange(t.size)
    B[rows, j] = 1.0 - w
    B[rows, j + 1] = w
    return B


def piecewise_trend(
    stack: xr.DataArray,
    knot_spacing_yr: float = 2.4,
    sigma_curv: float = 10.0,
    sigma_epoch: np.ndarray | None = None,
    min_count: int = 5,
    max_iter: int = 6,
    robust_c: float = 4.685,
    pool_sigma_px: float = 0.0,
    verbose: bool = True,
) -> xr.Dataset:
    r"""Per-pixel piecewise-linear time model with a temporal-curvature prior.

    The model is :math:`H_p(t) = \sum_m z_{pm}\,\phi_m(t)` on hat functions
    :math:`\phi_m` with knots every ``knot_spacing_yr`` across the stack's span
    (default 2.4 yr, three times the PIG trunk's mean per-pixel sampling
    interval: no faster variation is admitted than the sampling supports).
    Observations are weighted by ``1/sigma_epoch**2`` (default: each epoch's
    residual NMAD about the robust linear trend) times Tukey IRLS weights; the
    second differences of the knot values carry a Gaussian prior of standard
    deviation ``sigma_curv`` (stack units), which also interpolates knots
    inside data gaps and extrapolates linearly beyond a pixel's last data, as
    the NSBAS gap constraint does.

    ``pool_sigma_px > 0`` pools neighbours afterwards: every knot field is
    replaced by its inverse-variance-weighted Gaussian average, the per-pixel
    analogue of the spatial smoothness constraints of the ATL15 fit.

    Returns a Dataset with knot values ``z (knot, y, x)``, their standard
    deviations ``z_sd``, the knot times ``knot_yr`` (years since the first
    sample) and the per-pixel ``count``, ``t_first`` and ``t_last``.
    """
    t_yr = _t_seconds(stack) / SECONDS_PER_YEAR
    span = float(t_yr.max() - t_yr.min())
    n_seg = max(int(round(span / knot_spacing_yr)), 1)
    knots = np.linspace(t_yr.min(), t_yr.max(), n_seg + 1)
    B = _hat_basis(t_yr, knots)
    K, M = B.shape
    vals = np.asarray(stack.values, dtype=float)
    ny, nx = vals.shape[1:]
    Y = vals.reshape(K, -1)
    fin = np.isfinite(Y)
    count = fin.sum(0)
    valid = count >= min_count
    Yv = np.where(fin[:, valid], Y[:, valid], 0.0)
    finv = fin[:, valid]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if sigma_epoch is None:
            r, _ = _trend_residuals(vals, stack, min_count)
            sigma_epoch = _epoch_nmad(r)
    sig = np.asarray(sigma_epoch, float)
    w0 = finv / (sig[:, None] ** 2)
    D = np.diff(np.eye(M), n=2, axis=0)
    Preg = D.T @ D / sigma_curv ** 2 + 1e-12 * np.eye(M)
    G = (B[:, :, None] * B[:, None, :]).reshape(K, M * M)
    rw = np.ones_like(w0)
    z = np.zeros((valid.sum(), M))
    N = None
    for it in range(max_iter):
        w = w0 * rw
        N = (G.T @ w).T.reshape(-1, M, M) + Preg[None]
        rhs = (B.T @ (w * Yv)).T
        z_new = np.linalg.solve(N, rhs[..., None])[..., 0]
        res = np.where(finv, Yv - B @ z_new.T, np.nan)
        zs = res / sig[:, None]
        scale = 1.4826 * np.nanmedian(np.abs(zs - np.nanmedian(zs)))
        moved = float(np.max(np.abs(z_new - z))) if it else float("inf")
        z = z_new
        if not np.isfinite(scale) or scale < 1e-9:
            # an (almost) exact fit: nothing to down-weight, and the Tukey scale is undefined
            scale = 1.0
            break
        u = zs / (robust_c * scale)
        rw = np.where(finv & (np.abs(u) < 1.0), (1.0 - u * u) ** 2, 0.0)
        if verbose:
            print(f"  [piecewise] IRLS {it + 1}/{max_iter}: {M} knots every {span / n_seg:.2f} yr, "
                  f"scaled-residual MAD {scale:.3f}, kept {np.mean(rw[finv] > 0):.3f}, knots moved {moved:.3f}",
                  flush=True)
        if moved < 1e-3:
            break
    var = np.diagonal(np.linalg.inv(N), axis1=1, axis2=2) * max(scale, 1e-9) ** 2
    zf = np.full((M, ny * nx), np.nan)
    sdf = np.full((M, ny * nx), np.nan)
    zf[:, valid] = z.T
    sdf[:, valid] = np.sqrt(var).T
    zf = zf.reshape(M, ny, nx)
    sdf = sdf.reshape(M, ny, nx)
    if pool_sigma_px > 0:
        wgt = np.where(np.isfinite(zf) & (sdf > 0), 1.0 / np.maximum(sdf, 1e-9) ** 2, 0.0)
        num = np.stack([ndimage.gaussian_filter(np.where(wgt[m] > 0, zf[m] * wgt[m], 0.0), pool_sigma_px)
                        for m in range(M)])
        den = np.stack([ndimage.gaussian_filter(wgt[m], pool_sigma_px) for m in range(M)])
        pooled = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
        zf = np.where(np.isfinite(zf), pooled, np.nan)
    tt = np.where(fin, t_yr[:, None], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t_first = np.nanmin(tt, axis=0).reshape(ny, nx)
        t_last = np.nanmax(tt, axis=0).reshape(ny, nx)
    coords = {c: stack.coords[c] for c in ("y", "x") if c in stack.coords}
    return xr.Dataset(
        {"z": (("knot", "y", "x"), zf), "z_sd": (("knot", "y", "x"), sdf),
         "count": (("y", "x"), count.reshape(ny, nx)),
         "t_first": (("y", "x"), t_first), "t_last": (("y", "x"), t_last)},
        coords={**coords, "knot_yr": ("knot", knots)},
        attrs={"knot_spacing_yr": span / n_seg, "sigma_curv": sigma_curv,
               "pool_sigma_px": pool_sigma_px, "t0": str(stack.time.values.min())},
    )


def window_mean_terms(fit: xr.Dataset) -> tuple[xr.DataArray, xr.DataArray]:
    r"""Window-mean thickness and rate of a :func:`piecewise_trend` fit.

    The mean is the exact time average of the piecewise-linear model over the
    whole window (trapezoid rule on the knots) and the rate is the end-to-end
    change over the window length, so every pixel refers to the same window
    rather than to the epochs its own strips happen to sample. Rate in stack
    units per year.
    """
    z = fit["z"].values
    k = fit["knot_yr"].values
    T = float(k[-1] - k[0])
    wts = np.zeros(k.size)
    dk = np.diff(k)
    wts[:-1] += 0.5 * dk
    wts[1:] += 0.5 * dk
    mean = np.tensordot(wts / T, z, axes=(0, 0))
    rate = (z[-1] - z[0]) / T
    like = fit["count"]
    return like.copy(data=mean), like.copy(data=rate)


_BOOT_FN: Callable[[np.ndarray], np.ndarray] | None = None


def pool_reference_surface(
    H_mean: xr.DataArray,
    sigma_px: float,
    weights: xr.DataArray | np.ndarray | None = None,
    flow: tuple[xr.DataArray, xr.DataArray] | None = None,
) -> xr.DataArray:
    r"""Regularise the window-mean thickness before it enters :math:`\nabla\cdot(\bar H u)`.

    The ATL15 fit puts its strongest spatial prior on the reference surface
    and a separate, weaker one on the rate; this is that split for the
    Eulerian budget: :math:`\partial H/\partial t` keeps its own (unsmoothed)
    fit and only :math:`\bar H` is pooled. Pooling is a NaN-aware weighted
    Gaussian of ``sigma_px`` (``weights``, e.g. the per-pixel epoch count, set
    the relative confidence; default uniform). With ``flow=(vx, vy)`` the
    Gaussian runs along the local flow direction only, the one direction in
    which :math:`u\cdot\nabla\bar H` differentiates :math:`\bar H`, so
    across-flow structure keeps the grid's resolution. NaN cells stay NaN.
    """
    Hv = np.asarray(H_mean.values, dtype=float)
    fin = np.isfinite(Hv)
    w = np.ones_like(Hv) if weights is None else np.asarray(getattr(weights, "values", weights), dtype=float)
    w = np.where(fin & np.isfinite(w), w, 0.0)
    if sigma_px <= 0:
        return H_mean
    if flow is None:
        num = ndimage.gaussian_filter(np.where(w > 0, Hv * w, 0.0), sigma_px)
        den = ndimage.gaussian_filter(w, sigma_px)
    else:
        ux = np.asarray(flow[0].values, dtype=float)
        uy = np.asarray(flow[1].values, dtype=float)
        sp = np.hypot(ux, uy)
        ex = np.where(sp > 0, ux / np.maximum(sp, 1e-12), 0.0)
        ey = np.where(sp > 0, uy / np.maximum(sp, 1e-12), 0.0)
        ex, ey = np.nan_to_num(ex), np.nan_to_num(ey)
        # grid steps from the coordinates: rows run down the y axis (y descends on our stacks)
        dx = float(np.abs(np.diff(H_mean["x"].values[:2]))[0]) if "x" in H_mean.coords else 1.0
        dy_signed = float(np.diff(H_mean["y"].values[:2])[0]) if "y" in H_mean.coords else -1.0
        rr, cc = np.mgrid[0:Hv.shape[0], 0:Hv.shape[1]].astype(float)
        num = np.zeros_like(Hv)
        den = np.zeros_like(Hv)
        hw = np.where(w > 0, Hv * w, 0.0)
        for s in np.arange(-3.0 * sigma_px, 3.0 * sigma_px + 1e-9, 0.5):
            g = np.exp(-0.5 * (s / sigma_px) ** 2)
            dcol = ex * s                                   # s in pixels along the unit flow vector
            drow = ey * s * (dx / dy_signed)                # +north is -row when y descends
            coords = np.array([rr + drow, cc + dcol])
            num += g * ndimage.map_coordinates(hw, coords, order=1, mode="constant", cval=0.0)
            den += g * ndimage.map_coordinates(w, coords, order=1, mode="constant", cval=0.0)
    out = np.where(fin & (den > 0), num / np.maximum(den, 1e-30), np.nan)
    return H_mean.copy(data=out)


def _boot_worker(idx):
    # the solver is inherited through fork, so it never has to be pickled
    return _BOOT_FN(idx)


def epoch_bootstrap(
    fn: Callable[[np.ndarray], np.ndarray],
    n_epochs: int,
    n_boot: int = 24,
    seed: int = 0,
    n_jobs: int = 1,
) -> np.ndarray:
    r"""Rerun ``fn`` on ``n_boot`` resamplings of the epochs, drawn with replacement.

    ``fn`` maps an index array (length ``n_epochs``, repeats allowed) to a
    field; resampling whole epochs keeps every strip's spatially correlated
    error intact, so the spread of the replicates is an uncertainty for
    integrals over the map as well as for single pixels. With ``n_jobs > 1``
    replicates run in forked worker processes (``fn`` need not be picklable).
    Returns the stacked replicates ``(n_boot, ...)``.
    """
    global _BOOT_FN
    rng = np.random.default_rng(seed)
    draws = [np.sort(rng.integers(0, n_epochs, n_epochs)) for _ in range(n_boot)]
    if n_jobs <= 1:
        return np.stack([fn(d) for d in draws])
    _BOOT_FN = fn
    try:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            out = pool.map(_boot_worker, draws, chunksize=1)
    finally:
        _BOOT_FN = None
    return np.stack(out)
