r"""Short-window advected ties between strips, and between strips and altimetry, over grounded and floating ice.

Two elevation epochs ``k`` (time ``t_k``) and ``l`` (``t_l``) that see the same ice within a few weeks are tied
by following the ice: the surface at ``x`` at ``t_l`` sat at ``x - u dt`` at ``t_k`` (``dt = t_l - t_k``) and
changed by its material derivative ``Ds/Dt`` on the way, so per cell

.. math::  z_k(x - u\,dt) + \widehat{Ds/Dt}(x)\,dt - z_l(x) = e_k(x) - e_l(x) - \gamma(x)\,dt + \text{noise},

where :math:`e` is each epoch's datum error and :math:`\gamma = Ds/Dt - \widehat{Ds/Dt}` the error of the prior
material derivative. A tie is the median of that difference over the cells of one tile (``tile`` cells square)
and one ice class (grounded, ``w = 0``, or fully floating, ``w = 1``, with ``w`` the strips' feathered floating
weight; the hinge band ``0 < w < 1`` is left out).

Datum model per strip: one plane over its whole footprint, ``d0 + dx (x - xbar) + dy (y - ybar)`` (the epoch
graph's parametrisation), plus an offset ``df`` on floating ice only (a tide / inverse-barometer residual):
``e(x) = P(x) + w(x) df``. Altimetry passes enter with their solved offsets removed and no unknowns of their
own. ``gamma`` is one unknown per coarse tile (``gamma_tile`` cells), constant in time: datum errors do not
grow with ``dt``, so ties at different ``dt`` separate the two. Anchor rows hold ``e = 0`` on tiles where the
caller trusts the datums already (e.g. static grounded ice, slow shelf).

The grounded prior is mass conservation over a fixed bed, ``Ds/Dt = a - H div(u) + u . grad(b)`` (no basal
melt); the floating prior, ``(a + m - H div(u)) / R`` with the melt ``m`` of a previous solve, is the caller's.
Solved with Tukey-weighted least squares (anchors and priors never down-weighted).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import ndimage
from scipy.sparse.linalg import spsolve

LINK_COLUMNS = ["k", "l", "source", "ice", "median_m", "nmad_m", "n", "cx", "cy", "gtile", "dt_days"]


def nan_gaussian(f: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Gaussian smoothing that ignores NaNs (NaN where ``f`` is NaN)."""
    m = np.isfinite(f)
    num = ndimage.gaussian_filter(np.where(m, f, 0.0), sigma_cells)
    den = ndimage.gaussian_filter(m.astype(float), sigma_cells)
    return np.where(m, num / np.maximum(den, 1e-9), np.nan)


def grounded_material_derivative(H, bed, ux, uy, smb, dx: float, smooth_cells: float = 4.0) -> np.ndarray:
    r"""``Ds/Dt = a - H div(u) + u . grad(b)`` (m/yr) on a north-up grid (rows: ``y`` descending).

    ``H`` ice thickness, ``bed`` bed elevation (m), ``ux, uy`` velocity (m/yr), ``smb`` surface mass balance
    (m ice/yr), ``dx`` the cell size (m). Divergence and bed gradient are taken on the raw fields; the result
    is smoothed with a ``smooth_cells`` Gaussian (NaN-aware).
    """
    u, v = np.nan_to_num(ux), np.nan_to_num(uy)
    div = np.gradient(u, dx, axis=1) + np.gradient(v, -dx, axis=0)
    bx = np.gradient(bed, dx, axis=1)
    by = np.gradient(bed, -dx, axis=0)
    d = smb - H * div + u * bx + v * by
    d = np.where(np.isfinite(H) & np.isfinite(bed), d, np.nan)
    return nan_gaussian(d, smooth_cells) if smooth_cells > 0 else d


def advect_sample(z: np.ndarray, fin: np.ndarray, r: np.ndarray, c: np.ndarray, ux, uy, dty: float, dx: float):
    """Epoch ``z`` sampled at the upstream position of cells ``(r, c)`` after ``dty`` years (bilinear).

    Returns ``(values, good)``: ``good`` where all four neighbours are finite.
    """
    cc = c - ux[r, c] * dty / dx
    rr = r + uy[r, c] * dty / dx                                # rows run north-up: y descends
    ok = np.isfinite(cc) & np.isfinite(rr)
    val = np.full(r.size, np.nan)
    good = np.zeros(r.size, bool)
    if not ok.any():
        return val, good
    coords = np.vstack([rr[ok], cc[ok]])
    ms = ndimage.map_coordinates(fin.astype(float), coords, order=1, mode="constant", cval=0.0)
    zs = ndimage.map_coordinates(np.where(fin, z, 0.0), coords, order=1, mode="constant", cval=0.0)
    idx = np.flatnonzero(ok)[ms > 0.999]
    val[idx] = zs[ms > 0.999]
    good[idx] = True
    return val, good


@dataclass
class TieGrid:
    """Grid-side inputs of the tie builder (all ``(ny, nx)``)."""

    x: np.ndarray                 # (nx,) cell centres
    y: np.ndarray                 # (ny,) descending
    ux: np.ndarray
    uy: np.ndarray
    dsdt: np.ndarray              # prior material derivative (m/yr); NaN where unknown -> no ties there
    wfloat: np.ndarray            # feathered floating weight, 0 grounded .. 1 floating
    tile: int = 32                # tie tile (cells)
    gamma_tile: int = 64          # Ds/Dt-correction tile (cells)
    min_cells: int = 50
    vt: np.ndarray | None = None  # optional (nt,) times of a time-varying velocity ``vx_t, vy_t`` (nt, ny, nx)
    vx_t: np.ndarray | None = None
    vy_t: np.ndarray | None = None

    def velocity(self, when):
        """Velocity at time ``when``: the nearest slice of the time-varying field (held constant outside its
        span), else the fixed ``ux, uy``."""
        if self.vt is None:
            return self.ux, self.uy
        i = int(np.argmin(np.abs(self.vt - np.datetime64(when, "ns"))))
        return self.vx_t[i], self.vy_t[i]

    def __post_init__(self):
        ny, nx = self.dsdt.shape
        self.dx = float(self.x[1] - self.x[0])
        self.X, self.Y = np.meshgrid(self.x, self.y)
        rows, cols = np.arange(ny)[:, None], np.arange(nx)[None, :]
        self.tile_id = (rows // self.tile) * 100000 + cols // self.tile
        self.gtile_id = (rows // self.gamma_tile) * 100000 + cols // self.gamma_tile
        self.ice = np.full((ny, nx), -1, np.int8)              # 0 grounded, 1 floating, -1 hinge / unknown
        self.ice[(self.wfloat <= 0.0) & np.isfinite(self.dsdt)] = 0
        self.ice[(self.wfloat >= 1.0) & np.isfinite(self.dsdt)] = 1

    def tile_rows(self, d: np.ndarray, r: np.ndarray, c: np.ndarray, min_cells: int | None = None):
        """(ice, median, nmad, n, cx, cy, gamma tile) per (tile, ice class) of differences ``d`` at ``(r, c)``."""
        min_cells = self.min_cells if min_cells is None else min_cells
        out = []
        ice = self.ice[r, c]
        key = self.tile_id[r, c] * 4 + (ice + 1)
        keep = ice >= 0
        if not keep.any():
            return out
        key, d, r, c, ice = key[keep], d[keep], r[keep], c[keep], ice[keep]
        order = np.argsort(key, kind="stable")
        key, d, r, c, ice = key[order], d[order], r[order], c[order], ice[order]
        bounds = np.flatnonzero(np.diff(key)) + 1
        for s, e in zip(np.r_[0, bounds], np.r_[bounds, key.size]):
            if e - s < min_cells:
                continue
            dm = d[s:e]
            med = float(np.median(dm))
            rr, cc = r[s:e], c[s:e]
            g_vals, g_cnt = np.unique(self.gtile_id[rr, cc], return_counts=True)
            gtile = int(g_vals[g_cnt.argmax()])                 # the coarse tile most of its cells sit in
            out.append(("grounded" if ice[s] == 0 else "floating", med, float(1.4826 * np.median(np.abs(dm - med))),
                        int(e - s), float(self.X[rr, cc].mean()), float(self.Y[rr, cc].mean()), gtile))
        return out


def strip_strip_ties(Z: np.ndarray, t: np.ndarray, grid: TieGrid, *, max_days: float = 30.0, group=None,
                     usable=None, verbose: bool = True) -> list:
    """Ties between strips ``k < l`` with ``0 < t_l - t_k <= max_days`` (``group``: tie only within a group)."""
    fin = np.isfinite(Z)
    known = grid.ice >= 0
    order = np.argsort(t)
    usable = np.ones(len(t), bool) if usable is None else usable
    group = np.zeros(len(t), int) if group is None else group
    links, t0 = [], time.time()
    for ii, k in enumerate(order):
        if not usable[k] or (fin[k] & known).sum() < grid.min_cells:
            continue
        for j in order[ii + 1:]:
            dt_d = (t[j] - t[k]) / np.timedelta64(1, "D")
            if dt_d > max_days:
                break
            if dt_d <= 0 or not usable[j] or group[k] != group[j]:
                continue
            r, c = np.nonzero(fin[j] & known)
            if r.size < grid.min_cells:
                continue
            dty = dt_d / 365.25
            u, v = grid.velocity(t[k] + (t[j] - t[k]) / 2)
            val, good = advect_sample(Z[k], fin[k], r, c, u, v, dty, grid.dx)
            if good.sum() < grid.min_cells:
                continue
            r, c = r[good], c[good]
            d = val[good] + grid.dsdt[r, c] * dty - Z[j][r, c]
            for row in grid.tile_rows(d, r, c):
                links.append((k, j, "strip") + row + (dt_d,))
        if verbose and ii % 100 == 0:
            print(f"    strip ties: {ii}/{len(order)} strips, {len(links)} ties ({time.time() - t0:.0f}s)", flush=True)
    return links


def strip_altimetry_ties(Z: np.ndarray, t: np.ndarray, passes, grid: TieGrid, *, max_days: float = 10.0,
                         min_cells: int = 10, usable=None, verbose: bool = True) -> list:
    """Ties between each strip and each altimetry pass within ``max_days``.

    ``passes``: iterable of ``(source, time, rows, cols, values)`` with the pass's own offset already removed.
    ``min_cells`` per tie is lower than the strip ties': a profiling track crosses a tile in ~``tile`` cells.
    Altimetry also fixes the one direction the strip ties cannot see, a datum drift linear in time traded
    against a uniform ``gamma``.
    """
    fin = np.isfinite(Z)
    usable = np.ones(len(t), bool) if usable is None else usable
    links, t0 = [], time.time()
    P = list(passes)
    tp = np.array([p[1] for p in P], dtype="datetime64[ns]")
    for k in range(len(t)):
        if not usable[k]:
            continue
        dts = (tp - t[k]) / np.timedelta64(1, "D")
        for j in np.flatnonzero(np.abs(dts) <= max_days):
            src, _, r, c, za = P[j]
            keep = grid.ice[r, c] >= 0
            if keep.sum() < min_cells:
                continue
            r, c, za = r[keep], c[keep], za[keep]
            dty = dts[j] / 365.25
            u, v = grid.velocity(t[k] + (tp[j] - t[k]) / 2)
            val, good = advect_sample(Z[k], fin[k], r, c, u, v, dty, grid.dx)
            if good.sum() < min_cells:
                continue
            r, c = r[good], c[good]
            d = val[good] + grid.dsdt[r, c] * dty - za[good]
            for row in grid.tile_rows(d, r, c, min_cells):
                links.append((k, -1, src) + row + (dts[j],))
    if verbose:
        print(f"    altimetry ties: {len(links)} ({time.time() - t0:.0f}s)", flush=True)
    return links


def anchor_rows(Z: np.ndarray, grid: TieGrid, trusted: np.ndarray, *, usable=None) -> list:
    """``e_k = 0`` rows per strip, tile and ice class, on the strip's ``trusted`` cells only."""
    fin = np.isfinite(Z)
    usable = np.ones(Z.shape[0], bool) if usable is None else usable
    links = []
    for k in np.flatnonzero(usable):
        r, c = np.nonzero(fin[k] & trusted & (grid.ice >= 0))
        for ice, _, _, n, cx, cy, gt in grid.tile_rows(np.zeros(r.size), r, c):
            links.append((k, -1, "anchor", ice, 0.0, 0.0, n, cx, cy, gt, 0.0))
    return links


@dataclass
class TieSolution:
    strips: pd.DataFrame          # k, d0, dx, dy, df, n_ties
    gamma: pd.DataFrame           # gtile, gamma (m/yr), n_ties
    links: pd.DataFrame           # with weight and residual
    info: dict


def solve_ties(links: pd.DataFrame, centres: np.ndarray, *, sig_d0: float = 1.0, sig_tilt: float = 2e-5,
               sig_df: float = 0.5, sig_gamma: float = 1.0, sig_model: float = 0.15, sig_anchor: float = 0.15,
               source_sigma: dict | None = None, irls: int = 6, offset_only: bool = False,
               verbose: bool = True) -> TieSolution:
    """Per-strip plane + floating offset and per-tile ``gamma`` from tie rows (see the module docstring).

    ``centres``: ``(n_epochs, 2)`` plane centroids ``(xbar, ybar)``. Row sigma = hypot(source sigma, 1.25 nmad /
    sqrt(n)); strip ties use ``sig_model``. Tukey IRLS (c = 4.685) on ties, never on anchors or priors.
    """
    src_sig = source_sigma or {}
    L = links.reset_index(drop=True)
    used = np.unique(np.r_[L.k.to_numpy(), L.l[L.l >= 0].to_numpy()]).astype(int)
    col = {int(k): i for i, k in enumerate(used)}
    gts = np.unique(L.gtile.to_numpy())
    gcol = {int(g): i for i, g in enumerate(gts)}
    nu, ng = used.size, gts.size
    npar = 4 * nu + ng
    rows, cols, vals = [], [], []
    m = len(L)
    fl = (L.ice == "floating").to_numpy()
    kk, ll = L.k.to_numpy().astype(int), L.l.to_numpy().astype(int)
    cx, cy, dtd = L.cx.to_numpy(), L.cy.to_numpy(), L.dt_days.to_numpy()
    is_anchor = (L.source == "anchor").to_numpy()
    for s_, ep in ((1.0, kk), (-1.0, ll)):
        has = ep >= 0
        i = np.flatnonzero(has)
        j = 4 * np.array([col[int(e)] for e in ep[has]], int)
        xb, yb = centres[ep[has], 0], centres[ep[has], 1]
        rows += [i, i, i]
        cols += [j, j + 1, j + 2]
        vals += [np.full(i.size, s_), s_ * (cx[i] - xb), s_ * (cy[i] - yb)]
        f = i[fl[i]]
        jf = 4 * np.array([col[int(e)] for e in ep[f]], int) + 3
        rows.append(f)
        cols.append(jf)
        vals.append(np.full(f.size, s_))
    gi = np.flatnonzero(~is_anchor)
    rows.append(gi)
    cols.append(4 * nu + np.array([gcol[int(g)] for g in L.gtile.to_numpy()[gi]], int))
    vals.append(-dtd[gi] / 365.25)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, npar))
    rhs = L.median_m.to_numpy(float)
    base = np.array([sig_anchor if a else (sig_model if s == "strip" else src_sig.get(s, sig_model))
                     for a, s in zip(is_anchor, L.source.to_numpy())])
    sig = np.where(is_anchor, base, np.hypot(base, 1.25 * L.nmad_m.to_numpy() / np.sqrt(np.maximum(L.n, 1))))
    tilt = 1e-9 if offset_only else sig_tilt
    psig = np.r_[np.tile([sig_d0, tilt, tilt, sig_df], nu), np.full(ng, sig_gamma)]
    w = np.ones(m)
    t0 = time.time()
    for it in range(irls + 1):
        Wd = sp.diags(w / sig ** 2)
        N = (A.T @ Wd @ A + sp.diags(1.0 / psig ** 2)).tocsc()
        x = spsolve(N, A.T @ (w / sig ** 2 * rhs))
        res = (A @ x - rhs) / sig
        s_ = 1.4826 * np.median(np.abs(res[~is_anchor & (w > 0)]))
        if it < irls:
            u = res / (4.685 * max(s_, 1.0))
            w = np.where(is_anchor, 1.0, np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0))
        if verbose:
            print(f"    IRLS {it}: ties kept {np.mean(w[~is_anchor] > 0):.3f}, standardised residual scale {s_:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    n_ties = np.bincount(np.r_[[col[int(k)] for k in kk], [col[int(e)] for e in ll if e >= 0]], minlength=nu)
    strips = pd.DataFrame({"k": used, "d0": x[0:4 * nu:4], "dx": x[1:4 * nu:4], "dy": x[2:4 * nu:4],
                           "df": x[3:4 * nu:4], "n_ties": n_ties})
    g_n = np.bincount([gcol[int(g)] for g in L.gtile.to_numpy()[gi]], minlength=ng)
    gamma = pd.DataFrame({"gtile": gts, "gamma": x[4 * nu:], "n_ties": g_n})
    L = L.assign(weight=w, residual_m=A @ x - rhs)
    info = {"ties": int((~is_anchor).sum()), "anchors": int(is_anchor.sum()), "strips": int(nu), "gamma_tiles": int(ng),
            "kept": float(np.mean(w[~is_anchor] > 0)), "residual_scale": float(s_)}
    return TieSolution(strips, gamma, L, info)


def correction_field(sol_row, centre, X, Y, wfloat) -> np.ndarray:
    """The datum error ``P(x) + w(x) df`` of one strip on the grid (subtract it from the strip)."""
    return (sol_row.d0 + sol_row.dx * (X - centre[0]) + sol_row.dy * (Y - centre[1])) + wfloat * sol_row.df
