r"""Joint adjustment of an :class:`~stereo_melt.graph.EpochGraph`: every epoch's datum with the surface.

Weighted, Tikhonov-regularised least squares over the graph's observation model
(see :mod:`stereo_melt.graph.epoch_graph`)::

    min  sum_i w_i r_i^2  +  sum_p sum_j (c_pj / s_j)^2
         + sum_k [ ((a_k-a0_k)/ez_k)^2 + ((ax_k-ax0_k)/ex_k)^2 + ((ay_k-ay0_k)/ey_k)^2 ]  +  sum_g (beta_g/sg_g)^2
         + f^T Q f

with ``w_i = weight_i/obs_sigma_k^2`` (times a Tukey weight under IRLS), ``f`` the
correction fields' node values and ``Q`` their prior precision, prior means
``(a0, ax0, ay0)`` per node (zero unless the graph carries a measured datum, e.g. a
strip's control-residual plane) and ``s_j`` the
pixel priors (``Eint`` 10 m, ``Edhdt`` 1 m/day for the linear basis -- the tilt
fit's). Pixel unknowns couple only to the epochs that observed them, so they are
eliminated pixel by pixel in closed form and conjugate gradients run on the
Schur complement over the epoch parameters (a few per node, plus the shared
biases and field nodes), matrix-free, with the exact node-block diagonal (and
the exact diagonal of the bias and field blocks) as preconditioner. Every
observation of a node shares that node's basis row, which a piecewise-linear
basis makes sparse (two nonzeros), so the pixel-side kernels touch only the
nonzeros. Cost per iteration is linear in the number of observations; nothing
of size time x grid is formed.

With strip nodes only, a linear basis, unit ``obs_sigma`` and the tilt fit's
priors this is :func:`stereo_melt.coregister.tilt.fit_tilt_stack`'s objective;
the IRLS loop (global normal-consistent MAD scale, Tukey ``c``, stop on the
relative change of the whole parameter vector) is the same, so the two agree to
solver tolerance. The tilt fit's post-solve gauge move (offsets shifted to zero
mean, the mean put into the intercepts) is not applied here: on a graph with
anchoring sensors the priors set the datum.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xarray as xr

from .epoch_graph import EpochGraph


@dataclass
class GraphSolution:
    r"""Result of :func:`adjust`.

    ``nodes``: the graph's node table plus ``dz``, ``dx``, ``dy`` (offset and
    slopes), ``group_bias`` (the node's shared bias, 0 without a group),
    ``weight_mean`` / ``weight_frac_kept`` (final IRLS weights). ``groups``: the
    shared biases. ``pixel_coef``: ``(n_pixels, q)`` surface coefficients
    relative to ``z_ref``. ``weights``: final Tukey weight per observation.
    ``fields``: node values of each correction field, by name.
    """
    nodes: pd.DataFrame
    groups: pd.DataFrame
    pixel_coef: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray
    info: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)

    def field_grid(self, graph: EpochGraph, name: str) -> xr.DataArray:
        r"""A fitted correction field on the graph's ``(y, x)`` grid."""
        f = next(f for f in graph.fields if f.name == name)
        X, Y = np.meshgrid(graph.x, graph.y)
        return xr.DataArray(f.evaluate(self.fields[name], X, Y), dims=("y", "x"),
                            coords={"y": graph.y, "x": graph.x}, name=name)

    def pixel_fields(self, graph: EpochGraph) -> xr.Dataset:
        r"""Surface coefficients on the ``(y, x)`` grid; values (intercept, knots) absolute (``z_ref`` added)."""
        ny, nx = graph.y.size, graph.x.size
        out = {}
        for j, name in enumerate(graph.basis_names):
            f = np.full(ny * nx, np.nan)
            is_value = name == "intercept" or name.startswith("knot")         # surface values, not rates
            f[graph.pix_flat] = self.pixel_coef[:, j] + (graph.z_ref if is_value else 0.0)
            out[name] = (("y", "x"), f.reshape(ny, nx))
        sup = np.zeros(ny * nx, bool)
        sup[graph.pix_flat] = True
        out["obs_support"] = (("y", "x"), sup.reshape(ny, nx))
        return xr.Dataset(out, coords={"y": graph.y, "x": graph.x})


class _RowBasis:
    r"""The observations' basis rows as (column, value) nonzeros, padded to the widest row (``m``)."""

    def __init__(self, basis: np.ndarray, k_i: np.ndarray, p_i: np.ndarray, npx: int):
        K, q = basis.shape
        nz = basis != 0
        m = max(1, int(nz.sum(axis=1).max()))
        cols = np.argsort(~nz, axis=1, kind="stable")[:, :m]                # nonzero columns first
        vals = np.take_along_axis(basis, cols, axis=1)                      # zeros where padded
        self.q, self.m, self.npx = q, m, npx
        self.J = cols[k_i]                                                  # (N, m)
        self.V = vals[k_i]                                                  # (N, m)
        self.flat = [p_i * q + self.J[:, a] for a in range(m)]              # into (npx, q) ravelled
        self.pairs = [(a, c, p_i * q * q + self.J[:, a] * q + self.J[:, c]) for a in range(m) for c in range(m)]

    def pix_sum(self, u) -> np.ndarray:
        r"""``sum_i u_i g_i`` per pixel, ``(npx, q)``."""
        out = np.zeros(self.npx * self.q)
        for a in range(self.m):
            out += np.bincount(self.flat[a], weights=u * self.V[:, a], minlength=self.npx * self.q)
        return out.reshape(self.npx, self.q)

    def at(self, s) -> np.ndarray:
        r"""``g_i . s[p_i]`` per observation, for a ``(npx, q)`` pixel array."""
        flat = s.ravel()
        out = self.V[:, 0] * flat[self.flat[0]]
        for a in range(1, self.m):
            out += self.V[:, a] * flat[self.flat[a]]
        return out

    def blocks(self, w) -> np.ndarray:
        r"""``sum_i w_i g_i g_i^T`` per pixel, ``(npx, q, q)``."""
        out = np.zeros(self.npx * self.q * self.q)
        for a, c, idx in self.pairs:
            out += np.bincount(idx, weights=w * self.V[:, a] * self.V[:, c], minlength=out.size)
        return out.reshape(self.npx, self.q, self.q)

    def quad(self, w, Hinv) -> np.ndarray:
        r"""``w_i g_i^T Hinv_{p_i} g_i`` per observation (an observation's leverage in its pixel)."""
        flat = Hinv.ravel()
        out = np.zeros(self.V.shape[0])
        for a, c, idx in self.pairs:
            out += self.V[:, a] * self.V[:, c] * flat[idx]
        return w * out

    def keyed_sum(self, rows, inv, n_keys, weights) -> np.ndarray:
        r"""``sum`` of ``weights_r g_{rows_r}`` grouped by ``inv`` (key index per entry), ``(n_keys, q)``."""
        out = np.zeros(n_keys * self.q)
        for a in range(self.m):
            out += np.bincount(inv * self.q + self.J[rows, a], weights=weights * self.V[rows, a],
                               minlength=out.size)
        return out.reshape(n_keys, self.q)


def adjust(graph: EpochGraph, *, pixel_sigma=(10.0, 1.0), pixel_precision=None, robust: bool = True,
           robust_c: float = 4.685,
           robust_max_iter: int = 8, robust_tol: float = 1e-3, scale_by: str | None = None,
           pcg_rtol: float = 1e-10, pcg_maxiter: int | None = None, verbose: bool = True) -> GraphSolution:
    r"""Solve the graph's datum and surface parameters jointly (see the module docstring).

    ``pixel_sigma``: prior std per basis function (``Eint`` m, ``Edhdt`` m/day for the
    linear basis); ``pixel_precision`` (``q x q``) replaces it with a full prior precision,
    e.g. a curvature prior on a piecewise-linear basis (:func:`~stereo_melt.graph.hat_basis`).
    ``scale_by="source"`` estimates the IRLS scale per source rather than
    globally (heterogeneous sensors), never below the source's median ``obs_sigma``:
    a precise sensor's MAD about an imperfect surface model is set by where the model
    fits, and without the floor its rows are rejected wherever the model misfits
    (ICESat-2 and ATM on fast ice). ``None`` is the tilt fit's global scale.
    """
    t_all = time.time()
    nodes, groups = graph.nodes, graph.groups
    K, G, npx, q = graph.n_nodes, len(groups), graph.n_pixels, graph.basis.shape[1]
    if pixel_precision is None:
        pix_prior = np.diag(1.0 / np.broadcast_to(np.asarray(pixel_sigma, float), (q,)) ** 2)
    else:
        pix_prior = np.asarray(pixel_precision, float)
        if pix_prior.shape != (q, q):
            raise ValueError(f"pixel_precision must be {q} x {q}")

    # parameter layout: every node an offset; plane nodes two slopes; one column per group; field nodes last
    fit = nodes["fit_xy"].to_numpy(bool) & (nodes["n_obs"].to_numpy() > 0)
    nxy = int(fit.sum())
    col_x = np.full(K, -1)
    col_y = np.full(K, -1)
    col_x[fit] = K + np.arange(nxy)
    col_y[fit] = K + nxy + np.arange(nxy)
    grp = nodes["group"].to_numpy(int)
    col_g = np.where(grp >= 0, K + 2 * nxy + grp, -1)
    A = graph.obs_field.tocsr()                                            # (N, F) field design
    F = A.shape[1]
    f0 = K + 2 * nxy + G                                                   # first field column
    P = f0 + F
    Q = graph.field_precision()
    qdiag = Q.diagonal() if F else np.zeros(0)
    Qoff = (Q - sp.diags(qdiag)).tocsr() if F else None
    prior = np.concatenate([1.0 / nodes["ez"].to_numpy(float) ** 2,
                            1.0 / nodes["ex"].to_numpy(float)[fit] ** 2,
                            1.0 / nodes["ey"].to_numpy(float)[fit] ** 2,
                            1.0 / groups["sigma"].to_numpy(float) ** 2 if G else np.zeros(0), qdiag])
    mean0 = np.concatenate([nodes.get("dz0", pd.Series(np.zeros(K))).to_numpy(float),
                            nodes.get("dx0", pd.Series(np.zeros(K))).to_numpy(float)[fit],
                            nodes.get("dy0", pd.Series(np.zeros(K))).to_numpy(float)[fit], np.zeros(G),
                            np.zeros(F)])

    k_i, p_i, b = graph.obs_node, graph.obs_pix, graph.obs_val
    xn, yn = graph.obs_xn, graph.obs_yn
    cx, cy, cg = col_x[k_i], col_y[k_i], col_g[k_i]
    hx, hg = cx >= 0, cg >= 0
    rb = _RowBasis(graph.basis, k_i, p_i, npx)
    ws = graph.obs_w / nodes["obs_sigma"].to_numpy(float)[k_i] ** 2
    src_codes, scale_floor = None, None
    if scale_by == "source":
        codes, names = pd.factorize(nodes["source"].to_numpy())
        src_codes = codes[k_i]
        sig = nodes["obs_sigma"].to_numpy(float)
        scale_floor = np.array([np.median(sig[codes == c]) for c in range(len(names))])
    AT = A.T.tocsr() if F else None
    A_coo = A.tocoo() if F else None

    def Jv(v):
        out = v[k_i].copy()
        out[hx] += xn[hx] * v[cx[hx]] + yn[hx] * v[cy[hx]]
        out[hg] += v[cg[hg]]
        if F:
            out += A @ v[f0:]
        return out

    def JTu(u):
        out = np.bincount(k_i, weights=u, minlength=P).astype(float)
        out += np.bincount(cx[hx], weights=u[hx] * xn[hx], minlength=P)
        out += np.bincount(cy[hx], weights=u[hx] * yn[hx], minlength=P)
        out += np.bincount(cg[hg], weights=u[hg], minlength=P)
        if F:
            out[f0:] += AT @ u
        return out

    def prior_apply(v):                          # diagonal priors + the fields' off-diagonal precision
        out = prior * v
        if F:
            out[f0:] += Qoff @ v[f0:]
        return out

    def solve(w, x0=None):
        Hinv = np.linalg.inv(rb.blocks(w) + pix_prior[None])           # pixel blocks and their inverses

        def Hsolve(s):
            return np.einsum("pab,pb->pa", Hinv, s)

        def S(v):
            wj = w * Jv(v)
            return JTu(wj) + prior_apply(v) - JTu(w * rb.at(Hsolve(rb.pix_sum(wj))))

        c_rhs = rb.pix_sum(w * b)
        rhs = JTu(w * b) + prior_apply(mean0) - JTu(w * rb.at(Hsolve(c_rhs)))
        Minv = _block_jacobi(w, rb, Hinv, p_i, k_i, xn, yn, fit, K, nxy, col_x, col_y, cg, hg, G, npx, prior, P,
                             A_coo, f0)
        phi, it, rel = _pcg(S, rhs, Minv, pcg_rtol, pcg_maxiter or 10 * P, report_s=60.0 if verbose else None,
                            x0=x0)
        theta = Hsolve(c_rhs - rb.pix_sum(w * Jv(phi)))
        resid = b - rb.at(theta) - Jv(phi)
        return phi, theta, resid, it, rel

    if verbose:
        print(f"  [adjust] {graph}; {P} epoch-side unknowns ({K} offsets, {nxy} planes, {G} group biases, "
              f"{F} field nodes), {npx * q} pixel unknowns eliminated; basis rows {rb.m} nonzero(s) of {q}",
              flush=True)
    t0 = time.time()
    w = ws.copy()
    phi, theta, resid, it, rel = solve(w)
    if verbose:
        print(f"    initial solve: PCG {it} it (rel {rel:.1e}), {time.time() - t0:.1f}s", flush=True)
    tukey = np.ones_like(b)
    scales = []
    n_irls = 0
    if robust:
        for n in range(robust_max_iter):
            t1 = time.time()
            scale = _robust_scale(resid, src_codes, scale_floor)
            if np.min(scale) < 1e-9:
                if verbose:
                    print(f"    IRLS iter {n + 1}: scale below floor; stopping", flush=True)
                break
            u = resid / (robust_c * scale)
            tukey = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
            w = ws * tukey
            phi_n, theta_n, resid_n, it, rel = solve(w, x0=phi)               # warm start: weights change little
            old = np.concatenate([theta.ravel(), phi])
            new = np.concatenate([theta_n.ravel(), phi_n])
            change = float(np.linalg.norm(new - old)) / max(float(np.linalg.norm(old)), 1e-12)
            phi, theta, resid = phi_n, theta_n, resid_n
            n_irls = n + 1
            scales.append(np.atleast_1d(scale).tolist())
            if verbose:
                sc = scale if np.ndim(scale) == 0 else f"{np.min(scale):.3f}..{np.max(scale):.3f}"
                print(f"    IRLS iter {n_irls}/{robust_max_iter}: scale={sc if isinstance(sc, str) else f'{sc:.3f}'}m "
                      f"kept={np.mean(tukey > 0):.3f} mean_w={np.mean(tukey):.3f} rel_change={change:.2e} "
                      f"PCG {it} it, {time.time() - t1:.1f}s", flush=True)
            if change < robust_tol:
                break

    out = nodes.copy()
    out["dz"] = phi[:K]
    out["dx"] = np.where(fit, phi[np.where(fit, col_x, 0)], 0.0)
    out["dy"] = np.where(fit, phi[np.where(fit, col_y, 0)], 0.0)
    gb = phi[K + 2 * nxy:f0]
    out["group_bias"] = np.where(grp >= 0, gb[np.maximum(grp, 0)] if G else 0.0, 0.0)
    wm = np.bincount(k_i, weights=tukey, minlength=K)
    nk = np.bincount(k_i, minlength=K)
    kept = np.bincount(k_i, weights=(tukey > 0).astype(float), minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["weight_mean"] = np.where(nk > 0, wm / nk, np.nan)
        out["weight_frac_kept"] = np.where(nk > 0, kept / nk, np.nan)
    gout = groups.copy()
    gout["bias"] = gb
    info = dict(n_irls=n_irls, scales=scales, pcg_last_iters=it, pcg_last_rel=rel,
                elapsed_s=time.time() - t_all, unknowns_epoch_side=P, unknowns_pixel=npx * q)
    if verbose:
        print(f"  [adjust] done in {info['elapsed_s']:.1f}s", flush=True)
    fields = {name: phi[f0 + sl.start:f0 + sl.stop].copy() for name, sl in graph.field_slices().items()}
    return GraphSolution(nodes=out, groups=gout, pixel_coef=theta, weights=tukey, residuals=resid, info=info,
                         fields=fields)


def _robust_scale(resid, codes, floor=None):
    if codes is None:
        med = float(np.median(resid))
        return 1.4826 * float(np.median(np.abs(resid - med)))
    scale = np.empty_like(resid)
    for c in np.unique(codes):
        s = codes == c
        med = float(np.median(resid[s]))
        mad = 1.4826 * float(np.median(np.abs(resid[s] - med)))
        scale[s] = max(mad, float(floor[c])) if floor is not None else mad
    return scale


def _block_jacobi(w, rb, Hinv, p_i, k_i, xn, yn, fit, K, nxy, col_x, col_y, cg, hg, G, npx, prior, P,
                  A_coo=None, f0=None):
    r"""Inverse of the Schur complement's exact node blocks (and group and field diagonals), as a callable."""
    a = w - rb.quad(w, Hinv)                                             # w (1 - leverage in its pixel)
    J = [np.ones_like(xn), xn, yn]
    blk = np.zeros((K, 3, 3))
    for r in range(3):
        for c in range(r, 3):
            blk[:, r, c] = blk[:, c, r] = np.bincount(k_i, weights=a * J[r] * J[c], minlength=K)
    blk[:, 0, 0] += prior[:K]
    fi = np.flatnonzero(fit)
    blk[fi, 1, 1] += prior[col_x[fi]]
    blk[fi, 2, 2] += prior[col_y[fi]]
    inv1 = np.zeros(K)
    nf = ~fit
    inv1[nf] = 1.0 / blk[nf, 0, 0]
    inv3 = np.linalg.inv(blk[fit]) if nxy else np.zeros((0, 3, 3))

    def keyed_diag(rows, cols, coef, n_cols, prior_part):
        # sum_i w a^2 - sum_(col, pixel) u^T Hinv u + prior, u = sum over the pixel's rows of w a g
        key = cols.astype(np.int64) * npx + p_i[rows]
        uk, inv = np.unique(key, return_inverse=True)
        u = rb.keyed_sum(rows, inv, uk.size, w[rows] * coef)
        quad = np.einsum("ka,kab,kb->k", u, Hinv[uk % npx], u)
        return 1.0 / (np.bincount(cols, weights=w[rows] * coef * coef, minlength=n_cols)
                      - np.bincount(uk // npx, weights=quad, minlength=n_cols) + prior_part)

    g0 = K + 2 * nxy
    ginv = (keyed_diag(np.flatnonzero(hg), cg[hg] - g0, np.ones(int(hg.sum())), G, prior[g0:g0 + G])
            if G else np.zeros(0))
    F = P - (f0 if f0 is not None else P)
    finv = keyed_diag(A_coo.row, A_coo.col, A_coo.data, F, prior[f0:]) if F else np.zeros(0)
    cxf, cyf = col_x[fi], col_y[fi]

    def apply(r):
        z = np.empty_like(r)
        z[:K] = inv1 * r[:K]
        if nxy:
            v = np.stack([r[fi], r[cxf], r[cyf]], axis=1)
            s = np.einsum("kab,kb->ka", inv3, v)
            z[fi], z[cxf], z[cyf] = s[:, 0], s[:, 1], s[:, 2]
        if G:
            z[g0:g0 + G] = ginv * r[g0:g0 + G]
        if F:
            z[f0:] = finv * r[f0:]
        return z
    return apply


def _pcg(A, b, Minv, rtol, maxiter, report_s=None, x0=None):
    t0 = t_last = time.time()
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b.copy() if x0 is None else b - A(x)
    z = Minv(r)
    p = z.copy()
    rz = float(r @ z)
    nb = max(float(np.linalg.norm(b)), 1e-300)
    rel = float(np.linalg.norm(r)) / nb
    it = 0
    while rel > rtol and it < maxiter:
        Ap = A(p)
        alpha = rz / float(p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rel = float(np.linalg.norm(r)) / nb
        z = Minv(r)
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
        it += 1
        if report_s is not None and time.time() - t_last > report_s:
            t_last = time.time()
            print(f"      PCG it {it}: rel residual {rel:.1e} (target {rtol:.0e}), {t_last - t0:.0f}s", flush=True)
    return x, it, rel
