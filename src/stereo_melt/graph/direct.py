# Copyright (C) 2026 by Andrew Hoffman <andrewohoffman@gmail.com>
#
# This file is part of stereo_melt.
#
# stereo_melt is free software: you can redistribute it and/or modify it
# under the terms of the MIT License. See the LICENSE file in the project
# root for full terms.

r"""The epoch graph's least-squares problem by elimination instead of conjugate gradients.

Same rows, priors and robust reweighting as :func:`~stereo_melt.graph.adjust.adjust`. The surface unknowns of a pixel only meet the epochs
seen there, so each pixel's block ``H_p`` (``q x q``) is factored and taken out exactly; what is left couples the epochs' offsets, slopes, shared
biases and correction fields, a dense symmetric matrix of about ten thousand unknowns::

    S = J^T W J + P - sum_p C_p^T H_p^-1 C_p,      C_p = sum_{i in p} w_i g_i J_i

It costs the same however weak the priors are, which is where conjugate gradients take hundreds of passes over the observations.
"""
from __future__ import annotations

import time

import numba as nb
import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sp

from .adjust import GraphSolution, _robust_scale
from .epoch_graph import EpochGraph


@nb.njit(cache=True, fastmath=False)
def _factor(H, q):
    """Cholesky factor (lower) of ``H[:q, :q]`` in place."""
    for j in range(q):
        d = H[j, j]
        for k in range(j):
            d -= H[j, k] * H[j, k]
        d = np.sqrt(d)
        H[j, j] = d
        for i in range(j + 1, q):
            v = H[i, j]
            for k in range(j):
                v -= H[i, k] * H[j, k]
            H[i, j] = v / d


@nb.njit(cache=True)
def _pixel(p, ptr, gc, gv, w, b, Jp, Ji, Jx, prior, q, loc, cols, C, H, c):
    """Pixel ``p``'s ``H`` (factored), ``L^-1 c`` and ``L^-1 C`` (one row of ``C`` per epoch unknown); returns their number."""
    m = 0
    H[:] = prior
    c[:] = 0.0
    ng = gc.shape[1]
    for i in range(ptr[p], ptr[p + 1]):
        wi = w[i]
        if wi == 0.0:
            continue
        for a in range(ng):
            ga = gv[i, a]
            if ga == 0.0:
                continue
            c[gc[i, a]] += wi * b[i] * ga
            for e in range(ng):
                H[gc[i, a], gc[i, e]] += wi * ga * gv[i, e]
        for k in range(Jp[i], Jp[i + 1]):
            j = Ji[k]
            r = loc[j]
            if r < 0:
                r = m
                loc[j] = r
                cols[r] = j
                C[r, :] = 0.0
                m += 1
            for a in range(ng):
                C[r, gc[i, a]] += wi * gv[i, a] * Jx[k]
    _factor(H, q)
    for a in range(q):                                           # forward substitution on c and on every row of C
        v = c[a]
        for k in range(a):
            v -= H[a, k] * c[k]
        c[a] = v / H[a, a]
    for r in range(m):
        loc[cols[r]] = -1
        for a in range(q):
            v = C[r, a]
            for k in range(a):
                v -= H[a, k] * C[r, k]
            C[r, a] = v / H[a, a]
    return m


@nb.njit(cache=True, parallel=True)
def _reduce(ptr, gc, gv, w, b, Jp, Ji, Jx, prior, P, widest, nthreads):
    """The reduced matrix (lower triangle) and right side without ``J^T W J``, summed over the threads."""
    q, npx = prior.shape[0], ptr.size - 1
    S, R = np.zeros((nthreads, P, P)), np.zeros((nthreads, P))
    edges = np.linspace(0, npx, 64 * nthreads + 1).astype(np.int64)
    for t in nb.prange(nthreads):
        loc, cols, C = np.full(P, -1, np.int64), np.zeros(widest, np.int64), np.zeros((widest, q))
        H, c = np.zeros((q, q)), np.zeros(q)
        for block in range(t, edges.size - 1, nthreads):
            for p in range(edges[block], edges[block + 1]):
                m = _pixel(p, ptr, gc, gv, w, b, Jp, Ji, Jx, prior, q, loc, cols, C, H, c)
                for r in range(m):
                    j = cols[r]
                    v = 0.0
                    for a in range(q):
                        v += C[r, a] * c[a]
                    R[t, j] -= v
                    for s in range(r + 1):
                        v = 0.0
                        for a in range(q):
                            v += C[r, a] * C[s, a]
                        k = cols[s]
                        if j >= k:
                            S[t, j, k] -= v
                        else:
                            S[t, k, j] -= v
    for j in nb.prange(P):
        for t in range(1, nthreads):
            S[0, j, :j + 1] += S[t, j, :j + 1]
            R[0, j] += R[t, j]
    return S[0], R[0]


@nb.njit(cache=True, parallel=True)
def _back(ptr, gc, gv, w, b, Jphi, prior):
    """Every pixel's surface unknowns at the solved epochs, ``H_p^-1 sum_i w_i g_i (b_i - J_i phi)``."""
    q, npx = prior.shape[0], ptr.size - 1
    out = np.zeros((npx, q))
    ng = gc.shape[1]
    for p in nb.prange(npx):
        H, c = prior.copy(), np.zeros(q)
        for i in range(ptr[p], ptr[p + 1]):
            for a in range(ng):
                ga = w[i] * gv[i, a]
                c[gc[i, a]] += ga * (b[i] - Jphi[i])
                for e in range(ng):
                    H[gc[i, a], gc[i, e]] += ga * gv[i, e]
        _factor(H, q)
        for a in range(q):
            for k in range(a):
                c[a] -= H[a, k] * c[k]
            c[a] /= H[a, a]
        for a in range(q - 1, -1, -1):
            for k in range(a + 1, q):
                c[a] -= H[k, a] * c[k]
            c[a] /= H[a, a]
        out[p] = c
    return out


def adjust_direct(graph: EpochGraph, *, pixel_sigma=(10.0, 1.0), pixel_precision=None, robust: bool = True, robust_c: float = 4.685,
                  robust_max_iter: int = 8, robust_tol: float = 1e-3, scale_by: str | None = None, threads: int = 8,
                  verbose: bool = True) -> GraphSolution:
    r"""Solve the graph's datum and surface parameters jointly, exactly; arguments and result of :func:`~stereo_melt.graph.adjust.adjust`."""
    t_all = time.time()
    nb.set_num_threads(threads)
    nodes, groups = graph.nodes, graph.groups
    K, G, npx, q = graph.n_nodes, len(groups), graph.n_pixels, graph.basis.shape[1]
    pix_prior = (np.diag(1.0 / np.broadcast_to(np.asarray(pixel_sigma, float), (q,)) ** 2) if pixel_precision is None
                 else np.asarray(pixel_precision, float).copy())
    if pix_prior.shape != (q, q):
        raise ValueError(f"pixel_precision must be {q} x {q}")
    # epoch side, the layout of adjust: offsets, x slopes, y slopes, shared biases, field nodes
    fit = nodes["fit_xy"].to_numpy(bool) & (nodes["n_obs"].to_numpy() > 0)
    nxy = int(fit.sum())
    col_x, col_y = np.full(K, -1), np.full(K, -1)
    col_x[fit], col_y[fit] = K + np.arange(nxy), K + nxy + np.arange(nxy)
    grp = nodes["group"].to_numpy(int)
    A = graph.obs_field.tocsr()
    F, f0 = A.shape[1], K + 2 * nxy + G
    P = f0 + F
    Q = graph.field_precision()
    prior = np.concatenate([1.0 / nodes["ez"].to_numpy(float) ** 2, 1.0 / nodes["ex"].to_numpy(float)[fit] ** 2, 1.0 / nodes["ey"].to_numpy(float)[fit] ** 2,
                            1.0 / groups["sigma"].to_numpy(float) ** 2 if G else np.zeros(0), np.zeros(F)])
    mean0 = np.concatenate([*(nodes.get(c, pd.Series(np.zeros(K))).to_numpy(float)[s] for c, s in (("dz0", slice(None)), ("dx0", fit), ("dy0", fit))), np.zeros(G + F)])

    o = np.argsort(graph.obs_pix, kind="stable")                        # everything in pixel order from here on
    k_i, b = graph.obs_node[o], graph.obs_val[o].astype(float)
    ptr = np.searchsorted(graph.obs_pix[o], np.arange(npx + 1))
    N, i = b.size, np.arange(b.size)
    f, g = fit[k_i], grp[k_i] >= 0
    J = sp.csr_matrix((np.concatenate([np.ones(N), graph.obs_xn[o][f], graph.obs_yn[o][f], np.ones(int(g.sum()))]),
                       (np.concatenate([i, i[f], i[f], i[g]]), np.concatenate([k_i, col_x[k_i[f]], col_y[k_i[f]], K + 2 * nxy + grp[k_i[g]]]))), shape=(N, f0))
    if F:
        J = sp.hstack([J, A[o]], format="csr")
    J.sort_indices()
    nz = graph.basis != 0
    m = max(1, int(nz.sum(axis=1).max()))
    gc = np.argsort(~nz, axis=1, kind="stable")[:, :m]
    gv = np.take_along_axis(graph.basis, gc, axis=1)[k_i].astype(float)
    gc = gc[k_i].astype(np.int64)
    Jp, Ji, Jx = J.indptr.astype(np.int64), J.indices.astype(np.int64), J.data.astype(float)
    widest = int(np.diff(Jp[ptr]).max()) + 1                            # no pixel meets more unknowns than its rows have entries
    ws = graph.obs_w[o] / nodes["obs_sigma"].to_numpy(float)[k_i] ** 2
    codes = floor = None
    if scale_by == "source":
        c, names = pd.factorize(nodes["source"].to_numpy())
        codes, sig = c[k_i], nodes["obs_sigma"].to_numpy(float)
        floor = np.array([np.median(sig[c == v]) for v in range(len(names))])

    def solve(w):
        S, R = _reduce(ptr, gc, gv, w, b, Jp, Ji, Jx, pix_prior, P, widest, threads)
        N1 = sp.tril((J.T @ sp.diags(w) @ J).tocsc() + sp.diags(prior), format="coo")
        S[N1.row, N1.col] += N1.data
        if F:
            Ql = sp.tril(Q, format="coo")
            S[f0 + Ql.row, f0 + Ql.col] += Ql.data
        rhs = R + J.T @ (w * b) + prior * mean0
        d = 1.0 / np.sqrt(np.diag(S))                                   # unit diagonal: slopes and offsets differ by decades
        S *= d[:, None]
        S *= d[None, :]
        phi = d * sla.cho_solve((sla.cholesky(S, lower=True, overwrite_a=True, check_finite=False), True), d * rhs, check_finite=False)
        Jphi = J @ phi
        theta = _back(ptr, gc, gv, w, b, Jphi, pix_prior)
        return phi, theta, b - Jphi - np.einsum("ia,ia->i", gv, theta[np.repeat(np.arange(npx), np.diff(ptr))[:, None], gc])

    if verbose:
        print(f"  [adjust, direct] {graph}; {P} epoch-side unknowns ({K} offsets, {nxy} planes, {G} group biases, {F} field nodes), "
              f"{npx * q} pixel unknowns eliminated, {threads} threads", flush=True)
    t0, w, n_irls, scales, tukey = time.time(), ws, 0, [], np.ones(N)
    phi, theta, resid = solve(w)
    if verbose:
        print(f"    first solve: {time.time() - t0:.1f}s", flush=True)
    for n in range(robust_max_iter if robust else 0):
        t1 = time.time()
        scale = _robust_scale(resid, codes, floor)
        if np.min(scale) < 1e-9:
            break
        u = resid / (robust_c * scale)
        tukey = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
        new = solve(ws * tukey)
        change = float(np.sqrt(np.sum((new[1] - theta) ** 2) + np.sum((new[0] - phi) ** 2)) / max(np.sqrt(np.sum(theta ** 2) + np.sum(phi ** 2)), 1e-12))
        phi, theta, resid = new
        n_irls = n + 1
        scales.append(np.unique(scale).tolist())
        if verbose:
            print(f"    IRLS iter {n_irls}/{robust_max_iter}: scale={np.min(scale):.3f}..{np.max(scale):.3f}m kept={np.mean(tukey > 0):.3f} "
                  f"mean_w={np.mean(tukey):.3f} rel_change={change:.2e}, {time.time() - t1:.1f}s", flush=True)
        if change < robust_tol:
            break

    out = nodes.copy()
    out["dz"] = phi[:K]
    out["dx"] = np.where(fit, phi[np.where(fit, col_x, 0)], 0.0)
    out["dy"] = np.where(fit, phi[np.where(fit, col_y, 0)], 0.0)
    gb = phi[K + 2 * nxy:f0]
    out["group_bias"] = np.where(grp >= 0, gb[np.maximum(grp, 0)] if G else 0.0, 0.0)
    nk = np.bincount(k_i, minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["weight_mean"] = np.where(nk > 0, np.bincount(k_i, weights=tukey, minlength=K) / nk, np.nan)
        out["weight_frac_kept"] = np.where(nk > 0, np.bincount(k_i, weights=(tukey > 0).astype(float), minlength=K) / nk, np.nan)
    gout = groups.copy()
    gout["bias"] = gb
    back = np.empty(N, np.int64)
    back[o] = i
    if verbose:
        print(f"  [adjust, direct] done in {time.time() - t_all:.1f}s", flush=True)
    return GraphSolution(nodes=out, groups=gout, pixel_coef=theta, weights=tukey[back], residuals=resid[back],
                         info=dict(n_irls=n_irls, scales=scales, solver="direct", elapsed_s=time.time() - t_all, unknowns_epoch_side=P, unknowns_pixel=npx * q),
                         fields={name: phi[f0 + sl.start:f0 + sl.stop].copy() for name, sl in graph.field_slices().items()})
