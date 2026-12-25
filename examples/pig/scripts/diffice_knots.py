"""Ice-shelf viscosity from thickness and velocity with DIFFICE_jax, one viscosity field across several epochs.

DIFFICE_jax (Wang & Lai 2025) fits two networks to a shelf's observations, (x, y) -> (u, v, h) and (x, y) -> mu,
with the SSA momentum balance at collocation points and the calving-front stress condition at front points. Here
the first network takes (x, y, t), one input per epoch ("knot"), and the viscosity network keeps (x, y) only, so one
viscosity field must balance every knot's thickness and velocity; the SSA residual and the front condition of each
knot follow DIFFICE's isotropic forms, evaluated with that knot's time closed over, but written here with the
data's densities and a column-mean density that varies in space: with firn air ``d`` in a column of total thickness
``H`` the mean density is ``rho = rho_i (1 - d/H)``, and the depth-integrated driving term of a floating shelf is
``1/2 g grad[rho (1 - rho/rho_w) H^2]`` (the front condition ``1/2 g rho (1 - rho/rho_w) H^2``), so the equations
carry ``r = rho (1 - rho/rho_w) / [rho_i (1 - rho_i/rho_w)]`` and its gradient at every point (``r = 1`` without
firn). On Pine Island ``r`` is 1.2-1.3: a constant-density balance over-reads the viscosity by that much. The domain
is the data: each knot's velocity points (collocation points are drawn from them), thickness points (gridded or along
radar lines) and front points with outward normals, so a changing extent is just a different point set per knot.

Input: an .npz with ``knots`` (times, yr), and per knot ``k``: ``xy_u_k`` (N, 2) m, ``uv_k`` (N, 2) m/yr,
``xy_h_k`` (M, 2), ``h_k`` (M,) m (TOTAL thickness when firn is given), ``xy_f_k`` (F, 2), ``nn_f_k`` (F, 2) outward
unit normals, and optionally ``rfac_u_k``, ``rfacx_u_k``, ``rfacy_u_k`` (N,) the density factor and its gradient
(1/m) at the velocity points and ``rfac_f_k`` (F,) at the front. Output: an .npz with
the fitted u, v, h, mu (Pa s), strain rate, Glen fluidity ``A = (2 mu)^-n eps_e^(1-n)`` and the SSA residual at every
knot's velocity points, plus a json summary; a .pkl of the network parameters.

``--anisotropic``: two viscosities, ``mu_h`` for horizontal stretching and shear and ``mu_v`` for vertical shortening
(Wang, Lai, Prior & Cowen-Breen 2025; DIFFICE's eqn_aniso_zz), with the same density factor. ``--reg`` ties them as DIFFICE's
example does, by the squared difference of their roots, and is loosened to 1/80 of itself while Adam runs; with a weak tie from the
start (1e-3) the horizontal one of Pine Island ran off to nothing. ``--start`` begins from a one-viscosity run, with both equal to its.
The output then holds ``mu_k`` (= mu_h) and ``mu_v_k``.

Runs in the jaxmelt env (GPU; cuDNN from the pip wheels)::

    P=/home/hoffmaao/miniconda3/envs/jaxmelt
    CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$P/lib/python3.11/site-packages/nvidia/cudnn/lib:$P/lib \\
    XLA_PYTHON_CLIENT_PREALLOCATE=false $P/bin/python -u pig/scripts/diffice_knots.py --input IN.npz --out OUT \\
        [--adam 100000 --lbfgs 100000 --n-col 8000 --layers 6 --units 40]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from diffice_jax import adam_opt, lbfgs_opt, vectgrad
from diffice_jax.model.pinns.initialization import init_single_net
from diffice_jax.model.pinns.networks import neural_net

YR = 365.25 * 86400.0
RHO, RHO_W, G = 918.0, 1027.0, 9.81             # defaults; the data's densities come from --rho-i/--rho-w


# ----------------------------------------------------------------------------------------------- data
def load_knots(path):
    z = np.load(path)
    knots = np.asarray(z["knots"], float)
    K = []
    for k in range(knots.size):
        n_u, n_f = z[f"xy_u_{k}"].shape[0], z[f"xy_f_{k}"].shape[0]
        dens = f"rfac_u_{k}" in z.files
        K.append(dict(t=float(knots[k]), xy_u=np.asarray(z[f"xy_u_{k}"], float), uv=np.asarray(z[f"uv_{k}"], float) / YR,
                      xy_h=np.asarray(z[f"xy_h_{k}"], float), h=np.asarray(z[f"h_{k}"], float).reshape(-1, 1),
                      xy_f=np.asarray(z[f"xy_f_{k}"], float), nn_f=np.asarray(z[f"nn_f_{k}"], float),
                      r_u=np.asarray(z[f"rfac_u_{k}"], float) if dens else np.ones(n_u),
                      rx_u=np.asarray(z[f"rfacx_u_{k}"], float) if dens else np.zeros(n_u),
                      ry_u=np.asarray(z[f"rfacy_u_{k}"], float) if dens else np.zeros(n_u),
                      r_f=np.asarray(z[f"rfac_f_{k}"], float) if dens else np.ones(n_f), density=dens))
    return K


def normalize(K):
    """DIFFICE's normalization (preprocessing.normalize_data) over every knot at once, plus a time scale."""
    xy = np.vstack([k["xy_u"] for k in K])
    uv = np.vstack([k["uv"] for k in K])
    h = np.vstack([k["h"] for k in K])
    t = np.array([k["t"] for k in K])
    x_mean, y_mean = xy[:, 0].mean(), xy[:, 1].mean()
    x_range = (xy[:, 0].max() - xy[:, 0].min()) / 2
    y_range = (xy[:, 1].max() - xy[:, 1].min()) / 2
    u_mean, v_mean = uv[:, 0].mean(), uv[:, 1].mean()
    # one velocity scale for both components: DIFFICE scales u and v by their own spreads, which on a shelf flowing
    # along x weights the across-flow component (spread ~0.3 m/yr of numerical noise on the twins against ~200 m/yr
    # along flow) several hundred times more than the along-flow one, and the data loss then sits on that noise
    u_range = v_range = 2 * max(uv[:, 0].std(), uv[:, 1].std())
    h_mean, h_range = h.mean(), 2 * h.std()
    t_mean, t_range = t.mean(), max((t.max() - t.min()) / 2, 1e-6)
    l0m = max(x_range, y_range)
    dmean = jnp.array([x_mean, y_mean, u_mean, v_mean, h_mean])
    drange = jnp.array([x_range, y_range, u_range, v_range, h_range])
    norm = []
    for k in K:
        norm.append(dict(
            t=float((k["t"] - t_mean) / t_range),
            xy_u=jnp.array((k["xy_u"] - [x_mean, y_mean]) / [x_range, y_range]),
            uv=jnp.array((k["uv"] - [u_mean, v_mean]) / [u_range, v_range]),
            xy_h=jnp.array((k["xy_h"] - [x_mean, y_mean]) / [x_range, y_range]),
            h=jnp.array(k["h"] / h_mean),
            xy_f=jnp.array((k["xy_f"] - [x_mean, y_mean]) / [x_range, y_range]),
            nn_f=jnp.array(k["nn_f"]),
            rc=jnp.array(np.column_stack([k["r_u"], k["rx_u"] * l0m, k["ry_u"] * l0m])),
            r_f=jnp.array(k["r_f"].reshape(-1, 1))))
    scale = (dmean, drange)
    info = dict(x_mean=x_mean, y_mean=y_mean, x_range=x_range, y_range=y_range, u_mean=u_mean, v_mean=v_mean,
                u_range=u_range, v_range=v_range, h_mean=h_mean, h_range=h_range, t_mean=t_mean, t_range=t_range)
    return norm, scale, info


def sampler(norm, n_pt):
    """Per step and knot: n_pt = (velocity, thickness, collocation, front) points, drawn with replacement."""
    def dataf(key):
        keys = random.split(key, 4 * len(norm))
        out = []
        for j, k in enumerate(norm):
            k0, k1, k2, k3 = keys[4 * j: 4 * j + 4]
            iu = random.choice(k0, k["xy_u"].shape[0], (n_pt[0],))
            ih = random.choice(k1, k["xy_h"].shape[0], (n_pt[1],))
            ic = random.choice(k2, k["xy_u"].shape[0], (n_pt[2],))
            ib = random.choice(k3, k["xy_f"].shape[0], (n_pt[3],))
            out.append(dict(t=k["t"], x_smp=k["xy_u"][iu], u_smp=k["uv"][iu], xh_smp=k["xy_h"][ih], h_smp=k["h"][ih],
                            x_col=k["xy_u"][ic], rc_col=k["rc"][ic], x_bd=k["xy_f"][ib], nn_bd=k["nn_f"][ib],
                            r_bd=k["r_f"][ib]))
        return out
    return dataf


# ------------------------------------------------------------------------------------------ equations
def _ratios(scale):
    dmean, drange = scale[0:2]
    lx0, ly0, u0, v0 = drange[0:4]
    u0m, l0m = jnp.maximum(u0, v0), jnp.maximum(lx0, ly0)
    return u0 / u0m, v0 / u0m, lx0 / l0m, ly0 / l0m


def gov_eqn_rho(net, x, rc, scale):
    """DIFFICE's normalized isotropic SSA residual (eqn_iso.gov_eqn) with the driving term ``1/2 d(r h^2)/dx``:
    ``rc = [r, l0m dr/dx, l0m dr/dy]`` per point. The normalization scale is ``rho_i g (1 - rho_i/rho_w) h0^2 / l0m``
    with the data's densities (:func:`predict`), not DIFFICE's constants."""
    ru0, rv0, rx0, ry0 = _ratios(scale)
    r, rx, ry = rc[:, 0:1], rc[:, 1:2] / rx0, rc[:, 2:3] / ry0

    def first(xx):
        grad, sol = vectgrad(net, xx)
        h, mu, mv = sol[:, 2:3], sol[:, 3:4], sol[:, -1:]                       # one viscosity: the last column is mu
        u_x, u_y = grad[:, 0:1] * ru0 / rx0, grad[:, 1:2] * ru0 / ry0
        v_x, v_y = grad[:, 2:3] * rv0 / rx0, grad[:, 3:4] * rv0 / ry0
        h_x, h_y = grad[:, 4:5] / rx0, grad[:, 5:6] / ry0
        strate = (u_x ** 2 + v_y ** 2 + 0.25 * (u_y + v_x) ** 2 + u_x * v_y) ** 0.5
        return jnp.hstack([2 * h * (mu * u_x + mv * (u_x + v_y)), 2 * h * (mu * v_y + mv * (u_x + v_y)), mu * h * (u_y + v_x),
                           h, h_x, h_y, strate])
    grad_term, term = vectgrad(first, x)
    n_out = 7
    e1term1 = grad_term[:, 0 * 2 + 0: 0 * 2 + 1] / rx0          # d(term1_1)/dx
    e1term2 = grad_term[:, 2 * 2 + 1: 2 * 2 + 2] / ry0          # d(term12)/dy
    e2term1 = grad_term[:, 1 * 2 + 1: 1 * 2 + 2] / ry0          # d(term2_1)/dy
    e2term2 = grad_term[:, 2 * 2 + 0: 2 * 2 + 1] / rx0          # d(term12)/dx
    h, h_x, h_y, strate = term[:, 3:4], term[:, 4:5], term[:, 5:6], term[:, 6:7]
    e1term3 = r * h * h_x + 0.5 * h ** 2 * rx
    e2term3 = r * h * h_y + 0.5 * h ** 2 * ry
    e1 = e1term1 + e1term2 - e1term3
    e2 = e2term1 + e2term2 - e2term3
    del n_out
    return jnp.hstack([e1, e2]), jnp.hstack([e1term1, e1term2, e1term3, e2term1, e2term2, e2term3, strate])


def front_eqn_rho(net, x, nb, r, scale):
    """DIFFICE's normalized isotropic calving-front condition (eqn_iso.front_eqn) with ``1/2 r h`` on the right."""
    ru0, rv0, rx0, ry0 = _ratios(scale)
    grad, sol = vectgrad(net, x)
    h, mu, mv = sol[:, 2:3], sol[:, 3:4], sol[:, -1:]
    u_x, u_y = grad[:, 0:1] * ru0 / rx0, grad[:, 1:2] * ru0 / ry0
    v_x, v_y = grad[:, 2:3] * rv0 / rx0, grad[:, 3:4] * rv0 / ry0
    t11, t22 = 2 * (mu * u_x + mv * (u_x + v_y)), 2 * (mu * v_y + mv * (u_x + v_y))
    t12, th = mu * (u_y + v_x), 0.5 * r * h
    e1 = t11 * nb[:, 0:1] + t12 * nb[:, 1:2] - th * nb[:, 0:1]
    e2 = t12 * nb[:, 0:1] + t22 * nb[:, 1:2] - th * nb[:, 1:2]
    return jnp.hstack([e1, e2]), jnp.hstack([t11, t22, t12, th])


# ---------------------------------------------------------------------------------------------- model
def init_params(key, n_hl, n_unit, n_mu=1):
    k1, k2 = random.split(key)
    return [init_single_net(k1, [3] + n_hl * [n_unit] + [3]), init_single_net(k2, [2] + n_hl * [n_unit] + [n_mu])]


def predictor(scl=1.0, act_s=0):
    """(params, [x, y, t]) -> [u, v, h, mu (, mu_v)]: u, v, h from (x, y, t); mu from (x, y) only (the same at every knot)."""
    def f(params, x3):
        uvh = neural_net(params[0], x3, scl, act_s)
        mu = neural_net(params[1], x3[:, :2], scl, act_s)
        return jnp.hstack([uvh, jnp.exp(mu)])
    return f


def knot_net(predf, params, t):
    """The 4-output network of one knot as a function of (x, y), for DIFFICE's equation functions."""
    def net(xy):
        return predf(params, jnp.hstack([xy, jnp.full((xy.shape[0], 1), t)]))
    return net


def make_loss(predf, scale, lw, reg=0.0):
    data_weight = jnp.array([1.0, 1.0, 0.6])

    def loss_fun(params, data):
        tot_d = tot_e = tot_b = tot_r = 0.0
        parts = []
        for d in data:
            net = knot_net(predf, params, d["t"])
            u_pred = net(d["x_smp"])[:, 0:2]
            h_pred = net(d["xh_smp"])[:, 2:3]
            f_eqn, _ = gov_eqn_rho(net, d["x_col"], d["rc_col"], scale)
            f_bd, _ = front_eqn_rho(net, d["x_bd"], d["nn_bd"], d["r_bd"], scale)
            err = jnp.hstack([jnp.mean((u_pred - d["u_smp"]) ** 2, 0), jnp.mean((h_pred - d["h_smp"]) ** 2, 0)])
            e_eqn = jnp.mean(f_eqn ** 2, 0)
            e_bd = jnp.mean(f_bd ** 2, 0)
            if reg:
                m = net(d["x_col"])[:, 3:]
                tot_r = tot_r + jnp.mean(((jnp.sqrt(m[:, 0]) - jnp.sqrt(m[:, 1])) / 2) ** 2)
            tot_d = tot_d + jnp.sum(err * data_weight)
            tot_e = tot_e + jnp.sum(e_eqn)
            tot_b = tot_b + jnp.sum(e_bd)
            parts.append(jnp.hstack([err, e_eqn, e_bd]))
        n = len(data)
        tot_d, tot_e, tot_b = tot_d / n, tot_e / n, tot_b / n
        loss = (tot_d + lw[0] * tot_e + lw[1] * tot_b + reg * tot_r / n) / loss_fun.lref
        info = jnp.hstack([jnp.array([loss, tot_d, tot_e, tot_b]), jnp.mean(jnp.stack(parts), 0)])
        return loss, info
    loss_fun.lref = 1.0
    return loss_fun


# ------------------------------------------------------------------------------------------- outputs
def predict(predf, params, norm, K, scale, info, n_glen, rho_i=RHO, rho_w=RHO_W):
    """Dimensional fields; the equations and these scales use the data's densities (``--rho-i``, ``--rho-w``)."""
    dmean, drange = scale
    lx0, ly0, u0, v0 = [float(v) for v in drange[0:4]]
    h0 = float(dmean[4])
    u0m, l0m = max(u0, v0), max(lx0, ly0)
    gd_factor = 1.0                                  # the equations carry the data's densities themselves
    mu0 = rho_i * G * (1 - rho_i / rho_w) * h0 * (l0m / u0m)
    term0 = rho_i * G * (1 - rho_i / rho_w) * h0 ** 2 / l0m
    out = {}
    for j, (kn, k) in enumerate(zip(norm, K)):
        net = knot_net(predf, params, kn["t"])
        xy = kn["xy_u"]
        sol = np.asarray(net(xy))
        f_eqn, term = gov_eqn_rho(net, xy, kn["rc"], scale)
        u = sol[:, 0] * u0 + info["u_mean"]
        v = sol[:, 1] * v0 + info["v_mean"]
        h = sol[:, 2] * h0
        mu = sol[:, 3] * mu0
        strate = np.asarray(term[:, -1]) * (u0m / l0m)                     # 1/s
        A = (2 * mu) ** (-n_glen) * np.maximum(strate, 1e-14) ** (1 - n_glen)   # Pa^-n s^-1
        out[f"xy_{j}"] = k["xy_u"]
        out[f"u_{j}"], out[f"v_{j}"], out[f"h_{j}"] = u * YR, v * YR, h
        out[f"mu_{j}"], out[f"strain_{j}"] = mu, strate * YR
        if sol.shape[1] == 5:
            out[f"mu_v_{j}"] = sol[:, 4] * mu0
        out[f"A_glen{n_glen:g}_{j}"] = A * YR * 1e18                       # MPa^-n yr^-1
        out[f"resid_{j}"] = np.asarray(f_eqn) * term0                       # Pa (per m)
        out[f"u_obs_{j}"], out[f"v_obs_{j}"] = k["uv"][:, 0] * YR, k["uv"][:, 1] * YR
    out["gd_factor"] = gd_factor
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True, help="output stem (.npz, .json, .pkl)")
    ap.add_argument("--adam", type=int, default=100000)
    ap.add_argument("--lbfgs", type=int, default=100000)
    ap.add_argument("--params", default=None, help="network parameters of a finished run (.pkl): only evaluate them")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-col", type=int, default=8000, help="collocation points per step over all knots")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--units", type=int, default=40)
    ap.add_argument("--lw", type=float, nargs=2, default=(0.05, 0.1), help="weights of the equation and front losses")
    ap.add_argument("--anisotropic", action="store_true", help="two viscosities, mu_h and mu_v")
    ap.add_argument("--reg", type=float, default=0.25, help="first weight of ((sqrt(mu_h) - sqrt(mu_v)) / 2)^2 (normalized); only with --anisotropic")
    ap.add_argument("--start", default=None, help="with --anisotropic: network of a one-viscosity run (.pkl) to start from")
    ap.add_argument("--n-glen", type=float, default=3.0)
    ap.add_argument("--rho-i", type=float, default=918.0, help="ice density of the data's physics (twins: 917)")
    ap.add_argument("--rho-w", type=float, default=1027.0, help="water density of the data's physics (twins: 1020)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--knots", type=int, nargs="*", default=None, help="subset of knot indices")
    a = ap.parse_args()
    t0 = time.time()
    print(jax.devices(), flush=True)
    K = load_knots(a.input)
    if a.knots:
        K = [K[i] for i in a.knots]
    norm, scale, info = normalize(K)
    nk = len(K)
    per = max(200, a.n_col // nk)
    n_pt = (per, per, per, max(50, per // 10))
    print(f"{nk} knots at t = {[round(k['t'], 2) for k in K]}; points per knot: velocity "
          f"{[k['xy_u'].shape[0] for k in K]}, thickness {[k['xy_h'].shape[0] for k in K]}, front "
          f"{[k['xy_f'].shape[0] for k in K]}; per step and knot {n_pt}", flush=True)
    keys = random.split(random.PRNGKey(a.seed), 4)
    params = init_params(keys[0], a.layers, a.units, 2 if a.anisotropic else 1)
    predf = predictor()
    dataf = sampler(norm, n_pt)
    if a.start:                                              # both viscosities begin as the one of that run
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(a.start, "rb")))
        W, b = params[1][-1]
        params[1] = [*params[1][:-1], [jnp.concatenate([W, W], -1), jnp.concatenate([b, b], -1)]]
    lossf = make_loss(predf, scale, a.lw, a.reg if a.anisotropic else 0.0)
    lossf.lref = lref = float(lossf(params, dataf(keys[1]))[0])
    if a.params:                                             # evaluate a finished run's network again (its .pkl), no training
        a.adam = a.lbfgs = 0
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(a.params, "rb")))
    if a.adam:
        ties = a.reg * 10.0 ** -jnp.minimum(2 * jnp.arange(5) / 4, 1.9031) if a.anisotropic else [0.0]          # 1, 1/3, ... 1/80 of it
        for i, tie in enumerate(ties):
            lossf = make_loss(predf, scale, a.lw, float(tie))
            lossf.lref = lref
            params, hist = adam_opt(random.fold_in(keys[2], i) if i else keys[2], lossf, params, dataf, a.adam // len(ties), lr=a.lr)
            if a.anisotropic:                                # how far the two part as the tie loosens, and what that buys
                m = np.asarray(knot_net(predf, params, norm[0]["t"])(norm[0]["xy_u"]))[:, 3:]
                d, e, b = (np.mean([np.asarray(h[k]) for h in hist[-200:]]) for k in (1, 2, 3))
                print(f"  tie {float(tie):.4f}: losses data {d:.3e}, equations {e:.3e}, front {b:.3e}; mu_h / mu_v p5/50/95 {np.round(np.percentile(m[:, 0] / m[:, 1], (5, 50, 95)), 3)} ({time.time() - t0:.0f} s)", flush=True)
        print(f"Adam done ({time.time() - t0:.0f} s): loss {float(hist[-1][0]):.3e}", flush=True)
    if a.lbfgs:
        params, _ = lbfgs_opt(lossf, params, dataf(keys[3]), a.lbfgs)
        print(f"L-BFGS done ({time.time() - t0:.0f} s)", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".pkl"), "wb") as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)
    res = predict(predf, params, norm, K, scale, info, a.n_glen, a.rho_i, a.rho_w)
    print(f"densities rho_i {a.rho_i:g}, rho_w {a.rho_w:g}; variable column density: {K[0]['density']}", flush=True)
    summary = dict(knots=[k["t"] for k in K], args=vars(a), seconds=time.time() - t0, per_knot=[])
    for j in range(nk):
        du = np.hypot(res[f"u_{j}"] - res[f"u_obs_{j}"], res[f"v_{j}"] - res[f"v_obs_{j}"])
        spd = np.hypot(res[f"u_obs_{j}"], res[f"v_obs_{j}"])
        summary["per_knot"].append(dict(
            t=K[j]["t"], vel_misfit_rms_m_yr=float(np.sqrt(np.mean(du ** 2))),
            vel_misfit_rel=float(np.sqrt(np.mean(du ** 2) / np.mean(spd ** 2))),
            log10_mu=dict(zip(("p5", "p50", "p95"), np.percentile(np.log10(res[f"mu_{j}"]), (5, 50, 95)).round(3).tolist())),
            log10_A=dict(zip(("p5", "p50", "p95"), np.percentile(np.log10(res[f"A_glen{a.n_glen:g}_{j}"]), (5, 50, 95)).round(3).tolist())),
            resid_rms_pa_m=float(np.sqrt(np.mean(res[f"resid_{j}"] ** 2)))))
        if a.anisotropic:
            lr = np.log10(res[f"mu_{j}"] / res[f"mu_v_{j}"])
            summary["per_knot"][-1]["log10_mu_h_over_mu_v"] = dict(zip(("p5", "p50", "p95"), np.percentile(lr, (5, 50, 95)).round(3).tolist()))
            print(f"  mu_h / mu_v p5/50/95 {np.round(10 ** np.percentile(lr, (5, 50, 95)), 3)}", flush=True)
        print(f"knot {K[j]['t']:.2f}: velocity misfit {summary['per_knot'][-1]['vel_misfit_rms_m_yr']:.1f} m/yr "
              f"({100 * summary['per_knot'][-1]['vel_misfit_rel']:.1f} %), log10 mu p5/50/95 "
              f"{summary['per_knot'][-1]['log10_mu']}", flush=True)
    np.savez(out.with_suffix(".npz"), knots=np.array([k["t"] for k in K]), **res, **{f"scale_{k}": v for k, v in info.items()})
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}.npz/.json/.pkl ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
